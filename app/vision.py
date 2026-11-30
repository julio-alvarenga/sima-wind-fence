"""Classificação e detecção de grampos por imagem (YOLO11 ONNX / Ultralytics .pt).

Usa ONNX (CPU) ou Ultralytics (.pt) se o modelo existir em models/.
Caso contrário, usa resultado SIMULADO determinístico (hash SHA-256 da imagem),
sempre marcado como tal na UI e em /api/health.

Precedência de modelos:
  1. models/grampo.onnx    → onnxruntime (CPU)
  2. models/best.onnx      → onnxruntime (CPU - exportado de best.pt)
  3. models/grampo.pt      → ultralytics YOLO (opcional)
  4. models/best.pt        → ultralytics YOLO
  5. fallback simulado

Suporta inferência em tiles (fatiamento 960x960 com overlap 0.25 + imagem inteira)
para imagens de drone em alta resolução, seguida de fusão GreedyNMM (IoU/IoS),
retornando todas as bounding boxes detectadas para desenho no frontend.
"""
import os, io, hashlib, ast, logging
import numpy as np
from PIL import Image

log = logging.getLogger("sima.vision")

MODEL = (
    os.getenv("MODEL_PATH")
    or next((m for m in ("models/grampo.onnx", "models/best.onnx",
                         "models/grampo.pt", "models/best.pt")
             if os.path.exists(m)), "models/best.onnx")
)
CLASSES = [c.strip() for c in
           os.getenv("MODEL_CLASSES", "Grampo_Saudavel,Grampo_Ruim").split(",")]
BAD = os.getenv("BAD_CLASS", "Grampo_Ruim")
SIZE = int(os.getenv("MODEL_SIZE", "640"))
CONF = float(os.getenv("MODEL_CONF", "0.25"))
TILE_SIZE = int(os.getenv("MODEL_TILE_SIZE", "960"))
TILE_OVERLAP = float(os.getenv("MODEL_TILE_OVERLAP", "0.25"))

_sess = None
_pt = None


def _load():
    """Carrega sessão ONNX (CPU). Retorna False se indisponível."""
    global _sess
    if _sess is None:
        _sess = False
        onnx_path = MODEL if MODEL.endswith(".onnx") else (
            "models/best.onnx" if os.path.exists("models/best.onnx") else MODEL
        )
        if os.path.exists(onnx_path) and onnx_path.endswith(".onnx"):
            try:
                import onnxruntime as ort
                _sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
                try:
                    nm = ast.literal_eval(
                        _sess.get_modelmeta().custom_metadata_map.get("names", "")
                    )
                    if isinstance(nm, dict) and nm:
                        CLASSES[:] = [nm[k] for k in sorted(nm)]
                except Exception:
                    pass
                log.info("ONNX carregado: %s (%s)", onnx_path, CLASSES)
            except Exception as e:
                log.warning("ONNX indisponível (%s): %s", onnx_path, e)
    return _sess or None


def _load_pt():
    """Carrega modelo Ultralytics .pt (opcional, quando ONNX não existe). Retorna False se indisponível."""
    global _pt
    if _pt is None:
        _pt = False
        if _load():
            return None
        if MODEL.endswith(".pt") and os.path.exists(MODEL):
            try:
                from ultralytics import YOLO
                _pt = YOLO(MODEL)
                if getattr(_pt, "names", None):
                    nm = _pt.names
                    CLASSES[:] = [nm[k] for k in sorted(nm)]
                log.info("Ultralytics carregado: %s (%s)", MODEL, CLASSES)
            except Exception as e:
                log.warning("Ultralytics indisponível (%s): %s", MODEL, e)
    return _pt or None


def version():
    if _load():
        return "onnx:" + os.path.basename(MODEL)
    if _load_pt():
        return "yolo:" + os.path.basename(MODEL)
    return "simulado-sem-modelo"


def _nms(boxes, scores, iou_thr=0.45, ios_thr=0.70):
    """Non-Maximum / Non-Minimum Merging (IoU + IoS para fundir caixas de tiles sobrepostos)."""
    if not len(scores):
        return []
    idx = scores.argsort()[::-1]
    keep = []
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    while len(idx):
        i = idx[0]
        keep.append(i)
        if len(idx) == 1:
            break
        rest = idx[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-9
        min_area = np.minimum(areas[i], areas[rest]) + 1e-9
        iou = inter / union
        ios = inter / min_area
        idx = rest[(iou < iou_thr) & (ios < ios_thr)]
    return keep


def _tile_windows(w, h, tile_size=TILE_SIZE, overlap=TILE_OVERLAP):
    """Gera janelas (x0, y0, x1, y1) cobrindo a imagem inteira quando ela é maior que o tile."""
    windows = [(0, 0, w, h)]
    if max(w, h) <= tile_size * 1.15:
        return windows
    tw = min(tile_size, w)
    th = min(tile_size, h)
    step_x = max(1, int(tw * (1.0 - overlap)))
    step_y = max(1, int(th * (1.0 - overlap)))

    xs = list(range(0, max(1, w - tw + 1), step_x))
    if not xs or xs[-1] + tw < w:
        xs.append(max(0, w - tw))
    ys = list(range(0, max(1, h - th + 1), step_y))
    if not ys or ys[-1] + th < h:
        ys.append(max(0, h - th))

    for y0 in ys:
        for x0 in xs:
            windows.append((x0, y0, min(w, x0 + tw), min(h, y0 + th)))
    return windows


def _letterbox(pil_crop, target_size):
    """Redimensiona mantendo proporção com padding cinza (114, 114, 114), padrão YOLO."""
    cw, ch = pil_crop.size
    scale = min(target_size / max(1, cw), target_size / max(1, ch))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = pil_crop.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    pad_x = (target_size - nw) // 2
    pad_y = (target_size - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, scale, pad_x, pad_y


def _format_boxes(boxes_xyxy, scores, classes, w, h, names_list):
    """Formata lista de caixas ordenadas da maior para menor confiança."""
    result = []
    for k in range(len(scores)):
        c_idx = int(classes[k])
        label = names_list[c_idx] if 0 <= c_idx < len(names_list) else f"classe_{c_idx}"
        x1 = float(np.clip(boxes_xyxy[k, 0], 0, w))
        y1 = float(np.clip(boxes_xyxy[k, 1], 0, h))
        x2 = float(np.clip(boxes_xyxy[k, 2], 0, w))
        y2 = float(np.clip(boxes_xyxy[k, 3], 0, h))
        if (x2 - x1) < 2 or (y2 - y1) < 2:
            continue
        result.append({
            "x1": round(x1, 1),
            "y1": round(y1, 1),
            "x2": round(x2, 1),
            "y2": round(y2, 1),
            "cls": c_idx,
            "label": label,
            "bad": bool(label == BAD),
            "conf": round(float(scores[k]), 3),
        })
    return result


def classify(data: bytes):
    """Executa detecção de grampos na imagem e retorna:
       {
         n:      total de grampos identificados na imagem,
         n_bad:  total de grampos defeituosos (Grampo_Ruim),
         conf:   confiança média das detecções,
         source: "onnx" | "yolo-pt" | "simulado",
         width:  largura original da imagem (px),
         height: altura original da imagem (px),
         boxes:  lista de [{x1, y1, x2, y2, cls, label, bad, conf}, ...]
       }
    """
    img = Image.open(io.BytesIO(data)).convert("RGB")
    orig_w, orig_h = img.size

    sess = _load()
    if sess:
        inp = sess.get_inputs()[0]
        shp = inp.shape
        s = shp[2] if isinstance(shp[2], int) else SIZE
        inp_name = inp.name

        # Teste rápido se é modelo de classificação (2D) ou detecção (3D)
        windows = _tile_windows(orig_w, orig_h, TILE_SIZE, TILE_OVERLAP)
        all_boxes, all_scores, all_cls = [], [], []

        for (wx0, wy0, wx1, wy1) in windows:
            crop = img if (wx0 == 0 and wy0 == 0 and wx1 == orig_w and wy1 == orig_h) else img.crop((wx0, wy0, wx1, wy1))
            cw, ch = crop.size
            lb_img, scale, pad_x, pad_y = _letterbox(crop, s)
            x = (np.asarray(lb_img, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
            out = sess.run(None, {inp_name: x})[0]

            if out.ndim == 2:  # modelo puramente classificador (1, nc)
                pr = out[0]
                if not np.isclose(pr.sum(), 1, atol=0.05):
                    e = np.exp(pr - pr.max())
                    pr = e / e.sum()
                k = int(pr.argmax())
                lbl = CLASSES[k]
                is_bad = (lbl == BAD)
                cf = round(float(pr[k]), 2)
                return {
                    "n": 1,
                    "n_bad": int(is_bad),
                    "conf": cf,
                    "source": "onnx",
                    "width": orig_w,
                    "height": orig_h,
                    "boxes": [{
                        "x1": round(orig_w * 0.1, 1),
                        "y1": round(orig_h * 0.1, 1),
                        "x2": round(orig_w * 0.9, 1),
                        "y2": round(orig_h * 0.9, 1),
                        "cls": k,
                        "label": lbl,
                        "bad": is_bad,
                        "conf": cf,
                    }],
                }

            pred = out[0].T  # (4+nc, N) -> (N, 4+nc)
            sc = pred[:, 4:].max(1)
            cl = pred[:, 4:].argmax(1)
            m = sc >= CONF
            if not np.any(m):
                continue
            pred_m, sc_m, cl_m = pred[m], sc[m], cl[m]

            # Desfaz letterbox e translada para coordenadas da imagem original
            bx1 = (pred_m[:, 0] - pred_m[:, 2] / 2.0 - pad_x) / scale + wx0
            by1 = (pred_m[:, 1] - pred_m[:, 3] / 2.0 - pad_y) / scale + wy0
            bx2 = (pred_m[:, 0] + pred_m[:, 2] / 2.0 - pad_x) / scale + wx0
            by2 = (pred_m[:, 1] + pred_m[:, 3] / 2.0 - pad_y) / scale + wy0

            bx1 = np.clip(bx1, wx0, wx1)
            by1 = np.clip(by1, wy0, wy1)
            bx2 = np.clip(bx2, wx0, wx1)
            by2 = np.clip(by2, wy0, wy1)

            all_boxes.append(np.stack([bx1, by1, bx2, by2], axis=1))
            all_scores.append(sc_m)
            all_cls.append(cl_m)

        if not all_scores:
            return {
                "n": 0, "n_bad": 0, "conf": 0.0, "source": "onnx",
                "width": orig_w, "height": orig_h, "boxes": []
            }

        b_cat = np.concatenate(all_boxes, axis=0)
        s_cat = np.concatenate(all_scores, axis=0)
        c_cat = np.concatenate(all_cls, axis=0)
        keep = _nms(b_cat, s_cat, iou_thr=0.45, ios_thr=0.70)
        boxes_out = _format_boxes(b_cat[keep], s_cat[keep], c_cat[keep], orig_w, orig_h, CLASSES)

        return {
            "n": len(boxes_out),
            "n_bad": sum(1 for bx in boxes_out if bx["bad"]),
            "conf": round(float(np.mean([bx["conf"] for bx in boxes_out])), 2) if boxes_out else 0.0,
            "source": "onnx",
            "width": orig_w,
            "height": orig_h,
            "boxes": boxes_out,
        }

    pt = _load_pt()
    if pt:
        windows = _tile_windows(orig_w, orig_h, TILE_SIZE, TILE_OVERLAP)
        all_boxes, all_scores, all_cls = [], [], []
        names_list = CLASSES

        for (wx0, wy0, wx1, wy1) in windows:
            crop = img if (wx0 == 0 and wy0 == 0 and wx1 == orig_w and wy1 == orig_h) else img.crop((wx0, wy0, wx1, wy1))
            r = pt.predict(crop, conf=CONF, imgsz=SIZE, verbose=False)[0]
            if getattr(r, "names", None):
                names_list = [r.names[k] for k in sorted(r.names)]
            if getattr(r, "probs", None) is not None:
                k = int(r.probs.top1)
                lbl = names_list[k]
                cf = round(float(r.probs.top1conf), 2)
                return {
                    "n": 1,
                    "n_bad": int(lbl == BAD),
                    "conf": cf,
                    "source": "yolo-pt",
                    "width": orig_w,
                    "height": orig_h,
                    "boxes": [{
                        "x1": round(orig_w * 0.1, 1),
                        "y1": round(orig_h * 0.1, 1),
                        "x2": round(orig_w * 0.9, 1),
                        "y2": round(orig_h * 0.9, 1),
                        "cls": k,
                        "label": lbl,
                        "bad": bool(lbl == BAD),
                        "conf": cf,
                    }],
                }
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy().copy()
            xyxy[:, [0, 2]] += wx0
            xyxy[:, [1, 3]] += wy0
            all_boxes.append(xyxy)
            all_scores.append(r.boxes.conf.cpu().numpy())
            all_cls.append(r.boxes.cls.cpu().numpy())

        if not all_scores:
            return {
                "n": 0, "n_bad": 0, "conf": 0.0, "source": "yolo-pt",
                "width": orig_w, "height": orig_h, "boxes": []
            }

        b_cat = np.concatenate(all_boxes, axis=0)
        s_cat = np.concatenate(all_scores, axis=0)
        c_cat = np.concatenate(all_cls, axis=0)
        keep = _nms(b_cat, s_cat, iou_thr=0.45, ios_thr=0.70)
        boxes_out = _format_boxes(b_cat[keep], s_cat[keep], c_cat[keep], orig_w, orig_h, names_list)

        return {
            "n": len(boxes_out),
            "n_bad": sum(1 for bx in boxes_out if bx["bad"]),
            "conf": round(float(np.mean([bx["conf"] for bx in boxes_out])), 2) if boxes_out else 0.0,
            "source": "yolo-pt",
            "width": orig_w,
            "height": orig_h,
            "boxes": boxes_out,
        }

    # Fallback determinístico quando não há modelo salvo
    h = hashlib.sha256(data).digest()
    is_bad = bool(h[0] % 100 < 35)
    cf = round(0.6 + h[1] / 255 * 0.35, 2)
    lbl = BAD if is_bad else "Grampo_Saudavel"
    return {
        "n": 1,
        "n_bad": int(is_bad),
        "conf": cf,
        "source": "simulado",
        "width": orig_w,
        "height": orig_h,
        "boxes": [{
            "x1": round(orig_w * 0.22, 1),
            "y1": round(orig_h * 0.25, 1),
            "x2": round(orig_w * 0.78, 1),
            "y2": round(orig_h * 0.75, 1),
            "cls": 1 if is_bad else 0,
            "label": lbl,
            "bad": is_bad,
            "conf": cf,
        }],
    }
