"""Classificação de grampos por imagem.

Usa ONNX (CPU) ou Ultralytics (.pt) se o modelo existir em models/.
Caso contrário, usa resultado SIMULADO determinístico (hash SHA-256 da imagem),
sempre marcado como tal na UI e em /api/health.

Precedência de modelos:
  1. models/grampo.onnx    → onnxruntime (CPU)
  2. models/grampo.pt      → ultralytics YOLO (opcional)
  3. models/best.onnx      → onnxruntime
  4. models/best.pt        → ultralytics YOLO
  5. fallback simulado
"""
import os, io, hashlib, ast, logging
import numpy as np
from PIL import Image

log = logging.getLogger("sima.vision")

MODEL = (
    os.getenv("MODEL_PATH")
    or next((m for m in ("models/grampo.onnx", "models/grampo.pt",
                         "models/best.onnx", "models/best.pt")
             if os.path.exists(m)), "models/grampo.onnx")
)
CLASSES = [c.strip() for c in
           os.getenv("MODEL_CLASSES", "Grampo_Ruim,Grampo_Saudavel").split(",")]
BAD = os.getenv("BAD_CLASS", "Grampo_Ruim")
SIZE = int(os.getenv("MODEL_SIZE", "640"))
CONF = float(os.getenv("MODEL_CONF", "0.25"))

_sess = None
_pt = None


def _load():
    """Carrega sessão ONNX (CPU). Retorna False se indisponível."""
    global _sess
    if _sess is None:
        _sess = False
        if os.path.exists(MODEL) and MODEL.endswith(".onnx"):
            try:
                import onnxruntime as ort
                _sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
                # Modelos exportados pelo ultralytics trazem os nomes das classes nos metadados
                try:
                    nm = ast.literal_eval(
                        _sess.get_modelmeta().custom_metadata_map.get("names", "")
                    )
                    CLASSES[:] = [nm[k] for k in sorted(nm)]
                except Exception:
                    pass
                log.info("ONNX carregado: %s (%d classes)", MODEL, len(CLASSES))
            except Exception as e:
                log.warning("ONNX indisponível (%s): %s", MODEL, e)
    return _sess or None


def _load_pt():
    """Carrega modelo Ultralytics .pt (opcional). Retorna False se indisponível."""
    global _pt
    if _pt is None:
        _pt = False
        if MODEL.endswith(".pt") and os.path.exists(MODEL):
            try:
                from ultralytics import YOLO  # pip install ultralytics
                _pt = YOLO(MODEL)
                log.info("Ultralytics carregado: %s", MODEL)
            except Exception as e:
                log.warning("Ultralytics indisponível (%s): %s", MODEL, e)
    return _pt or None


def version():
    if _load_pt():
        return "yolo:" + os.path.basename(MODEL)
    if _load():
        return "onnx:" + os.path.basename(MODEL)
    return "simulado-sem-modelo"


def _nms(boxes, scores, thr=0.5):
    idx, keep = scores.argsort()[::-1], []
    while len(idx):
        i = idx[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[idx[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[idx[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[idx[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[idx[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        iou = inter / (area(boxes[i]) + area(boxes[idx[1:]]) - inter + 1e-9)
        idx = idx[1:][iou < thr]
    return keep


def classify(data: bytes):
    """Retorna {n, n_bad, conf, source}:
       n     = grampos avaliados na imagem
       n_bad = defeituosos
       conf  = confiança média
       source= "yolo-pt" | "onnx" | "simulado"
    """
    pt = _load_pt()
    if pt:  # ultralytics: classificação (probs) ou detecção (boxes)
        img = Image.open(io.BytesIO(data)).convert("RGB")
        r = pt.predict(img, conf=CONF, verbose=False)[0]
        if getattr(r, "probs", None) is not None:
            return {"n": 1,
                    "n_bad": int(r.names[int(r.probs.top1)] == BAD),
                    "conf": round(float(r.probs.top1conf), 2),
                    "source": "yolo-pt"}
        cl, cf = r.boxes.cls.tolist(), r.boxes.conf.tolist()
        return {"n": len(cl),
                "n_bad": sum(r.names[int(c)] == BAD for c in cl),
                "conf": round(sum(cf) / len(cf), 2) if cf else 0.0,
                "source": "yolo-pt"}

    sess = _load()
    if not sess:
        # Fallback determinístico: mesma imagem → mesmo resultado
        h = hashlib.sha256(data).digest()
        return {"n": 1,
                "n_bad": int(h[0] % 100 < 35),
                "conf": round(0.6 + h[1] / 255 * 0.35, 2),
                "source": "simulado"}

    shp = sess.get_inputs()[0].shape
    s = shp[2] if isinstance(shp[2], int) else SIZE
    img = Image.open(io.BytesIO(data)).convert("RGB").resize((s, s))
    x = (np.asarray(img, dtype=np.float32) / 255).transpose(2, 0, 1)[None]
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0]

    if out.ndim == 2:  # classificação (ex.: YOLOv8-cls): (1, nc)
        pr = out[0]
        if not np.isclose(pr.sum(), 1, atol=0.05):
            e = np.exp(pr - pr.max())
            pr = e / e.sum()
        k = int(pr.argmax())
        return {"n": 1,
                "n_bad": int(CLASSES[k] == BAD),
                "conf": round(float(pr[k]), 2),
                "source": "onnx"}

    pred = out[0].T  # detecção: (4+nc, N) → (N, 4+nc)
    sc, cl = pred[:, 4:].max(1), pred[:, 4:].argmax(1)
    m = sc >= CONF
    pred, sc, cl = pred[m], sc[m], cl[m]
    if not len(sc):
        return {"n": 0, "n_bad": 0, "conf": 0.0, "source": "onnx"}
    b = np.stack([pred[:, 0] - pred[:, 2] / 2, pred[:, 1] - pred[:, 3] / 2,
                  pred[:, 0] + pred[:, 2] / 2, pred[:, 1] + pred[:, 3] / 2], 1)
    keep = _nms(b, sc)
    return {"n": len(keep),
            "n_bad": int(sum(CLASSES[int(cl[k])] == BAD for k in keep)),
            "conf": round(float(sc[keep].mean()), 2),
            "source": "onnx"}