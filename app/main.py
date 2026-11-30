#python -m uvicorn app.main:app --reload
#ssh -p 443 -R0:127.0.0.1:8000 free.pinggy.io 

import os, json, secrets, io, logging
from uuid import uuid4
from fastapi import FastAPI, Depends, HTTPException, Header, UploadFile, File, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from PIL import Image
import bcrypt
from sqlalchemy import text
from . import vision, ml
from .db import (Base, engine, SessionLocal, User, Session, Asset, Inspection, Recommendation,
                 Setting, get_params, set_params, now, ensure_dirs, ensure_schema, SESSION_TTL, DATA_DIR)
from .engine import evaluate, DEFAULTS, LABEL, validate_params
from .seed import reset, advance, SCENARIOS, get_wind

log = logging.getLogger("sima")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Wind Fence Care / SIMA", version="1.0")
MODEL_VERSION = "regras-v1"

ALLOWED_IMG = {"JPEG", "PNG", "WEBP", "BMP", "GIF"}
EXT = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "BMP": "bmp", "GIF": "gif"}
MAX_IMG_BYTES = 25_000_000


# ---------- credenciais ----------
def hash_pw(pw: str) -> str:
    return bcrypt.hashpw(pw.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("ascii")


def verify_pw(pw: str, stored: str) -> bool:
    try:
        return bcrypt.checkpw(pw.encode("utf-8"), stored.encode("ascii"))
    except Exception:
        return False


def _legacy_pbkdf2(pw: str) -> str:
    import hashlib
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), b"sima", 100_000).hex()


def _looks_like_pbkdf2(h: str) -> bool:
    return len(h) == 64 and all(c in "0123456789abcdef" for c in h)


# ---------- startup ----------
@app.on_event("startup")
def startup():
    ensure_dirs()
    Base.metadata.create_all(engine)
    ensure_schema()

    with SessionLocal() as db:
        for u, env, default, role in (
            ("admin", "ADMIN_PASSWORD", "admin123", "admin"),
            ("avaliador", "AVALIADOR_PASSWORD", "avaliador123", "avaliador"),
        ):
            user = db.query(User).filter_by(username=u).first()
            plain = os.getenv(env, default)
            if not user:
                db.add(User(username=u, pw=hash_pw(plain), role=role))
            elif _looks_like_pbkdf2(user.pw):
                if user.pw == _legacy_pbkdf2(plain):
                    user.pw = hash_pw(plain)
                    log.info("Senha de %s migrada pbkdf2 → bcrypt", u)
                else:
                    user.pw = hash_pw(plain)
                    log.warning("Senha de %s resetada para o valor padrão", u)
        db.commit()
        if not db.query(Asset).count():
            reset(db)
        custom_csv = db.get(Setting, "ml_csv")
        custom_bytes = custom_csv.value.encode("utf-8") if (custom_csv and custom_csv.value) else None

    if ml.AVAILABLE:
        if custom_bytes:
            try:
                ml.train(ml.parse_csv(custom_bytes))
            except Exception as e:
                log.warning("Falha ao restaurar dataset customizado de ML (%s) — usando padrão", e)
                ml.train()
        else:
            ml.train()


def get_db():
    with SessionLocal() as db:
        yield db


# ---------- auth ----------
def auth(request: Request, authorization: str = Header(None), db=Depends(get_db)):
    token = (authorization or "").replace("Bearer ", "").strip()
    if not token:
        raise HTTPException(401, "Sessão inválida")
    s = db.get(Session, token)
    if not s:
        raise HTTPException(401, "Sessão inválida")
    if s.expires and s.expires < now():
        db.delete(s)
        db.commit()
        raise HTTPException(401, "Sessão expirada")
    return db.get(User, s.user_id)


def admin(u=Depends(auth)):
    if u.role != "admin":
        raise HTTPException(403, "Apenas administrador")
    return u


class Login(BaseModel):
    username: str
    password: str


# ---------- health ----------
@app.get("/api/health")
def health():
    db_ok = True
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False
    return {
        "ok": db_ok,
        "version": app.version,
        "model": vision.version(),
        "db": db_ok,
        "ml": bool(ml.AVAILABLE and ml.STATE.get("ready")),
        "sources": {
            "wind": ml.wind_source_label() if ml.AVAILABLE else "sintético",
            "failures": ml.STATE.get("source", "sintético"),
            "vision": vision.version(),
        },
    }


# ---------- login ----------
@app.post("/api/login")
def login(b: Login, request: Request, db=Depends(get_db)):
    u = db.query(User).filter_by(username=b.username).first()
    if not u or not verify_pw(b.password, u.pw):
        raise HTTPException(401, "Usuário ou senha incorretos")
    t = secrets.token_hex(24)
    ip = request.client.host if request.client else None
    db.add(Session(token=t, user_id=u.id, expires=now() + SESSION_TTL, ip=ip))
    db.commit()
    log.info("Login: %s (%s)", u.username, ip or "?")
    return {"token": t, "username": u.username, "role": u.role}


# ---------- data helpers ----------
def pairs(db):
    out = []
    for a in db.query(Asset).order_by(Asset.id).all():
        insps = db.query(Inspection).filter_by(asset_id=a.id).order_by(Inspection.id.desc()).limit(10).all()
        i = insps[0]
        hist = [
            {
                "id": h.id,
                "ts": h.ts.isoformat() if h.ts else "",
                "bad": h.bad,
                "severity": h.severity,
                "conf": h.conf,
                "source": h.source,
                "by": h.by,
            }
            for h in reversed(insps)
        ]
        asset_dict = {c: getattr(a, c) for c in
                      ("id", "code", "km", "height", "age", "zone", "cf", "wind", "clamps", "fatigue")}
        asset_dict["history"] = hist
        out.append(
            (asset_dict,
             {c: getattr(i, c) for c in
              ("bad", "severity", "conf", "defect", "source")})
        )
    if ml.AVAILABLE and ml.STATE["ready"] and out:
        p, dr = ml.predict([
            [a["age"], a["fatigue"], i["bad"] / a["clamps"], i["severity"],
             a["height"], a["cf"], a["wind"]]
            for a, i in out
        ])
        for (a, _), pm, d in zip(out, p, dr):
            a["p_ml"], a["drivers"] = float(pm), d
    return out


@app.get("/api/state")
def state(u=Depends(auth), db=Depends(get_db)):
    p = get_params(db)
    st = evaluate(pairs(db), p)
    done = db.query(Recommendation).filter(Recommendation.status != "pendente").all()
    st.update(
        params=p,
        model_version=f"{MODEL_VERSION} | visão: {vision.version()}",
        labels=LABEL,
        scenarios=list(SCENARIOS),
        user={"username": u.username, "role": u.role},
        ml=ml.info() if ml.AVAILABLE else {"ready": False},
        agreement={"decided": len(done),
                   "approved": sum(1 for r in done if r.status == "aprovada")},
        sources={
            "wind": ml.wind_source_label() if ml.AVAILABLE else "sintético",
            "failures": ml.STATE.get("source", "sintético"),
        },
    )
    return st


@app.put("/api/settings")
def settings(b: dict, u=Depends(auth), db=Depends(get_db)):
    p = get_params(db)
    for k, v in b.items():
        if k in DEFAULTS:
            if k in ("fail_cost", "pf_scale", "inspect_cost", "labor_base",
                     "labor_per_m", "labor_per_clamp", "calendar_age",
                     "crit", "warn", "horizon") and u.role != "admin":
                raise HTTPException(403, "Parâmetro restrito ao administrador")
            try:
                p[k] = v if k == "supplier" else float(v)
            except (TypeError, ValueError):
                raise HTTPException(400, f"Valor numérico inválido para '{k}'")
    try:
        p = validate_params(p)
    except ValueError as e:
        raise HTTPException(400, str(e))
    set_params(db, p)
    return p


@app.post("/api/inspections/simulate")
def simulate(u=Depends(auth), db=Depends(get_db)):
    advance(db, u.username)
    return {"ok": True}


# ---------- uploads ----------
def _validate_image(data: bytes) -> str:
    """Valida formato real e retorna o tipo (JPEG/PNG/...)."""
    try:
        Image.open(io.BytesIO(data)).verify()
    except Exception as e:
        raise HTTPException(400, f"Imagem inválida ou corrompida: {e}")
    fmt = Image.open(io.BytesIO(data)).format
    if fmt not in ALLOWED_IMG:
        raise HTTPException(400, f"Formato não permitido: {fmt}")
    return fmt


@app.post("/api/assets/{aid}/upload")
async def upload(aid: int, files: list[UploadFile] = File(...),
                 save: bool = True,
                 u=Depends(auth), db=Depends(get_db)):
    a = db.get(Asset, aid)
    if not a:
        raise HTTPException(404, "Trecho não encontrado")
    if not files:
        raise HTTPException(422, "Nenhum arquivo recebido")
    if len(files) > 20:
        raise HTTPException(413, "Máximo de 20 imagens por envio")

    last = db.query(Inspection).filter_by(asset_id=aid) \
             .order_by(Inspection.id.desc()).first()
    n = nb = 0
    confs, paths, per_file, src = [], [], [], "simulado"

    for f in files:
        data = await f.read()
        if len(data) > MAX_IMG_BYTES:
            raise HTTPException(413, f"Imagem acima de 25 MB: {f.filename}")
        fmt = _validate_image(data)
        try:
            r = vision.classify(data)
        except Exception as e:
            log.warning("vision.classify falhou em %s: %s", f.filename, e)
            raise HTTPException(400, f"Erro ao classificar {f.filename}")
        n += r["n"]; nb += r["n_bad"]; src = r["source"]
        confs.append(r["conf"])
        boxes = r.get("boxes", [])
        n_ok = max(0, r["n"] - r["n_bad"])
        per_file.append({
            "filename": f.filename or "amostra.png",
            "n": r["n"],
            "n_bad": r["n_bad"],
            "n_ok": n_ok,
            "conf": r["conf"],
            "source": r["source"],
            "width": r.get("width", 0),
            "height": r.get("height", 0),
            "boxes": boxes,
        })
        name = f"{a.code}_{uuid4().hex[:12]}.{EXT[fmt]}"
        upload_dir = os.path.join(DATA_DIR, "uploads")
        os.makedirs(upload_dir, exist_ok=True)
        path = os.path.join(upload_dir, name).replace(os.sep, "/")
        with open(path, "wb") as out:
            out.write(data)
        paths.append(path)

    if n == 0:
        bad = 0
        conf = 0.0
        sev = 0.0
    else:
        bad = round(a.clamps * nb / n)
        conf = round(sum(confs) / len(confs), 2)
        sev = round(min(1.0, 0.35 + 0.65 * conf * nb / n), 2)
    if save:
        db.add(Inspection(asset_id=aid, bad=bad,
                          severity=sev,
                          conf=conf, defect=last.defect, source=src,
                          model_version=vision.version(), n_samples=n, n_bad=nb,
                          image=";".join(paths), by=u.username))
        db.commit()
    return {"samples": n, "bad_samples": nb, "bad_estimated": bad,
            "conf": conf, "source": src, "files": per_file}


class BatchInspectionIn(BaseModel):
    samples: int
    bad_samples: int
    conf: float
    source: str = "onnx"


@app.post("/api/assets/{aid}/inspection_summary")
def record_inspection_summary(aid: int, body: BatchInspectionIn,
                              u=Depends(auth), db=Depends(get_db)):
    a = db.get(Asset, aid)
    if not a:
        raise HTTPException(404, "Trecho não encontrado")
    last = db.query(Inspection).filter_by(asset_id=aid) \
             .order_by(Inspection.id.desc()).first()
    n = max(0, int(body.samples))
    nb = max(0, min(n, int(body.bad_samples)))
    conf = round(float(body.conf or 0.0), 2)
    if n == 0:
        bad = 0
        sev = 0.0
    else:
        bad = round(a.clamps * nb / n)
        sev = round(min(1.0, 0.35 + 0.65 * conf * nb / n), 2)
    db.add(Inspection(asset_id=aid, bad=bad,
                      severity=sev,
                      conf=conf, defect=last.defect if last else "Corrosão / folga",
                      source=body.source,
                      model_version=vision.version(), n_samples=n, n_bad=nb,
                      image="batch_upload", by=u.username))
    db.commit()
    return {"samples": n, "bad_samples": nb, "bad_estimated": bad,
            "conf": conf, "source": body.source}


# ---------- recomendações ----------
@app.post("/api/recommendations/generate")
def generate(u=Depends(auth), db=Depends(get_db)):
    p = get_params(db)
    st = evaluate(pairs(db), p)
    db.query(Recommendation).filter_by(status="pendente").delete()
    c = 0
    for x in st["items"]:
        if x["best"] != "manter":
            db.add(Recommendation(
                asset_id=x["id"], score=x["score"], level=x["level"],
                action=x["best"], total=x["total"],
                alternatives=json.dumps(x["alternatives"]),
                factors=json.dumps(x["factors"] + [x["why"]]),
                params=json.dumps(p),
                model_version=f"{MODEL_VERSION} | {vision.version()}",
            ))
            c += 1
    db.commit()
    return {"created": c}


@app.get("/api/recommendations")
def recs(u=Depends(auth), db=Depends(get_db)):
    codes = {a.id: a.code for a in db.query(Asset).all()}
    rows = db.query(Recommendation) \
             .order_by(Recommendation.status.desc(), Recommendation.score.desc()) \
             .limit(200).all()
    return [{"id": r.id, "code": codes[r.asset_id], "ts": r.ts.isoformat(),
             "score": r.score, "level": r.level, "action": r.action,
             "label": LABEL[r.action], "total": r.total,
             "factors": json.loads(r.factors),
             "alternatives": json.loads(r.alternatives),
             "status": r.status, "final_action": r.final_action,
             "decided_by": r.decided_by, "note": r.note,
             "model_version": r.model_version} for r in rows]


class Decision(BaseModel):
    decision: str
    final_action: str | None = None
    note: str | None = None


@app.post("/api/recommendations/{rid}/decision")
def decide(rid: int, b: Decision, u=Depends(auth), db=Depends(get_db)):
    r = db.get(Recommendation, rid)
    if not r:
        raise HTTPException(404, "Recomendação não encontrada")
    if b.decision not in ("aprovada", "ajustada"):
        raise HTTPException(400, "Decisão inválida")
    fa = r.action if b.decision == "aprovada" else b.final_action
    if fa not in LABEL:
        raise HTTPException(400, "Ação inválida")
    if b.decision == "ajustada" and fa == r.action:
        raise HTTPException(400, "Escolha uma ação diferente da sugerida")
    r.status, r.final_action = b.decision, fa
    r.decided_by, r.decided_at, r.note = u.username, now(), b.note
    db.commit()
    return {"ok": True}


@app.post("/api/admin/reset")
def admin_reset(scenario: str = "base", u=Depends(admin), db=Depends(get_db)):
    reset(db, scenario)
    return {"ok": True, "scenario": scenario}


# ---------- ML ----------
def need_ml():
    if not (ml.AVAILABLE and ml.STATE["ready"]):
        raise HTTPException(503, "Camada de ML indisponível (instale xgboost e scikit-learn)")


@app.get("/api/ml/info")
def ml_info(u=Depends(auth)):
    need_ml()
    return ml.info()


@app.get("/api/ml/forecast")
def ml_forecast(u=Depends(auth), db=Depends(get_db)):
    need_ml()
    w = get_wind(db)
    wf = ml.wind_forecast(w["scenario"], w["extra"])
    assets = [a for a, _ in pairs(db)]
    return {**wf, "scenario": w["scenario"], "days_elapsed": w["extra"],
            "fatigue": ml.fatigue_projection(assets, w["scenario"], w["extra"])}


@app.get("/api/ml/template.csv", response_class=PlainTextResponse)
def ml_template(u=Depends(auth)):
    return ml.template_csv()


@app.post("/api/ml/train")
async def ml_train(file: UploadFile | None = File(None), u=Depends(admin), db=Depends(get_db)):
    need_ml()
    try:
        raw = await file.read() if file is not None else None
        data = ml.parse_csv(raw) if raw is not None else None
        res = ml.train(data)
        s = db.get(Setting, "ml_csv")
        if raw is not None:
            txt = raw.decode("utf-8-sig")
            if s:
                s.value = txt
            else:
                db.add(Setting(key="ml_csv", value=txt))
        elif s:
            db.delete(s)
        db.commit()
        return res
    except ValueError as e:
        raise HTTPException(400, str(e))


STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")