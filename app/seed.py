import json
import random
from .db import Asset, Inspection, Recommendation, Setting, now, set_params
from .engine import DEFAULTS
from . import ml

ZONES = [("Pátio", 2.0), ("Ferrovia", 1.5), ("Área livre", 1.0)]
DEFECTS = ["Afrouxamento por fluência", "Trinca por fadiga", "Degradação UV", "Deformação"]
SCENARIOS = {"base": dict(age=0), "envelhecido": dict(age=14), "tempestade": dict(age=0)}


def get_wind(db):
    s = db.get(Setting, "wind")
    return json.loads(s.value) if s else {"scenario": "base", "extra": 0}


def set_wind(db, w):
    s = db.get(Setting, "wind")
    if s:
        s.value = json.dumps(w)
    else:
        db.add(Setting(key="wind", value=json.dumps(w)))
    db.commit()


def recompute_fatigue(db):
    """Fadiga = rainflow + Miner sobre o vento dos últimos 120 dias, escalonada por idade e exposição."""
    w = get_wind(db)
    dpd = ml.dmg_per_day(ml.hist_window(w["scenario"], w["extra"]))
    for a in db.query(Asset).all():
        a.fatigue = round(ml.fatigue(dpd, a.age * 30.4 + w["extra"], a.wind), 3)
    db.commit()


def reset(db, scenario="base", seed=7):
    for m in (Recommendation, Inspection, Asset):
        db.query(m).delete()
    sc = SCENARIOS.get(scenario, SCENARIOS["base"])
    set_wind(db, {"scenario": scenario if scenario in SCENARIOS else "base", "extra": 0})
    dpd = ml.dmg_per_day(ml.hist_window(get_wind(db)["scenario"], 0))
    r = random.Random(seed)
    for k in range(30):
        z = r.choice(ZONES)
        h = 15 + r.randrange(16)
        wind = 0.6 + r.random() * 0.7
        age = 6 + r.randrange(43) + sc["age"]
        D = ml.fatigue(dpd, age * 30.4, wind) * (0.85 + r.random() * 0.3)
        D = min(1.0, D)
        bad = round(min(0.4, max(0.0, (D - 0.15) * 0.5 * (0.5 + r.random()))) * 120)
        sev = min(1.0, 0.3 + D * 0.7 * (0.7 + r.random() * 0.5))
        a = Asset(code=f"T{k+1:02d}", km=round(k * 0.3, 1), height=h, age=age, zone=z[0], cf=z[1],
                  wind=round(wind, 2), clamps=120, fatigue=round(D, 3))
        db.add(a)
        db.flush()
        db.add(Inspection(asset_id=a.id, ts=now(), bad=bad, severity=round(sev, 2), conf=round(0.72 + r.random() * 0.25, 2),
                          defect=r.choice(DEFECTS), source="simulado", model_version="sim-v1", by="seed"))
    db.commit()
    set_params(db, dict(DEFAULTS))
    recompute_fatigue(db)


def advance(db, by):
    """Nova rodada: passam 7 dias (a janela de vento avança, a fadiga é recalculada) e o drone vê mais defeitos."""
    w = get_wind(db)
    w["extra"] += 7
    set_wind(db, w)
    recompute_fatigue(db)
    r = random.Random()
    for a in db.query(Asset).all():
        last = db.query(Inspection).filter_by(asset_id=a.id).order_by(Inspection.id.desc()).first()
        bad = min(48, last.bad + r.choice([0, 0, 1, 2, 3]))
        db.add(Inspection(asset_id=a.id, bad=bad, severity=round(min(1.0, last.severity + r.random() * 0.04), 2),
                          conf=round(0.72 + r.random() * 0.25, 2), defect=last.defect, source="simulado",
                          model_version="sim-v1", by=by))
    db.commit()
