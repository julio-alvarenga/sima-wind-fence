"""Motor de IA da plataforma.

Fontes de dados (ordem de precedência, detectadas automaticamente em disco):

1. Vento:
   - data/wind/era5_site.nc    → ERA5-Land (ECMWF/Copernicus), reanálise real
   - data/wind/inmet_station.csv → INMET (estação brasileira), observação real
   - fallback: série sintética AR(1) + ciclo diário + tempestades

2. Modelo de falha em 90 dias:
   - data/failures/cmapss.csv  → NASA C-MAPSS (benchmark público de degradação)
   - fallback: gerador sintético com regra conhecida

Camadas internas:
   - Série temporal: XGBoost para previsão de vento (lags + ciclo diário)
   - Fadiga: rainflow + Miner sobre a série de vento (Basquin simplificado)
   - Falha em 90 dias: DecisionTree (regras legíveis) + XGBoost (prob + SHAP)
"""
import csv, io, logging
from functools import lru_cache
from pathlib import Path
import numpy as np

log = logging.getLogger("sima.ml")

try:
    import xgboost as xgb
    from sklearn.tree import DecisionTreeClassifier, export_text
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    AVAILABLE = True
except Exception as e:  # a plataforma continua funcionando sem a camada de ML
    log.warning("Camada de ML indisponível: %s", e)
    AVAILABLE = False

M = 3.0                    # expoente de Basquin (ilustrativo; calibrar com ensaios do G1)
DAYS_HIST = 120            # janela de histórico de vento usada na fadiga
D_REF = 0.35               # dano de referência: 30 meses, exposição 1,0, cenário base
FEATS = ["idade", "fadiga", "ruins_pct", "severidade", "altura", "fator", "vento"]
NAMES = {"idade": "idade", "fadiga": "fadiga acumulada", "ruins_pct": "grampos defeituosos",
         "severidade": "severidade", "altura": "altura da torre", "fator": "vizinhança",
         "vento": "exposição ao vento"}
LAGS = [1, 2, 3, 6, 12, 24, 48]


# ============================================================
# Fontes de dados reais (opcionais) — detectadas em disco
# ============================================================
WIND_FILE   = Path("data/wind/era5_site.nc")
WIND_META   = Path("data/wind/era5_site.json")
INMET_FILE  = Path("data/wind/inmet_station.csv")
CMAPSS_FILE = Path("data/failures/cmapss.csv")


def wind_source_label() -> str:
    """Rótulo legível da fonte de vento ativa — usado em /api/health e /api/state."""
    if WIND_FILE.exists():
        if WIND_META.exists():
            try:
                import json as _json
                meta = _json.loads(WIND_META.read_text())
                ys, ye = meta.get("year_start", "?"), meta.get("year_end", "?")
                return f"ERA5-Land ({ys}–{ye})"
            except Exception:
                pass
        return "ERA5-Land"
    if INMET_FILE.exists():
        return "INMET (estação)"
    return "sintético"


def _load_era5(path: Path, days: int) -> np.ndarray:
    """Lê u10/v10 do netCDF ERA5-Land e devolve velocidade 1D horária (m/s)."""
    import xarray as xr
    ds = xr.open_dataset(path)

    def pick(*names):
        for n in names:
            if n in ds:
                return ds[n].values
        raise KeyError(f"variável de vento ausente em {path}: {list(ds.data_vars)}")

    u = pick("u10", "u10m", "U10M", "u_component_of_wind_10m")
    v = pick("v10", "v10m", "V10M", "v_component_of_wind_10m")
    speed = np.sqrt(u ** 2 + v ** 2).ravel()
    speed = speed[~np.isnan(speed)]
    if len(speed) < 24 * days:  # replica se a série for curta
        reps = int(np.ceil(24 * days / max(len(speed), 1)))
        speed = np.tile(speed, reps)
    return np.clip(speed, 0.5, None)[: 24 * days]


def _default_training_data():
    """Se houver C-MAPSS preparado em disco, usa; senão cai no sintético."""
    if CMAPSS_FILE.exists():
        log.info("ML: treinando com C-MAPSS real (%s)", CMAPSS_FILE)
        try:
            return parse_csv(CMAPSS_FILE.read_bytes())
        except Exception as e:
            log.warning("C-MAPSS inválido (%s) — fallback sintético", e)
    log.info("ML: treinando com dados sintéticos (C-MAPSS não encontrado)")
    return synth()


# ============================================================
# Vento e fadiga (apenas numpy)
# ============================================================
@lru_cache(maxsize=8)
def wind_series(scenario="base", seed=11, days=400):
    """Série horária de vento (m/s).

    Precedência:
      1. ERA5-Land em disco → reanálise real do ECMWF
      2. INMET em disco     → observação real de estação
      3. Sintético          → fallback offline (AR(1) + ciclo diário + tempestades)
    """
    if scenario == "base" and WIND_FILE.exists():
        try:
            log.info("Vento: usando ERA5-Land real de %s", WIND_FILE)
            return _load_era5(WIND_FILE, days)
        except Exception as e:
            log.warning("ERA5 indisponível (%s) — fallback sintético", e)

    if scenario == "base" and INMET_FILE.exists():
        try:
            import pandas as pd
            s = pd.read_csv(INMET_FILE, index_col=0)["wind_ms"].values
            if len(s) >= 24 * days:
                log.info("Vento: usando INMET real")
                return np.clip(s[: 24 * days], 0.5, None)
        except Exception as e:
            log.warning("INMET indisponível (%s) — fallback sintético", e)

    storm = scenario == "tempestade"
    rs = np.random.RandomState(seed + (5 if storm else 0))
    n = 24 * days
    t = np.arange(n)
    y = 7 + 2.2 * np.sin(2 * np.pi * ((t % 24) - 15) / 24) \
        + 1.2 * np.sin(2 * np.pi * t / (24 * 30))
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.93 * e[i - 1] + rs.normal(0, 0.9)
    y = y + e
    for _ in range(int(days / 30 * (1.8 if storm else 1.0))):
        s, d = rs.randint(0, n - 48), rs.randint(18, 40)
        u = np.arange(d) / d
        y[s:s + d] += rs.uniform(7, 12) * (1.0 if storm else 1.0) * np.sin(np.pi * u) ** 2
    return np.clip(y, 0.5, None)


def rainflow(x):
    """Contagem de ciclos (ASTM E1049, 3 pontos). Retorna lista (faixa, contagem)."""
    pts = [x[0]]
    for v in x[1:]:
        if v == pts[-1]:
            continue
        if len(pts) >= 2 and (pts[-1] - pts[-2]) * (v - pts[-1]) > 0:
            pts[-1] = v
        else:
            pts.append(v)
    stack, cyc = [], []
    for p in pts:
        stack.append(p)
        while len(stack) >= 3:
            xr, yr = abs(stack[-1] - stack[-2]), abs(stack[-2] - stack[-3])
            if xr < yr:
                break
            if len(stack) == 3:
                cyc.append((yr, 0.5))
                stack.pop(-3)
            else:
                cyc.append((yr, 1.0))
                del stack[-3:-1]
    cyc += [(abs(b - a), 0.5) for a, b in zip(stack, stack[1:])]
    return cyc


def dmg_per_day(v):
    """Dano bruto por dia (Miner com curva S-N de Basquin) a partir de velocidades horárias."""
    q = 0.6 * np.asarray(v, dtype=float) ** 2          # pressão dinâmica (Pa)
    return sum(c * r ** M for r, c in rainflow(q.tolist())) / (len(q) / 24)


@lru_cache(maxsize=1)
def _K():
    ref = dmg_per_day(wind_series("base")[:24 * DAYS_HIST])
    return D_REF / (30 * 30.4) / ref   # calibra: base, 30 meses, exposição 1,0 → D = 0,35


def fatigue(dpd, age_days, wind):
    return float(min(1.0, _K() * dpd * age_days * wind ** M))


def hist_window(scenario, extra):
    y = wind_series(scenario)
    return y[24 * extra: 24 * (DAYS_HIST + extra)]


# ============================================================
# Previsão de vento (XGBoost)
# ============================================================
def _feat(b, t):
    h = t % 24
    return [b[t - l] for l in LAGS] + [float(np.mean(b[t - 6:t])),
                                       float(np.mean(b[t - 24:t])),
                                       np.sin(2 * np.pi * h / 24),
                                       np.cos(2 * np.pi * h / 24)]


def _fit_wind(y):
    X = np.array([_feat(y, t) for t in range(48, len(y))])
    m = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                         subsample=0.9, n_jobs=2)
    return m.fit(X, y[48:])


def _fc(m, y, h):
    b = list(y)
    for _ in range(h):
        b.append(float(m.predict(np.array([_feat(b, len(b))]))[0]))
    return np.array(b[len(y):])


@lru_cache(maxsize=8)
def wind_forecast(scenario, extra, horizon=72):
    """Treina no histórico, avalia 24 h à frente em 6 origens e prevê as próximas 72 h."""
    y = hist_window(scenario, extra)
    cut = len(y) - 240
    m0 = _fit_wind(y[:cut])
    e = {"xgboost": [], "persistencia": [], "sazonal": []}
    for o in range(cut, len(y) - 24, 36):
        real, pr = y[o:o + 24], _fc(m0, y[:o], 24)
        e["xgboost"].append(np.mean(np.abs(real - pr)))
        e["persistencia"].append(np.mean(np.abs(real - y[o - 1])))
        e["sazonal"].append(np.mean(np.abs(real - y[o - 24:o])))
    m = _fit_wind(y)
    fc = _fc(m, y, horizon)
    ratio = float(np.clip(np.mean(0.6 * fc ** 2) / np.mean(0.6 * y ** 2), 0.7, 1.5))
    return {"history": [round(float(v), 1) for v in y[-168:]],
            "forecast": [round(float(v), 1) for v in fc],
            "mae": {k: round(float(np.mean(v)), 2) for k, v in e.items()},
            "origins": len(e["xgboost"]),
            "energy_ratio": round(ratio, 2)}


def fatigue_projection(assets, scenario, extra, days=(30, 90)):
    """Dano acumulado hoje e projetado."""
    wf = wind_forecast(scenario, extra)
    dpd = dmg_per_day(hist_window(scenario, extra))
    f = wf["energy_ratio"] ** M
    out = []
    for a in assets:
        k = _K() * dpd * a["wind"] ** M
        row = {"code": a["code"], "now": round(a["fatigue"], 3)}
        for d in days:
            row[f"d{d}"] = round(float(min(1.0, a["fatigue"] + k * max(0.0, d + 3 * (f - 1)))), 3)
        out.append(row)
    return out


# ============================================================
# Modelo de falha em 90 dias
# ============================================================
STATE = {"ready": False}


def synth(n=12000, seed=3):
    """Histórico sintético com falhas raras (<= 15% em 90 dias). NÃO são dados reais."""
    r = np.random.RandomState(seed)
    idade, vento = r.uniform(3, 60, n), r.uniform(0.6, 1.4, n)
    fator, altura = r.choice([1.0, 1.5, 2.0], n), r.uniform(15, 30, n)
    D = np.clip(D_REF * idade / 30 * vento ** M * r.uniform(0.8, 1.2, n), 0, 1)
    rp = np.clip((D - 0.15) * 0.5 * r.uniform(0.5, 1.5, n), 0, 0.4)
    sev = np.clip(0.3 + D * 0.7 * r.uniform(0.7, 1.2, n), 0, 1)
    idx = np.clip(0.45 * D + 0.4 * np.minimum(1, rp * 3 * sev)
                  + 0.15 * (altura - 15) / 15, 0, 1) ** 1.4
    p = 0.15 * idx * (0.75 + 0.25 * fator / 2)
    return np.column_stack([idade, D, rp, sev, altura, fator, vento]), \
           (r.rand(n) < p).astype(int), "sintético"


def parse_csv(data: bytes):
    rows = list(csv.DictReader(
        io.StringIO(data.decode("utf-8-sig")),
        delimiter=";" if b";" in data[:300] else ","
    ))
    miss = [c for c in FEATS + ["falhou"] if not rows or c not in rows[0]]
    if miss:
        raise ValueError("Colunas ausentes: " + ", ".join(miss))
    X, y = [], []
    for r in rows:
        try:
            X.append([float(str(r[c]).replace(",", ".")) for c in FEATS])
            y.append(int(float(r["falhou"])))
        except (ValueError, TypeError):
            continue
    if len(y) < 60 or len(set(y)) < 2:
        raise ValueError("Use ao menos 60 linhas válidas, com falhas (1) e não falhas (0).")
    return np.array(X), np.array(y), f"CSV ({len(y)} linhas)"


def template_csv():
    return (";".join(FEATS + ["falhou"]) + "\n"
            "36;0,42;0,10;0,6;24;2;1,1;0\n"
            "48;0,81;0,22;0,8;29;1,5;1,3;1\n"
            "12;0,08;0;0,3;18;1;0,8;0\n")


def train(data=None):
    if not AVAILABLE:
        raise RuntimeError("xgboost/scikit-learn não instalados")
    if data is None:
        data = _default_training_data()
    X, y, src = data
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          stratify=y, random_state=1)
    tree = DecisionTreeClassifier(
        max_depth=3,
        min_samples_leaf=max(20, len(y) // 60),
        class_weight="balanced",
        random_state=1,
    ).fit(Xtr, ytr)
    mdl = xgb.XGBClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.06,
        subsample=0.9, colsample_bytree=0.9, min_child_weight=5,
        eval_metric="logloss", n_jobs=2,
    ).fit(Xtr, ytr)
    STATE.update(
        ready=True, tree=tree, xgb=mdl, source=src, n=int(len(y)),
        prevalence=round(float(y.mean()), 4),
        auc_xgb=round(float(roc_auc_score(yte, mdl.predict_proba(Xte)[:, 1])), 3),
        auc_tree=round(float(roc_auc_score(yte, tree.predict_proba(Xte)[:, 1])), 3),
        rules=export_text(tree, feature_names=[NAMES[f] for f in FEATS]),
        importance={NAMES[f]: round(float(v), 3)
                    for f, v in zip(FEATS, mdl.feature_importances_)},
        wind_source=wind_source_label(),
    )
    log.info("ML treinado: fonte=%s n=%d AUC_xgb=%.3f AUC_tree=%.3f",
             src, len(y), STATE["auc_xgb"], STATE["auc_tree"])
    return info()


def predict(rows):
    """rows: lista de vetores na ordem de FEATS → (probabilidades, drivers por linha)."""
    X = np.array(rows, dtype=float)
    p = STATE["xgb"].predict_proba(X)[:, 1]
    c = STATE["xgb"].get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    drivers = []
    for row in c:
        pos = np.clip(row, 0, None)
        tot = pos.sum() or 1.0
        top = np.argsort(-pos)[:2]
        drivers.append([f"{NAMES[FEATS[i]]} ({round(100 * pos[i] / tot)}%)"
                        for i in top if pos[i] > 0])
    return p, drivers


def info():
    return {k: STATE.get(k) for k in
            ("ready", "source", "n", "prevalence", "auc_xgb", "auc_tree",
             "rules", "importance", "wind_source")}