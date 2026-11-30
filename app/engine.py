"""Motor de decisão do SIMA / Wind Fence Care: score, alternativas por custo esperado, plano e estoque.
Funções puras (sem banco): fáceis de testar e de reaproveitar."""
from math import ceil, sqrt

SUP = {"nac": {"name": "Nacional (injeção)", "lt": 45, "price": 2.45},
       "imp": {"name": "Importado", "lt": 120, "price": 3.50}}
DEFAULTS = {"w_vision": 0.6, "capacity": 3, "supplier": "nac", "stock": 700,
            "fail_cost": 120000, "pf_scale": 0.15, "inspect_cost": 350,
            "labor_base": 1200, "labor_per_m": 60, "labor_per_clamp": 18,
            "horizon": 84, "z": 1.65, "demand_cv": 0.35, "calendar_age": 24,
            "crit": 45, "warn": 25, "w_ml": 0.5}
LEVELS = ["Normal", "Atenção", "Crítico"]
LABEL = {"manter": "Manter e monitorar", "reinspecionar": "Reinspecionar em 60 dias",
         "trocar_defeituosos": "Trocar grampos defeituosos", "trocar_todos": "Trocar todos os grampos do trecho"}
REPLACE = ("trocar_defeituosos", "trocar_todos")


BOUNDS = {
    "w_vision": (0.0, 1.0),
    "w_ml": (0.0, 1.0),
    "capacity": (1, 100),
    "stock": (0, 1_000_000),
    "fail_cost": (1000, 100_000_000),
    "pf_scale": (0.01, 1.0),
    "inspect_cost": (0, 1_000_000),
    "labor_base": (0, 1_000_000),
    "labor_per_m": (0, 100_000),
    "labor_per_clamp": (0, 100_000),
    "horizon": (1, 3650),
    "z": (0.1, 5.0),
    "demand_cv": (0.0, 5.0),
    "calendar_age": (1, 600),
    "crit": (1, 100),
    "warn": (1, 99),
}


def validate_params(p: dict) -> dict:
    """Valida limites e invariantes dos parâmetros de decisão e estoque."""
    if p.get("supplier") not in SUP:
        raise ValueError("Fornecimento inválido (use 'nac' ou 'imp')")
    for k, (lo, hi) in BOUNDS.items():
        if k in p:
            v = float(p[k])
            if not (lo <= v <= hi):
                raise ValueError(f"Parâmetro '{k}' fora do intervalo permitido [{lo}, {hi}]")
            p[k] = v
    if p.get("warn", 25) >= p.get("crit", 45):
        raise ValueError("O limiar de atenção ('warn') deve ser menor que o crítico ('crit')")
    p["capacity"] = max(1, int(round(p["capacity"])))
    p["horizon"] = max(1, int(round(p["horizon"])))
    return p


def brl(n):
    return "R$ " + f"{round(n):,}".replace(",", ".")


def labor(h, p, n_clamps=0):
    return p["labor_base"] + p["labor_per_m"] * h + p["labor_per_clamp"] * n_clamps


def assess(a, i, p):
    clamps = max(1, a["clamps"])
    frac = i["bad"] / clamps
    pv = min(1.0, frac * 3 * i["severity"])
    P_rules = p["w_vision"] * pv + (1 - p["w_vision"]) * a["fatigue"]
    P, pm = P_rules, a.get("p_ml")
    if pm is not None and p["w_ml"] > 0:  # mistura com a probabilidade de falha em 90 dias do XGBoost
        P = (1 - p["w_ml"]) * P_rules + p["w_ml"] * min(1.0, pm / max(0.01, p["pf_scale"]))
    C = 0.4 * a["height"] / 30 + 0.6 * a["cf"] / 2
    s = round(100 * P * (0.5 + 0.5 * C))
    lvl = 2 if s >= p["crit"] else 1 if s >= p["warn"] else 0
    factors = [f"{i['bad']} de {a['clamps']} grampos defeituosos (severidade {round(i['severity']*100)}%, fonte: {i['source']})",
               f"dano de fadiga acumulado de {round(a['fatigue']*100)}% (rainflow + Miner; idade {a['age']} meses, exposição ao vento {a['wind']})",
               f"consequência {round(C*100)}%: torres de {a['height']} m, vizinhança {a['zone']}"]
    if pm is not None:
        why = ", ".join(a.get("drivers") or []) or "sem fator dominante"
        factors.append(f"IA (XGBoost): probabilidade de falha em 90 dias de {pm*100:.1f}%; fatores: {why}")
    return {"P": P, "C": C, "score": s, "level": lvl, "factors": factors, "P_rules": P_rules, "p_ml": pm}


def options(a, i, sc, p, sup):
    risk0 = sc["P"] * sc["C"] * p["pf_scale"] * p["fail_cost"]
    D = a["fatigue"]
    q_def = ceil(i["bad"] * 1.2)
    alts = [("manter", 0, 0, 0.0), ("reinspecionar", p["inspect_cost"], 0, 0.15)]
    if i["bad"] > 0:
        alts.append(("trocar_defeituosos", q_def * sup["price"] + labor(a["height"], p, q_def), q_def, 0.9 - 0.4 * D))
    alts.append(("trocar_todos", a["clamps"] * sup["price"] + labor(a["height"], p, a["clamps"]), a["clamps"], 0.97))
    out = []
    for act, cost, qty, red in alts:
        ra = risk0 * (1 - red)
        out.append({"action": act, "label": LABEL[act], "cost": round(cost), "qty": qty,
                    "risk_after": round(ra), "total": round(cost + ra)})
    return out, risk0


def stock_calc(dem, sup, p):
    horizon = max(1, p["horizon"])
    d = dem / horizon
    ss = p["z"] * p["demand_cv"] * d * sqrt(sup["lt"])
    cover = p["stock"] / d if d else 9999
    order = max(0, ceil(d * (sup["lt"] + 30) + ss - p["stock"]))
    return {"name": sup["name"], "lt": sup["lt"], "price": sup["price"], "demand": dem, "daily": round(d, 2),
            "safety": round(ss), "cover": round(cover), "order": order,
            "order_cost": round(order * sup["price"]), "risk": cover < sup["lt"]}


def evaluate(pairs, p):
    """pairs: lista de (ativo, última inspeção) -> estado completo da plataforma."""
    sup = SUP[p["supplier"]]
    items = []
    for a, i in pairs:
        sc = assess(a, i, p)
        alts, risk0 = options(a, i, sc, p, sup)
        ranked = sorted(alts, key=lambda x: x["total"])
        best = ranked[0]
        why = f"{best['label']} tem o menor custo total esperado ({brl(best['total'])})"
        if len(ranked) > 1:
            why += f"; a segunda melhor, {ranked[1]['label'].lower()}, custaria {brl(ranked[1]['total'])}."
        items.append({**{k: a[k] for k in ("id", "code", "km", "height", "age", "zone", "fatigue", "clamps", "wind")},
                      "history": a.get("history", []),
                      "bad": i["bad"], "defect": i["defect"], "conf": i["conf"], "severity": i["severity"],
                      "source": i["source"], **sc, "alternatives": alts, "best": best["action"],
                      "best_label": best["label"], "qty": best["qty"], "cost": best["cost"],
                      "risk0": round(risk0), "risk_after": best["risk_after"], "total": best["total"],
                      "why": why, "week": None, "p_rules": round(sc["P_rules"], 3)})
    crew = sorted([x for x in items if x["best"] in REPLACE], key=lambda x: -x["score"])
    for k, x in enumerate(crew):
        x["week"] = k // p["capacity"] + 1
    for x in items:
        if x["best"] == "reinspecionar":
            x["week"] = 1
    dem = sum(x["qty"] for x in items if x["best"] in REPLACE)
    stock = {k: stock_calc(dem, v, p) for k, v in SUP.items()}
    cal_cost = cal_risk = 0
    for x in items:
        if x["age"] >= p["calendar_age"]:
            cal_cost += x["clamps"] * sup["price"] + labor(x["height"], p, x["clamps"])
            cal_risk += x["risk0"] * 0.03
        else:
            cal_risk += x["risk0"]
    cbm_cost = sum(x["cost"] for x in items) + len(items) * p["inspect_cost"]
    cbm_risk = sum(x["risk_after"] for x in items)
    r0 = sum(x["risk0"] for x in items)
    strat = {"corretiva": {"direct": 0, "risk": round(r0), "total": round(r0)},
             "calendario": {"direct": round(cal_cost), "risk": round(cal_risk), "total": round(cal_cost + cal_risk)},
             "condicao": {"direct": round(cbm_cost), "risk": round(cbm_risk), "total": round(cbm_cost + cbm_risk)}}
    return {"items": items, "stock": stock, "strategies": strat, "selected_supplier": p["supplier"],
            "kpi": {"criticos": sum(1 for x in items if x["level"] == 2), "atencao": sum(1 for x in items if x["level"] == 1),
                    "bad": sum(x["bad"] for x in items), "clamps": sum(x["clamps"] for x in items),
                    "demand": dem}}
