"""Converte o benchmark NASA C-MAPSS (degradação de turbofan) para o schema
FEATS usado por app/ml.py, permitindo treinar o XGBoost com dados reais.

Fonte: https://data.nasa.gov/dataset/C-MAPSS-Aircraft-Engine-Simulator-Data
Baixe manualmente train_FD001.txt (ou FD003) e passe o caminho.

Uso:
    python -m scripts.prepare_cmapss --input train_FD001.txt --prevalence 0.15

Mapeamento C-MAPSS → FEATS (documentado em README_DADOS.md):
    idade        ← cycle / 30.4          (1 ciclo ≈ 1 dia → meses)
    fadiga       ← média suavizada de 9 sensores degradantes, z-normalizados
    ruins_pct    ← fração de sensores > 2σ acima da baseline
    severidade   ← desvio padrão entre sensores, normalizado
    altura       ← constante 24 m        (não observável no C-MAPSS)
    fator        ← constante 1,5         (não observável no C-MAPSS)
    vento        ← constante 1,0         (não observável no C-MAPSS)
    falhou       ← 1 se RUL ≤ 90 ciclos  (mesmo horizonte do SIMA)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# Sensores com maior poder informativo em FD001/FD003 (Saxena et al., 2008)
DEG_SENSORS = ["s2", "s3", "s4", "s7", "s8", "s11", "s12", "s15", "s21"]
COLS = ["unit", "cycle", "os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)]
OUT_COLS = ["idade", "fadiga", "ruins_pct", "severidade",
            "altura", "fator", "vento", "falhou"]
RUL_HORIZON = 90  # mesmo horizonte usado pelo motor SIMA


def _normalize_per_unit(df: pd.DataFrame) -> pd.DataFrame:
    """Z-score por unidade usando os 5 primeiros ciclos como linha de base saudável."""
    def _apply(g):
        base = g.iloc[:5]
        for s in DEG_SENSORS:
            mu = base[s].mean()
            sd = base[s].std() + 1e-6
            g[s] = ((g[s] - mu) / sd).clip(-3, 6)
        return g
    return df.groupby("unit", group_keys=False).apply(_apply)


def _subsample_prevalence(df: pd.DataFrame, target: float,
                          seed: int = 42) -> pd.DataFrame:
    """Ajusta a fração de positivos para o valor alvo
    (C-MAPSS tem ~45% por padrão; queremos algo raro como no SIMA)."""
    pos, neg = df[df.falhou == 1], df[df.falhou == 0]
    n_neg = int(len(pos) * (1 - target) / target)
    if n_neg < len(neg):
        neg = neg.sample(n=n_neg, random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1, random_state=seed).reset_index(drop=True)


def convert(path: str, prevalence: float, out: Path) -> pd.DataFrame:
    print(f"→ Lendo {path}")
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLS)

    # RUL e rótulo binário
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = max_cycle - df["cycle"]
    df["falhou"] = (df["rul"] <= RUL_HORIZON).astype(int)

    print(f"  {df.unit.nunique()} unidades, {len(df)} linhas, "
          f"{df.falhou.mean()*100:.1f}% positivos brutos")

    df = _normalize_per_unit(df)

    # ---- mapeamento para FEATS ----
    df["idade"] = (df["cycle"] / 30.4).round(1)
    df["fadiga"] = (df[DEG_SENSORS].mean(axis=1) / 6).clip(0, 1)
    df["fadiga"] = df.groupby("unit")["fadiga"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )
    df["ruins_pct"] = (df[DEG_SENSORS] > 2).mean(axis=1)
    df["severidade"] = (df[DEG_SENSORS].std(axis=1) / 2).clip(0, 1)

    # features não observáveis no C-MAPSS: constantes documentadas
    df["altura"] = 24.0
    df["fator"] = 1.5
    df["vento"] = 1.0

    df = _subsample_prevalence(df, prevalence)
    print(f"  Após balanceamento: {len(df)} linhas, "
          f"{df.falhou.mean()*100:.1f}% positivos")

    out.parent.mkdir(parents=True, exist_ok=True)
    df[OUT_COLS].to_csv(out, sep=";", index=False, float_format="%.4f")
    print(f"OK → {out}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="caminho do train_FD00X.txt")
    ap.add_argument("--prevalence", type=float, default=0.15,
                    help="fração alvo de falhas (default 0.15, igual ao sintético)")
    ap.add_argument("--out", default="data/failures/cmapss.csv")
    args = ap.parse_args()
    convert(args.input, args.prevalence, Path(args.out))


if __name__ == "__main__":
    main()