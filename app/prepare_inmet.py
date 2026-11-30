"""Extrai a série horária de velocidade do vento de um CSV do INMET
(portal.inmet.gov.br/dadoshistoricos) para validação cruzada com ERA5.

Uso:
    python -m scripts.prepare_inmet --input 2023/INMET_CO_DF_A001_2023.CSV
"""
import argparse
from pathlib import Path
import pandas as pd


def parse(path: Path) -> pd.Series:
    # O INMET emite 8 linhas de cabeçalho e usa ';' com decimal ','
    df = pd.read_csv(path, sep=";", skiprows=8, decimal=",",
                     encoding="latin-1", low_memory=False)
    col = next(c for c in df.columns
               if "VELOCIDADE" in c.upper() and "VENTO" in c.upper())
    ts = pd.to_datetime(df["DATA (YYYY-MM-DD)"] + " " + df["HORA (UTC)"],
                        errors="coerce")
    v = pd.to_numeric(df[col], errors="coerce")
    return pd.Series(v.values, index=ts).dropna().sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV horário do INMET")
    ap.add_argument("--out", default="data/wind/inmet_station.csv")
    args = ap.parse_args()

    s = parse(Path(args.input))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    s.rename("wind_ms").to_csv(out, float_format="%.3f")
    print(f"OK → {out}  ({len(s)} horas, "
          f"média {s.mean():.2f} m/s, máx {s.max():.1f} m/s)")


if __name__ == "__main__":
    main()