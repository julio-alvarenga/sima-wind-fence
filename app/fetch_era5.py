"""Baixa reanálise ERA5-Land (vento a 10 m) do ECMWF para um site.

Pré-requisitos:
    pip install cdsapi xarray netCDF4
    Cadastro em https://cds.climate.copernicus.eu/
    ~/.cdsapirc com:
        url: https://cds.climate.copernicus.eu/api
        key: <SEU_TOKEN>

Uso:
    python -m scripts.fetch_era5 --lat -20.45 --lon -41.90 --start 2019 --end 2024
"""
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Baixa ERA5-Land de vento a 10 m.")
    ap.add_argument("--lat", type=float, required=True, help="latitude do site (graus)")
    ap.add_argument("--lon", type=float, required=True, help="longitude do site (graus)")
    ap.add_argument("--start", type=int, default=2019, help="ano inicial (inclusive)")
    ap.add_argument("--end", type=int, default=2024, help="ano final (inclusive)")
    ap.add_argument("--out", default="data/wind/era5_site.nc",
                    help="caminho do netCDF de saída")
    args = ap.parse_args()

    try:
        import cdsapi
    except ImportError:
        sys.exit("Instale o cliente: pip install cdsapi xarray netCDF4")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Caixa de ~1° × 1° em torno do ponto (ERA5-Land é 0.1°)
    area = [args.lat + 0.5, args.lon - 0.5, args.lat - 0.5, args.lon + 0.5]

    print(f"→ Baixando ERA5-Land {args.start}–{args.end} "
          f"em torno de ({args.lat}, {args.lon})")
    c = cdsapi.Client()
    c.retrieve("reanalysis-era5-land", {
        "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
        "year": [str(y) for y in range(args.start, args.end + 1)],
        "month": [f"{m:02d}" for m in range(1, 13)],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": [f"{h:02d}:00" for h in range(24)],
        "area": area,
        "format": "netcdf",
    }, str(out))

    # Sidecar com metadados — visível na UI
    meta = {
        "source": "ERA5-Land (ECMWF/Copernicus)",
        "variable": "10m wind speed = sqrt(u10² + v10²)",
        "lat": args.lat, "lon": args.lon, "bbox": area,
        "year_start": args.start, "year_end": args.end,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "file": out.name,
    }
    out.with_suffix(".json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False)
    )
    print(f"OK → {out}  (+ {out.with_suffix('.json').name})")


if __name__ == "__main__":
    main()