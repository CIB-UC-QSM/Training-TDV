"""¿Hasta dónde son la misma corrida dos `traza.npy` de la misma semilla? Para cada par (brazo A y
brazo B), reporta la primera fila con alguna columna distinta y cuáles, separando la columna 5
(‖g‖, que puede diferir en ULPs por el orden de reducción sin cambiar el paso), y la decisión del
disyuntor en esa fila y en la anterior. Después lista las validaciones y el NRMSE QSM lado a lado.

    .venv/bin/python scripts/pares_trazas_3d.py runs/tronco:runs/rama ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from ddr.seguimiento import COLUMNAS_TRAZA  # noqa: E402

NOMBRES_COLUMNA = {**{i: k.removeprefix("train/") for i, k in COLUMNAS_TRAZA.items()},
                   8: "rechazado", 9: "rebobinado"}


def validaciones(carpeta: Path) -> dict:
    ruta_hist = carpeta / "history.json"
    if not ruta_hist.is_file():
        return {}
    hist = json.loads(ruta_hist.read_text())
    qsm = {}
    ruta_qsm = carpeta / "qsm.jsonl"
    if ruta_qsm.is_file():
        for linea in ruta_qsm.read_text().splitlines():
            if linea.strip():
                fila = json.loads(linea)
                qsm[fila["iteration"]] = fila
    return {h["iteration"]: (h.get("efectiva"), h.get("psnr", h.get("psnr_cerebro")),
                             qsm.get(h["iteration"], {}))
            for h in hist}


def compara(a_dir: Path, b_dir: Path) -> None:
    a, b = np.load(a_dir / "traza.npy"), np.load(b_dir / "traza.npy")
    n = min(len(a), len(b))
    resto = [j for j in range(a.shape[1]) if j != 5]
    distinta = next((i for i in range(n)
                     if not np.array_equal(a[i, resto], b[i, resto], equal_nan=True)), None)
    ulps = [i + 1 for i in range(distinta if distinta is not None else n) if a[i, 5] != b[i, 5]]
    print(f"== {a_dir} contra {b_dir} ({len(a)} y {len(b)} filas)")
    if distinta is None:
        print(f"  idénticas fuera de ‖g‖ en las {n} filas comunes; ‖g‖ distinto en {ulps or 'ninguna'}")
    else:
        k = distinta
        cols = [NOMBRES_COLUMNA.get(j, str(j)) for j in resto
                if not np.array_equal(a[k, j], b[k, j], equal_nan=True)]
        print(f"  idénticas fuera de ‖g‖ hasta la {k}; primera distinta, la {k + 1}: {cols}")
        print(f"  ‖g‖ distinto antes de esa: {ulps or 'nunca'}"
              + (f" (máx. {max(abs(a[i - 1, 5] - b[i - 1, 5]) for i in ulps):.3g})" if ulps else ""))
        for f in (k - 1, k):
            if f >= 0:
                print(f"    fila {f + 1}: ‖g‖ {a[f, 5]:.6g} / {b[f, 5]:.6g}, razón "
                      f"{a[f, 5] / a[f, 6]:.2f}, rechazado {int(a[f, 8])} / {int(b[f, 8])}")
    va, vb = validaciones(a_dir), validaciones(b_dir)
    if not (va or vb):
        return
    print("  validaciones: it | A: efectiva, PSNR cerebro, QSM mín./final | B: ídem")
    for it in sorted(set(va) | set(vb)):
        fila = []
        for v in (va, vb):
            if it in v:
                ef, psnr, q = v[it]
                txt_psnr = f"{psnr:.3f} dB" if psnr is not None else "sin PSNR"
                txt_qsm = (f"{q['nrmse_min_pct']:.2f}/{q['nrmse_final_pct']:.2f} %"
                           if "nrmse_min_pct" in q else "sin QSM")
                fila.append(f"{ef}, {txt_psnr}, {txt_qsm}")
            else:
                fila.append("—")
        print(f"    {it} | {fila[0]} | {fila[1]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pares", nargs="+", help="carpeta_A:carpeta_B")
    for par in ap.parse_args().pares:
        if ":" not in par:
            sys.exit(f"se esperaba carpeta_A:carpeta_B, recibido {par!r}")
        x, y = par.split(":", 1)
        compara(Path(x), Path(y))


if __name__ == "__main__":
    main()
