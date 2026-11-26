"""Potencia del log-rank sobre los tiempos de evento (primera iteración con ‖g‖ > umbral), que es
el endpoint para comparar tasas de estallidos entre configuraciones (AGENTS.md, regla 5).

El modelo es Weibull (medido en 2D que el hazard crece con la iteración: k = 3.22, escala ≈ 5 600 a
censura 4 000; docs/porque-del-codigo.md). Puede ajustar (k, escala) sobre corridas reales
(`--ref-a`, `--ref-b`) o usar parámetros dados (`--k`, `--escala`):

    .venv/bin/python scripts/poder_logrank.py --razon 3 --n 12
    .venv/bin/python scripts/poder_logrank.py --ref-a 'runs/brazoA-*' --ref-b 'runs/brazoB-*'
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

# Parámetros Weibull medidos en las tandas 2D (12 semillas/brazo, censura 4 000): k = 3.22 y ~45 %
# de eventos antes de 4 000 iteraciones => escala ≈ 4000 / (-ln(0.55))^(1/3.22) ≈ 4 820.
K_BASE = 3.22
ESCALA_BASE = 4820.0
CENSURA_BASE = 4000
UMBRAL_GRAD = 1e4


def tiempos(patrones: list[str], umbral: float = UMBRAL_GRAD) -> tuple[np.ndarray, np.ndarray]:
    """(tiempo, evento) por corrida que coincida con `patrones`."""
    archivos = sorted({Path(d) / "traza.npy" if Path(d).is_dir() else Path(d)
                       for p in patrones for d in glob.glob(p)})
    if not archivos:
        sys.exit(f"ninguna traza coincide con {patrones}")
    T, D = [], []
    for ruta in archivos:
        a = np.load(ruta)
        i = np.where(a[:, 5] > umbral)[0]
        T.append(int(i[0]) + 1 if len(i) else len(a))
        D.append(bool(len(i)))
    return np.array(T, float), np.array(D, bool)


def ajusta_weibull(T: np.ndarray, D: np.ndarray) -> tuple[float, float]:
    if D.sum() == 0:
        sys.exit("sin eventos en la muestra: no se puede ajustar Weibull")
    f = lambda k: (D * np.log(T)).sum() / D.sum() + 1 / k - (T ** k * np.log(T)).sum() / (T ** k).sum()
    k = brentq(f, 0.2, 8.0)
    return float(k), float(((T ** k).sum() / D.sum()) ** (1 / k))


def logrank_z(Ta: np.ndarray, Da: np.ndarray, Tb: np.ndarray, Db: np.ndarray) -> float:
    O = E = V = 0.0
    for t in np.unique(np.concatenate([Ta[Da], Tb[Db]])):
        na = (Ta >= t).sum()
        nb = (Tb >= t).sum()
        n = na + nb
        if n < 2:
            continue
        da = (Da & (Ta == t)).sum()
        d = da + (Db & (Tb == t)).sum()
        O += da
        E += d * na / n
        V += d * (n - d) / (n - 1) * na * nb / n ** 2
    return float((O - E) / np.sqrt(V)) if V > 0 else 0.0


def poder(k: float, escala_a: float, escala_b: float, n: int, censura: int,
          reps: int = 4000, rng: np.random.Generator | None = None) -> float:
    rng = rng or np.random.default_rng(0)
    ok = 0
    for _ in range(reps):
        ta = escala_a * rng.weibull(k, n)
        tb = escala_b * rng.weibull(k, n)
        da, db = ta <= censura, tb <= censura
        z = logrank_z(np.minimum(ta, censura), da, np.minimum(tb, censura), db)
        ok += abs(z) > 1.96
    return ok / reps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref-a", nargs="+", help="patrones glob de carpetas/trazas del brazo A")
    ap.add_argument("--ref-b", nargs="+", help="patrones glob de carpetas/trazas del brazo B")
    ap.add_argument("--k", type=float, default=K_BASE, help="forma Weibull si no se pasa --ref-a")
    ap.add_argument("--escala", type=float, default=ESCALA_BASE,
                    help="escala Weibull del brazo A si no se pasa --ref-a")
    ap.add_argument("--censura", type=int, default=CENSURA_BASE, help="iteración de censura")
    ap.add_argument("--umbral-grad", type=float, default=UMBRAL_GRAD,
                    help="umbral de ‖g‖ (columna 5) que define un evento")
    ap.add_argument("--razon", type=float, default=None,
                    help="razón de hazard específica a evaluar junto con --n")
    ap.add_argument("--n", type=int, default=12, help="semillas por brazo para --razon")
    ap.add_argument("--reps", type=int, default=2000, help="réplicas Monte Carlo")
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    if a.ref_a:
        Ta, Da = tiempos(a.ref_a, a.umbral_grad)
        ka, ea = ajusta_weibull(Ta, Da)
        print(f"brazo A: {int(Da.sum())}/{len(Ta)} eventos, Weibull k={ka:.2f}, escala={ea:.0f}")
        if a.ref_b:
            Tb, Db = tiempos(a.ref_b, a.umbral_grad)
            kb, eb = ajusta_weibull(Tb, Db)
            z_obs = logrank_z(np.minimum(Ta, a.censura), Da & (Ta <= a.censura),
                              np.minimum(Tb, a.censura), Db & (Tb <= a.censura))
            k = (ka + kb) / 2
            print(f"brazo B: {int(Db.sum())}/{len(Tb)} eventos, Weibull k={kb:.2f}, escala={eb:.0f}"
                  f" | z observado={z_obs:+.2f}")
            print(f"\n{'n por brazo':>12s} {'poder':>7s}   (alfa 0.05, censura {a.censura})")
            for n in (6, 12, 20, 30, 50):
                print(f"{n:12d} {poder(k, ea, eb, n, a.censura, a.reps, rng):7.2f}")
        else:
            k = ka
    else:
        k, ea = a.k, a.escala
        p_ev = 1 - np.exp(-(a.censura / ea) ** k)
        print(f"referencia Weibull: k={k:.2f}, escala={ea:.0f}, censura={a.censura} "
              f"(eventos esperados en control: {100 * p_ev:.1f} %)")

    if a.razon is not None:
        eb2 = ea * a.razon ** (-1 / k)
        p = poder(k, ea, eb2, a.n, a.censura, a.reps, rng)
        print(f"\nrazón de hazard {a.razon:.2f} con n={a.n}/brazo: poder {p:.2f}")

    ns = (6, 12, 24)
    cab = f"\n{'razon de hazard':>16s} " + " ".join(f"{'n=' + str(n):>7s}" for n in ns)
    print(cab)
    print("-" * len(cab.strip()))
    for razon in (1.35, 2.0, 3.0, 5.0, 10.0):
        fila = [poder(k, ea, ea * razon ** (-1 / k), n, a.censura, a.reps, rng) for n in ns]
        print(f"{razon:16.2f} " + " ".join(f"{p:7.2f}" for p in fila))


if __name__ == "__main__":
    main()
