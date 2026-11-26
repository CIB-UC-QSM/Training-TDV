"""Los dos sujetos del abstract con las máscaras de sus desafíos, en el ADMM y en la evaluación.

COSMOS: `msk.mat` del desafío 2016 (`qsm3d.carga_cosmos(..., mascara="desafio")`). Sim2: la de
evaluación del QSM Challenge 2.0, `Sim2Snr1/MaskBrainExtracted.nii.gz` (Zenodo 4559541, Stage 2),
en la grilla de `sim2.npz`; `mask_final` es esa misma dilatada hasta 3 vóxeles, donde el χ de
referencia no generó el campo (mensaje de la sesión DIRECTOR, 28-10). El peso es el de
`qsm3d.prepara_datos`: la magnitud (√W² de `sim2.npz`) en la máscara, normalizada a media 1 en ella
y al cuadrado.
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

RAMA = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(RAMA))
from ddr import qsm3d  # noqa: E402

MASCARA_SIM2 = RAMA / "datasets/qsm_challenge2/datos/Sim2Snr1/MaskBrainExtracted.nii.gz"
EROSIONES = 13              # capas de la máscara de evaluación, 0 (el borde) a 12


def carga_cosmos() -> dict:
    return qsm3d.carga_cosmos(RAMA / "datasets/qsm_cosmos", mascara="desafio")


def carga_sim2() -> dict:
    z = np.load(RAMA / "datasets/qsm_sim2/sim2.npz")
    M = np.asarray(nib.load(MASCARA_SIM2).dataobj) > 0
    if M.shape != z["phase"].shape or (M & ~z["mascara"].astype(bool)).any():
        raise ValueError("MaskBrainExtracted no cae en la grilla de sim2.npz")
    phase, kernel = z["phase"].astype(np.float32), z["kernel"].astype(np.float32)
    W = np.sqrt(z["W2"].astype(np.float32)) * M
    W /= W[M].mean()
    W2 = W * W
    return {"phase": phase, "kernel": kernel, "K2": kernel * kernel, "W2": W2, "Wy": W2 * phase,
            "mascara": M, "chi": z["chi"].astype(np.float32), "mascara_eval": M}


def carga_sujetos() -> dict:
    return {"COSMOS": carga_cosmos(), "Sim2": carga_sim2()}


def erosiones(m: np.ndarray) -> list[np.ndarray]:
    eros = [m]
    for _ in range(EROSIONES - 1):
        eros.append(ndimage.binary_erosion(eros[-1]))
    return eros


def xsim_mapa(pred, gt, m) -> np.ndarray:
    """El mapa de `qsm3d.xsim`, para promediarlo en otra máscara."""
    p, g = np.where(m, pred, 0.0).astype(np.float64), np.where(m, gt, 0.0).astype(np.float64)

    def f(v):
        return ndimage.gaussian_filter(v, 1.5, mode="nearest", truncate=2.0)
    c1, c2 = 0.01 ** 2, 0.001 ** 2
    m1, m2 = f(p), f(g)
    s1, s2, s12 = f(p * p) - m1 * m1, f(g * g) - m2 * m2, f(p * g) - m1 * m2
    return ((2 * m1 * m2 + c1) * (2 * s12 + c2)) / ((m1 * m1 + m2 * m2 + c1) * (s1 + s2 + c2))


def por_profundidad(chi, gt, eros) -> dict:
    mapa = xsim_mapa(chi, gt, eros[0])
    capas = [eros[e] & ~eros[e + 1] for e in range(EROSIONES - 1)] + [eros[-1]]
    return {"nrmse": [qsm3d.nrmse_pct(chi, gt, m) for m in eros],
            "xsim": [float(mapa[m].mean()) for m in eros],
            "rmse_capa": [float(np.sqrt(np.mean((chi[c] - gt[c]) ** 2))) for c in capas]}
