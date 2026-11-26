"""Lector del challenge QSM 2016 in vivo (Langkammer et al., MRM 2018): la fase real de una
orientación, con las claves de `qsm3d.carga_cosmos`.

    phase ≈ D ∗ χ   (ppm),   D = 1/3 − kz²/|k|²   (dipole_kernel_fansi.m:24-35, modo 0)

Los archivos son los de `data_challenge/` de FANSI-toolbox: `phs_tissue` (fase de tejido de la
orientación transversal, ya en ppm: «normalized by gyro*TE*B0», script_qsmchallenge.m:22),
`magn`, `msk` (la BET erosionada 5 vóxeles, :24), `chi_cosmos` (COSMOS de 12 orientaciones),
`chi_sti` (el tensor: `chi_33` es la componente que ve el campo con B0 en z), `ext_masks` y
`spatial_res`.

    CUDA_VISIBLE_DEVICES="" taskset -c 16-31 .venv/bin/python datasets/challenge2016.py

Ojo con la magnitud: viene enmascarada (cero exacto fuera de `msk`), así que no hay fondo del que
sacar σ_n: `sigma_n` es None. Es la misma `magn` (sin ruido) de la que sale el COSMOS simulado de
`datasets/qsm_cosmos`, cuyo `magn_use` es |magn·e^{iφ} + ruido| sin enmascarar
(script_cosmos_phantom.m:43-46).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.io

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from ddr import qsm3d  # noqa: E402

DIRECTORIO = RAIZ / "datasets/qsm_challenge2016"

# script_cosmos_phantom.m:27-28, los parámetros del escaneo de esta misma `magn`/`chi_cosmos`
# (Langkammer 2018: 3 T Siemens, que nominal 3 T da 2.8936 T reales).
TE_S = 25e-3
B0_T = 2.8936

# Ajuste φ ≈ a·(D∗χ) en `msk`, medido el 2026-11-11 (`python datasets/challenge2016.py`): contra
# χ_COSMOS, a = 1.080, correlación 0.828, residuo 56.07 % del campo (con un término constante,
# igual: la media de φ en msk es −2.5e-5 ppm); contra χ33, a = 1.070, 0.737 y 67.55 %. Los umbrales
# dejan margen alrededor de lo medido con COSMOS y separan ppm (a ≈ 1) de rad (a ≈ 19.35).
ESCALA_PPM = (0.9, 1.3)
CORRELACION_MIN = 0.75
RESIDUO_MAX_PCT = 65.0


# --- DIPOLO ----------------------------------------------------------------------------------

def dipolo_fansi(N: tuple[int, int, int], spatial_res) -> np.ndarray:
    """`dipole_kernel_fansi.m:24-35` (modo 0, B0 en z), en float32 como el `single` de MATLAB.

    Cada eje va de −⌊N/2⌋ a ⌈N/2⌉ − 1, dividido por su máximo absoluto y por el vóxel; el centro
    queda en el índice 0 (`ifftshift`) y vale 0 (:35). `meshgrid(y, x, z)` de MATLAB con las
    salidas [ky, kx, kz] es `indexing="ij"` sobre (x, y, z).
    """
    ejes = []
    for n, h in zip(N, np.asarray(spatial_res, dtype=np.float32).ravel()):
        k = np.arange(-(n // 2), -(-n // 2), dtype=np.float32)
        ejes.append(k / np.abs(k).max() / h)
    kx, ky, kz = np.meshgrid(*ejes, indexing="ij")
    k2 = kx * kx + ky * ky + kz * kz
    k2[k2 == 0] = np.finfo(np.float32).eps
    kernel = np.fft.ifftshift(np.float32(1 / 3) - kz * kz / k2).astype(np.float32)
    kernel[0, 0, 0] = 0.0
    return kernel


# --- RUIDO -----------------------------------------------------------------------------------

def sigma_fondo(magnitud: np.ndarray, fuera: np.ndarray) -> float | None:
    """σ_n de Rayleigh, √(⟨|m|²⟩/2), sobre los vóxeles `fuera` (aire). None si la magnitud es cero
    exacto en todos ellos: fue enmascarada y el fondo no dice nada del ruido.

    No prueba que `fuera` sea aire: si incluye cráneo o grasa, σ_n sale sobreestimada.
    """
    m = np.asarray(magnitud, dtype=np.float64)[fuera]
    if not np.any(m != 0):
        return None
    return float(np.sqrt(np.mean(m * m) / 2))


# --- CARGA -----------------------------------------------------------------------------------

def _mat(directorio: Path, nombre: str, clave: str | None = None) -> np.ndarray:
    return scipy.io.loadmat(directorio / f"{nombre}.mat")[clave or nombre]


def carga_challenge2016(directorio: str | Path = DIRECTORIO) -> dict:
    """El dict de `qsm3d.carga_cosmos` (vía `qsm3d.prepara_datos`, con `mascara` = msk, así que
    W2 = (magn·msk a media 1 en msk)²) con χ_COSMOS como `chi`, más:

    `chi_sti` (χ33 del tensor), `voxel_mm` (3,), `te_s`, `b0_t`, `fase_por_ppm` = GAMMA·B0·TE
    (rad por ppm, para pasar `phase` a radianes en el término no lineal) y `sigma_n` (None: la
    magnitud viene enmascarada; ver `sigma_fondo`).
    """
    directorio = Path(directorio)
    phase = _mat(directorio, "phs_tissue")
    magn = _mat(directorio, "magn")
    msk = _mat(directorio, "msk").astype(bool)
    chi = _mat(directorio, "chi_cosmos")
    chi33 = _mat(directorio, "chi_sti", "chi_33")
    voxel = _mat(directorio, "spatial_res").astype(np.float64).ravel()
    externas = scipy.io.loadmat(directorio / "ext_masks.mat")
    tejido = msk | externas["msk_tissue"].astype(bool) | externas["msk_deleted"].astype(bool)

    datos = qsm3d.prepara_datos(phase, dipolo_fansi(msk.shape, voxel), magn, chi, msk)
    datos.update(chi_sti=np.asarray(chi33, dtype=np.float32), voxel_mm=voxel, te_s=TE_S,
                 b0_t=B0_T, fase_por_ppm=qsm3d.GAMMA * B0_T * TE_S,
                 sigma_n=sigma_fondo(magn, ~tejido))
    return datos


# --- VERIFICACIONES --------------------------------------------------------------------------

def campo_de(chi: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """D ∗ χ con el kernel centrado en 0: `real(ifftn(fftn(chi).*kernel))`."""
    return np.real(np.fft.ifftn(np.fft.fftn(chi) * kernel))


def ajuste_escala(phase: np.ndarray, campo: np.ndarray, mascara: np.ndarray) -> dict:
    """Mínimos cuadrados phase ≈ a·campo en `mascara`: a, la correlación de Pearson y el residuo
    ‖phase − a·campo‖/‖phase‖. a ≈ 1 dice que `phase` está en las unidades de χ (ppm); ≈
    GAMMA·B0·TE (19.35), en radianes. El residuo incluye el fondo mal quitado y la anisotropía."""
    p = phase[mascara].astype(np.float64)
    c = campo[mascara].astype(np.float64)
    a = float(p @ c / (c @ c))
    return {"a": a, "correlacion": float(np.corrcoef(p, c)[0, 1]),
            "residuo_pct": float(100 * np.linalg.norm(p - a * c) / np.linalg.norm(p))}


def main() -> None:
    d = carga_challenge2016()
    M = d["mascara"]
    print(f"voxel_mm {d['voxel_mm']}, fase_por_ppm {d['fase_por_ppm']:.4f} rad/ppm, "
          f"sigma_n {d['sigma_n']}, |M| {int(M.sum())}")
    for nombre, chi in (("chi_cosmos", d["chi"]), ("chi_33", d["chi_sti"])):
        r = ajuste_escala(d["phase"], campo_de(chi, d["kernel"]), M)
        print(f"phs_tissue ~ a*(D*{nombre:10s}): a = {r['a']:.4f}, "
              f"corr = {r['correlacion']:.4f}, residuo = {r['residuo_pct']:.2f} %")
    print(f"NRMSE chi_33 contra chi_cosmos en msk: "
          f"{qsm3d.nrmse_pct(d['chi_sti'], d['chi'], M):.2f} %")

    cosmos = RAIZ / "datasets/qsm_cosmos"
    if (cosmos / "params.mat").is_file():
        params = scipy.io.loadmat(cosmos / "params.mat")
        print(f"kernel de params.mat: max|dif| = "
              f"{np.abs(params['kernel'] - d['kernel']).max():.3g}")
        msk_c = scipy.io.loadmat(cosmos / qsm3d.COSMOS_MSK)["msk"].astype(bool)
        chi_c = scipy.io.loadmat(cosmos / "chi_cosmos.mat")["chi_cosmos"]
        chi_v = _mat(DIRECTORIO, "chi_cosmos")
        magn = _mat(DIRECTORIO, "magn")
        dif = params["magn_use"] - magn
        print(f"msk igual: {bool(np.array_equal(msk_c, M))}; chi_cosmos igual: "
              f"{bool(np.array_equal(chi_c, chi_v))}; magn_use - magn en msk: "
              f"{100 * np.linalg.norm(dif[M]) / np.linalg.norm(magn[M]):.2f} % (rel.), "
              f"max fuera {np.abs(dif[~M]).max():.4f}")
        datos_c = qsm3d.carga_cosmos(cosmos, mascara="desafio")
        print(f"W2 COSMOS simulado contra W2 in vivo en msk: "
              f"{qsm3d.nrmse_pct(datos_c['W2'], d['W2'], M):.2f} % (rel.)")


if __name__ == "__main__":
    main()
