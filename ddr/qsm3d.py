"""Evaluación QSM del regularizador: ADMM plug-and-play con TDV como denoiser.

    min_chi  ½‖W(D chi − phase)‖² + R(chi),   con z2 = D chi y z_i = chi como variables partidas

Es el protocolo de `../tdv/wTDV_QSM_torch_3d.py` con k denoisers (k = 3, su pseudo-3D; k = 1, la
red 3D sobre el volumen entero): z_i = M·D_i(alpha·M·(chi + s_i))/alpha, con `alpha` llevando la
std de χ₀ en la máscara a `target_std`. `estabilidad` mide (T/S)·lambda_max(hess_R(x)). El porqué,
en docs/porque-del-codigo.md, «## ddr/qsm3d.py».
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io
import torch
from scipy import ndimage, signal

from .data3d import _recorte_centrado

__all__ = [
    "MU", "MU2", "TARGET_STD", "MAX_ITER", "TOL", "CORTE",
    "DATOS_MODELOS", "FASE_POR_PPM_COSMOS", "FASE_POR_PPM_SIM2", "MU3",
    "ITERS_ESTABILIDAD", "SEMILLA_ESTABILIDAD", "UMBRAL_ESTABILIDAD", "LADO_ESTABILIDAD",
    "prepara_datos",
    "carga_cosmos",
    "nrmse_pct",
    "admm_wtdv",
    "denoiser_3d",
    "punto_qsm3d",
    "estabilidad",
    "cortes_centrales",
    "lamina_qsm",
    "lamina_denoising",
]

Denoiser = Callable[[torch.Tensor], torch.Tensor]

# --- PROTOCOLO DEL AUTOR ---------------------------------------------------------------------
# Por línea de `../tdv/wTDV_QSM_torch_3d.py`: la referencia de 25.94 % de NRMSE. No tocar.
MU = 0.008                   # :25
MU2 = 1.0                    # :52, peso del split del término de datos
# El cono del dipolo: donde μ₂·D² < μ, el x-update pesa más el prior que el dato.
UMBRAL_CONO = math.sqrt(MU / MU2)
SIM2_ARCHIVO = "sim2.npz"    # lo que deja `datasets/arma_sim2_me.py`
# "autor": el skull-stripping de :36-45; "desafio": el `msk.mat` del desafío COSMOS 2016.
MASCARAS_COSMOS = ("autor", "desafio")
COSMOS_MSK = "msk.mat"
TARGET_STD = 0.06            # :25, std de alpha·chi_0 en la máscara
MAX_ITER = 100               # :46
TOL = 1.15                   # :47, :193: por debajo, el ADMM se da por convergido
CORTE = 1.30                 # :48, :179: convergido, corta si el update lo pasa

# --- TÉRMINO DE DATOS NO LINEAL (FANSI) ------------------------------------------------------
# "nolineal" y "l1": el z2 de `nlTV.m` y de `Inversion/L1-QSM/nlL1TV.m` del FANSI-toolbox, por
# línea, con la fase en radianes (ppm·γ·B0·TE).
DATOS_MODELOS = ("lineal", "nolineal", "l1")
GAMMA = 2 * math.pi * 42.58  # rad por ppm, por T y por s
FASE_POR_PPM_COSMOS = GAMMA * 2.8936 * 25e-3   # B0 y TE de `script_cosmos_phantom.m:27-31`
FASE_POR_PPM_SIM2 = GAMMA * 7.0 * 8e-3         # B0 = 7 T, TE = 8 ms
MU3 = 1.0                    # nlL1TV.m:58-62, peso del split z3 = exp(i·z2) − exp(i·φ)
TOL_NEWTON = 1e-6            # nlTV.m:212, nlL1TV.m:88-93
NEWTON_NOLINEAL = 10         # nlTV.m:155
NEWTON_L1 = 4                # nlL1TV.m:242
PISO_NEWTON_L1 = 0.05        # nlL1TV.m:248, |denominador| mínimo del paso de Newton

# --- MÁSCARA DEL AUTOR (`wTDV_QSM_torch_3d.py:36-45`) ----------------------------------------
UMBRAL_SOLIDO = 0.05         # :36, sobre la magnitud cruda
FRACCION_MEDIA = 0.05        # :39, fracción de la media en el cerebro
ITER_CIERRE = 2              # :42
SIGMA_SUAVIZADO = 1.0        # :45, gaussiana sobre la máscara binaria,
UMBRAL_SUAVIZADO = 0.5       # :45, umbralizada otra vez

# --- ESTABILIDAD (docs/porque-del-codigo.md, ESTABILIDAD de ddr/qsm3d.py) --------------------
ITERS_ESTABILIDAD = 40       # productos Hessiano-vector de la iteración de potencia
SEMILLA_ESTABILIDAD = 11
UMBRAL_ESTABILIDAD = 2.0     # |1 − (T/S)·lambda| < 1 sólo si 0 < (T/S)·lambda < 2
LADO_ESTABILIDAD = 96

# --- LÁMINAS ---------------------------------------------------------------------------------
RANGO_QSM = (-0.1, 0.1)      # ppm, el de wTDV_QSM_torch_3d.py:222
RANGO_DENOISING = (0.0, 1.0)
AMPLIACION_ERROR = 5.0       # el ruido de sigma 25/255 queda en medio rango
# Un ángulo por corte, en la convención de `_gira`: los tres cortes, derechos.
ORIENTACION_COSMOS = (-90, -90, 90)  # los de wTDV_QSM_torch_3d.py:222
ORIENTACION_T1 = (-90, -90, -90)
SEPARACION = 2               # píxeles blancos entre cortes y entre filas


# --- DATOS -----------------------------------------------------------------------------------

def prepara_datos(phase: np.ndarray, kernel: np.ndarray, magnitud: np.ndarray,
                  chi: np.ndarray | None = None,
                  mascara: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """El preprocesamiento de `wTDV_QSM_torch_3d.py:21,36-51`, operación por operación.

    `kernel` es el dipolo en k-space con el centro en el índice 0. Devuelve `phase`, `kernel`,
    `K2` = conj(D)·D, `W2` (la magnitud enmascarada, a media 1 y al cuadrado), `Wy` = W2·phase,
    `mascara` (la de alpha: la dada, o la del autor) y, con `chi`, `mascara_eval` = chi != 0.
    """
    phase = np.asarray(phase, dtype=np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)
    weight = np.asarray(magnitud, dtype=np.float32)
    K2 = np.conj(kernel) * kernel

    if mascara is not None:
        refined_mask = np.asarray(mascara, dtype=bool)
    else:
        brain_solid = ndimage.binary_fill_holes(weight > UMBRAL_SOLIDO)
        mean_brain = np.mean(weight[brain_solid])
        brain_clean = brain_solid & (weight > FRACCION_MEDIA * mean_brain)
        brain_closed = ndimage.binary_closing(brain_clean, structure=np.ones((3, 3, 3)),
                                              iterations=ITER_CIERRE)
        brain_final = ndimage.binary_fill_holes(brain_closed)
        refined_mask = (ndimage.gaussian_filter(brain_final.astype(np.float32),
                                                sigma=SIGMA_SUAVIZADO) > UMBRAL_SUAVIZADO)

    # :46-48, en float32 y en este orden.
    weight = weight * refined_mask
    weight /= weight[refined_mask].mean()
    weight *= weight

    datos = {"phase": phase, "kernel": kernel, "K2": K2, "W2": weight, "Wy": weight * phase,
             "mascara": refined_mask}
    if chi is not None:
        datos["chi"] = np.asarray(chi, dtype=np.float32)
        datos["mascara_eval"] = datos["chi"] != 0
    return datos


def carga_cosmos(directorio: str | Path, mascara: str = "autor") -> dict[str, np.ndarray]:
    """`params.mat` y `chi_cosmos.mat` de `directorio`, preparados como en el script; con
    `mascara` = "desafio", con `msk.mat` en lugar de la máscara del autor."""
    if mascara not in MASCARAS_COSMOS:
        raise ValueError(f"mascara = {mascara!r}: es una de {MASCARAS_COSMOS}")
    directorio = Path(directorio)
    params = scipy.io.loadmat(directorio / "params.mat")
    chi = scipy.io.loadmat(directorio / "chi_cosmos.mat")["chi_cosmos"]
    msk = (scipy.io.loadmat(directorio / COSMOS_MSK)["msk"] if mascara == "desafio" else None)
    return prepara_datos(params["phase_use"], params["kernel"], params["magn_use"], chi, msk)


def carga_sim2(directorio: str | Path) -> dict[str, np.ndarray]:
    """`sim2.npz` de `directorio`, con las claves de `carga_cosmos`. Sin `mascara_eval` en el
    archivo, las métricas se miden en `mascara`."""
    z = np.load(Path(directorio) / SIM2_ARCHIVO)
    phase, kernel, W2 = (z[k].astype(np.float32) for k in ("phase", "kernel", "W2"))
    M = z["mascara"].astype(bool)
    Me = z["mascara_eval"].astype(bool) if "mascara_eval" in z.files else M
    if Me.shape != M.shape:
        raise ValueError(f"{SIM2_ARCHIVO}: mascara_eval {Me.shape} y mascara {M.shape}")
    return {"phase": phase, "kernel": kernel, "K2": kernel * kernel, "W2": W2, "Wy": W2 * phase,
            "mascara": M, "chi": z["chi"].astype(np.float32), "mascara_eval": Me}


def nrmse_pct(pred: np.ndarray, gt: np.ndarray, mascara: np.ndarray | None = None) -> float:
    """100·‖pred − gt‖/‖gt‖ sobre `mascara`: el `rmse` de `../tdv/ddr/utils.py:91`."""
    if mascara is None:
        mascara = np.ones_like(pred, dtype=bool)
    return float(100 * (np.linalg.norm(pred[mascara] - gt[mascara]) / np.linalg.norm(gt[mascara])))


# --- MÉTRICAS DE χ ---------------------------------------------------------------------------

def _enmascara(v: np.ndarray, m: np.ndarray) -> np.ndarray:
    """`v` con ceros fuera de `m`, en float64."""
    return np.where(m, v, 0).astype(np.float64)


def _log_fansi(lado: int = 15, sigma: float = 1.5) -> np.ndarray:
    """El laplaciano de gaussiana de `compute_hfen.m` de FANSI: 15³, σ = 1.5, de suma cero."""
    r = (lado - 1) // 2
    x, y, z = np.meshgrid(*(np.arange(-r, r + 1, dtype=np.float64),) * 3, indexing="ij")
    d2 = x * x + y * y + z * z
    h = np.exp(-d2 / (2 * sigma ** 2))
    h /= h.sum()
    H = (d2 / sigma ** 4 - 3 / sigma ** 2) * h
    return H - H.sum() / H.size


def hfen_pct(pred: np.ndarray, gt: np.ndarray, mascara: np.ndarray) -> float:
    """El HFEN de FANSI: el NRMSE (%) entre los mapas filtrados con `_log_fansi`, con ceros fuera
    de `mascara`."""
    H = _log_fansi()
    g = _enmascara(gt, mascara)
    error = signal.fftconvolve(_enmascara(pred, mascara) - g, H, mode="same")
    return float(100 * np.linalg.norm(error) / np.linalg.norm(signal.fftconvolve(g, H, mode="same")))


def xsim(pred: np.ndarray, gt: np.ndarray, mascara: np.ndarray) -> float:
    """El XSIM de `compute_xsim.m` de FANSI: un SSIM en ppm con L = 1 y K = (0.01, 0.001),
    promediado en `mascara`. 1 es idéntico."""
    p, g = _enmascara(pred, mascara), _enmascara(gt, mascara)

    def f(v):
        return ndimage.gaussian_filter(v, 1.5, mode="nearest", truncate=2.0)

    c1, c2 = 0.01 ** 2, 0.001 ** 2
    m1, m2 = f(p), f(g)
    s1, s2, s12 = f(p * p) - m1 * m1, f(g * g) - m2 * m2, f(p * g) - m1 * m2
    mapa = ((2 * m1 * m2 + c1) * (2 * s12 + c2)) / ((m1 * m1 + m2 * m2 + c1) * (s1 + s2 + c2))
    return float(mapa[mascara].mean())


def residuo_dato_pct(chi: np.ndarray, datos: dict[str, np.ndarray]) -> float:
    """100·‖W·(φ − D∗χ)‖/‖W·φ‖ en `mascara`. Por debajo del de χ_GT, el mapa ajusta ruido."""
    campo = np.real(np.fft.ifftn(datos["kernel"] * np.fft.fftn(chi)))
    W, M = np.sqrt(datos["W2"].astype(np.float64)), datos["mascara"]
    return float(100 * np.linalg.norm((W * (datos["phase"] - campo))[M])
                 / np.linalg.norm((W * datos["phase"])[M]))


def factor_cono(chi: np.ndarray, gt: np.ndarray, datos: dict[str, np.ndarray]) -> float:
    """La fracción de la energía del error en el cono del dipolo (|D| < UMBRAL_CONO) sobre la
    fracción del k-space que es cono. 1 es un error blanco; más de 1, rayas."""
    E2 = np.abs(np.fft.fftn(_enmascara(chi - gt, datos["mascara_eval"]))) ** 2
    cono = np.abs(datos["kernel"]) < UMBRAL_CONO
    E2.flat[0], cono.flat[0] = 0.0, False
    return float(E2[cono].sum() / E2.sum() / cono.mean())


def metricas_chi(chi: np.ndarray, datos: dict[str, np.ndarray]) -> dict[str, float]:
    """NRMSE, HFEN y XSIM contra `datos["chi"]` en `mascara_eval`, residuo del dato y factor del
    cono."""
    gt, Me = datos["chi"], datos["mascara_eval"]
    return {"nrmse_pct": nrmse_pct(chi, gt, Me), "hfen_pct": hfen_pct(chi, gt, Me),
            "xsim": xsim(chi, gt, Me), "residuo_dato_pct": residuo_dato_pct(chi, datos),
            "factor_cono": factor_cono(chi, gt, datos)}


# --- ADMM ------------------------------------------------------------------------------------

def _z2_nolineal(rhs_z2: torch.Tensor, phase: torch.Tensor, W: torch.Tensor,
                 mu2: float) -> torch.Tensor:
    """`nlTV.m:149-163`: el z2 que anula W·sin(z2 − φ) + μ₂·z2 − rhs, por Newton desde rhs/μ₂.
    W es el peso al cuadrado."""
    z2 = rhs_z2 / mu2
    delta, inn = math.inf, 0
    while delta > TOL_NEWTON and inn < NEWTON_NOLINEAL:
        inn += 1
        norm_old = torch.linalg.vector_norm(z2)
        update = (W * torch.sin(z2 - phase) + mu2 * z2 - rhs_z2) / (W * torch.cos(z2 - phase) + mu2)
        z2 = z2 - update
        delta = (torch.linalg.vector_norm(update) / norm_old).item()
    return z2


def _prox_l1_complejo(Y: torch.Tensor, umbral: torch.Tensor) -> torch.Tensor:
    """`nlL1TV.m:232`: max(|Y| − umbral, 0)·sign(Y), con el sign complejo de MATLAB, Y/|Y|."""
    return torch.clamp(Y.abs() - umbral, min=0) * torch.sgn(Y)


def _z2_l1(rhs_z2: torch.Tensor, IS: torch.Tensor, z3: torch.Tensor, s3: torch.Tensor,
           mu2: float, mu3: float) -> torch.Tensor:
    """`nlL1TV.m:234-256`: el z2 que acerca exp(i·z2) a IS + z3 − s3 y z2 a rhs/μ₂, por Newton;
    corta si un paso relativo crece (después de darlo)."""
    z2 = rhs_z2 / mu2
    y = IS + z3 - s3
    corrido = torch.angle(y) + 1j * torch.log(y.abs())   # z2 − yphase − i·log(ym) = z2 − corrido
    delta, inn = math.inf, 0
    while delta > TOL_NEWTON and inn < NEWTON_L1:
        inn += 1
        norm_old = torch.linalg.vector_norm(z2)
        arg = z2 - corrido
        temp = mu3 * torch.cos(arg) + mu2
        update = torch.real((mu3 * torch.sin(arg) + mu2 * z2 - rhs_z2)
                            / (torch.clamp(temp.abs(), min=PISO_NEWTON_L1) * torch.sgn(temp)))
        z2 = z2 - update
        delta_new = (torch.linalg.vector_norm(update) / norm_old).item()
        if delta_new > delta:
            break
        delta = delta_new
    return z2


def admm_wtdv(denoisers: Sequence[Denoiser], datos: dict[str, np.ndarray], *, mu: float = MU,
              mu2: float = MU2, target_std: float = TARGET_STD, max_iter: int = MAX_ITER,
              tol: float = TOL, corte: float = CORTE, subidas_para_cortar: int = 0,
              device: str | torch.device,
              al_iterar: Callable[[int, float, float], None] | None = None,
              datos_modelo: str = "lineal", fase_por_ppm: float | None = None,
              mu3: float = MU3, lambda_l1: float = 1.0,
              mu_por_alfa: float | None = None,
              con_chi: Callable[[int, np.ndarray], None] | None = None) -> dict[str, Any]:
    """El bucle de `wTDV_QSM_torch_3d.py:166-230` (con máscaras) con k = len(denoisers) splits del
    prior.

    Cada denoiser es v -> z sobre `[Z, Y, X]` float32; alpha y la máscara M van acá:
    z_i = M·D_i(alpha·M·v_i)/alpha. `nrmse` y `x_update` tienen una entrada por x-update; el NRMSE
    se mide sobre M·chi (NaN sin `chi` en `datos`). `motivo`: "corte", "max_iter", "no_finito" o
    "empeora". `al_iterar(t, x_update, nrmse)` y `con_chi(t, chi)` se llaman en cada x-update.

    - `subidas_para_cortar` = n > 0: para si el NRMSE sube n veces seguidas y devuelve el chi de
      menor NRMSE visto. Mira la referencia: sirve para comparar checkpoints.
    - `datos_modelo`: "lineal" (el del autor), "nolineal" (`nlTV.m`) o "l1" (`nlL1TV.m`, con el
      split z3 de peso `mu3` y W₁ = `lambda_l1`·√W²/max √W²). Los no lineales pesan como FANSI (W²
      con máximo 1) y trabajan en radianes (`fase_por_ppm`); lo devuelto vuelve a ppm.
    - `mu_por_alfa` = k: μ = k·α desde t = 1 (χ₀ sale con `mu`); el resultado lleva el μ final.
    """
    if subidas_para_cortar and datos.get("chi") is None:
        raise ValueError("subidas_para_cortar mira el NRMSE: necesita `chi` en `datos`")
    if datos_modelo not in DATOS_MODELOS:
        raise ValueError(f"datos_modelo {datos_modelo!r}: uno de {DATOS_MODELOS}")
    if datos_modelo != "lineal" and fase_por_ppm is None:
        raise ValueError(f"datos_modelo {datos_modelo!r} trabaja en radianes: falta fase_por_ppm")
    escala = 1.0 if datos_modelo == "lineal" else float(fase_por_ppm)
    t0 = time.perf_counter()
    k = len(denoisers)
    kernel, K2, weight, Wy, mask = (torch.from_numpy(np.ascontiguousarray(datos[c])).to(device)
                                    for c in ("kernel", "K2", "W2", "Wy", "mascara"))
    chi_gt, mascara_eval = datos.get("chi"), datos.get("mascara_eval")
    mask_f = mask.float()

    N = kernel.shape
    z = [torch.zeros(N, dtype=torch.float32, device=device) for _ in range(k)]
    s = [torch.zeros(N, dtype=torch.float32, device=device) for _ in range(k)]
    qsm = torch.zeros(N, dtype=torch.float32, device=device)
    weight_mu2 = weight + mu2
    denominator = mu2 * K2 + mu
    if datos_modelo != "lineal":
        # Como FANSI: la fase en radianes y el peso con máximo 1. Con media 1, W² llega a ~10 y el
        # Newton de nlTV diverge.
        phase = torch.from_numpy(np.ascontiguousarray(datos["phase"])).to(device) * escala
        weight = weight / weight.max()
        weight_mu2 = weight + mu2
        Wy = weight * phase
    if datos_modelo == "l1":
        W1 = lambda_l1 * torch.sqrt(weight)
        IS = torch.exp(1j * phase)                                       # nlL1TV.m:108
        s3 = torch.zeros(N, dtype=IS.dtype, device=device)               # :134
        z2 = W1 * phase / W1.max()                                       # :127
    else:
        # El `isPrecond` de nlTV.m:57: el mismo arranque que el lineal.
        z2 = Wy / weight_mu2
    s2 = torch.zeros(N, dtype=torch.float32, device=device)

    nrmse: list[float] = []
    x_update: list[float] = []
    converged, motivo, alpha = False, "max_iter", 1.0
    subidas, mejor_nrmse, mejor_qsm = 0, math.inf, None   # para `subidas_para_cortar`
    chi0 = None
    for t in range(max_iter):
        qsm_old = qsm.clone()

        # --- x-UPDATE: cerrado en Fourier ----------------------------------------------------
        fft_z2_s2 = torch.fft.fftn(z2 - s2)
        fft_z_s = [torch.fft.fftn(zi - si) for zi, si in zip(z, s)]
        suma = fft_z_s[0]
        for f in fft_z_s[1:]:      # en el orden de `fx + fy + fz` (:151)
            suma = suma + f
        numerator = mu2 * kernel * fft_z2_s2 + (mu / k) * suma
        qsm = torch.real(torch.fft.ifftn(numerator / denominator)).to(torch.float32)

        if t == 0:
            # La primera reconstrucción, sin la red, en ppm.
            chi0 = (qsm * mask_f).cpu().numpy() / escala
            qsm_std = torch.std(qsm[mask])
            alpha = target_std / qsm_std.item() if qsm_std.item() > 0 else 1.0
            if mu_por_alfa is not None:
                mu = mu_por_alfa * alpha * escala      # α en ppm: α_rad·escala
                denominator = mu2 * K2 + mu

        # Sin enmascarar, como :189: es el criterio de parada, no una métrica.
        x_update.append((100 * torch.sqrt(torch.mean((qsm - qsm_old) ** 2))
                         / torch.sqrt(torch.mean(qsm ** 2))).item())
        chi_t = ((qsm * mask_f).cpu().numpy() / escala
                 if chi_gt is not None or con_chi is not None else None)
        nrmse.append(nrmse_pct(chi_t, chi_gt, mascara_eval) if chi_gt is not None else math.nan)
        if con_chi is not None:
            con_chi(t, chi_t)
        if al_iterar is not None:
            al_iterar(t, x_update[-1], nrmse[-1])

        if subidas_para_cortar:
            subidas = subidas + 1 if t > 0 and nrmse[-1] > nrmse[-2] else 0
            if nrmse[-1] < mejor_nrmse:
                mejor_nrmse, mejor_qsm = nrmse[-1], qsm.clone()
            if subidas >= subidas_para_cortar:
                motivo = "empeora"
                break
        # El corte de :179 mira el update de la iteración anterior.
        if converged and x_update[-2] > corte:
            motivo = "corte"
            break
        # Fuera del script, que seguiría con NaN hasta MAX_ITER.
        if not math.isfinite(x_update[-1]):
            motivo = "no_finito"
            break
        if x_update[-1] < tol:
            converged = True

        FhDFx = torch.real(torch.fft.ifftn(kernel * torch.fft.fftn(qsm))).to(torch.float32)

        # --- PASO PROXIMAL: un denoiser por split (:200-214) ---------------------------------
        for i, denoiser in enumerate(denoisers):
            z[i] = denoiser(alpha * ((qsm + s[i]) * mask_f)) / alpha * mask_f
        for i in range(k):
            s[i] += qsm - z[i]

        # --- z2 Y SU DUAL: el único paso que cambia con `datos_modelo` ------------------------
        if datos_modelo == "lineal":
            z2 = (Wy + mu2 * (FhDFx + s2)) / weight_mu2
        elif datos_modelo == "nolineal":
            z2 = _z2_nolineal(mu2 * (FhDFx + s2), phase, weight, mu2)    # nlTV.m:149-163
        else:
            z3 = _prox_l1_complejo(torch.exp(1j * z2) - IS + s3, W1 / mu3)  # nlL1TV.m:231-232
            z2 = _z2_l1(mu2 * (FhDFx + s2), IS, z3, s3, mu2, mu3)        # :234-256
        s2 += FhDFx - z2
        if datos_modelo == "l1":
            s3 = torch.exp(1j * z2) - IS + s3 - z3                        # :261

    finitos = [(v, t) for t, v in enumerate(nrmse) if math.isfinite(v)]
    nrmse_min, it_min = min(finitos) if finitos else (math.nan, -1)
    nrmse_final = nrmse[-1]
    if mejor_qsm is not None and motivo != "no_finito":
        qsm, nrmse_final = mejor_qsm, mejor_nrmse
    return {
        "chi": (qsm * mask_f).cpu().numpy() / escala, "chi0": chi0, "nrmse": nrmse,
        "x_update": x_update, "alpha": alpha * escala,
        "iteraciones": len(nrmse), "motivo": motivo, "nrmse_final": nrmse_final,
        "nrmse_min": nrmse_min, "it_min": it_min, "k": k, "mu": mu,
        "datos_modelo": datos_modelo, "fase_por_ppm": escala,
        "segundos": time.perf_counter() - t0,
    }


def denoiser_3d(modelo: torch.nn.Module, *, autocast_dtype: torch.dtype | None = None) -> Denoiser:
    """`VNet3D` sobre el volumen entero, sin grad: v `[Z, Y, X]` -> x_S, en el device de v."""
    def denoiser(v: torch.Tensor) -> torch.Tensor:
        x = v.to(torch.float32)[None, None]
        with torch.no_grad(), torch.autocast(v.device.type, dtype=autocast_dtype,
                                             enabled=autocast_dtype is not None):
            # `clone`: x_S es una vista que mantendría vivos los S+1 estados.
            return modelo(x, x)[-1].float()[0, 0].clone()
    return denoiser


# --- ESTABILIDAD -----------------------------------------------------------------------------

def punto_qsm3d(datos: dict[str, np.ndarray], lado: int = LADO_ESTABILIDAD, *,
                device: str | torch.device = "cpu", mu: float = MU, mu2: float = MU2,
                target_std: float = TARGET_STD) -> np.ndarray:
    """La entrada del primer denoiser de `admm_wtdv` con k = 1, alpha·M·chi_0, recortada a un cubo
    `lado`^3 centrado en la máscara. Sale de correr el ADMM una iteración, así que es la del ADMM
    por construcción."""
    forma = datos["mascara"].shape
    if not 1 <= lado <= min(forma):
        raise ValueError(f"lado {lado}: tiene que estar entre 1 y {min(forma)}, el menor eje de "
                         f"{forma}")
    entradas: list[torch.Tensor] = []

    def guarda(v: torch.Tensor) -> torch.Tensor:
        entradas.append(v.clone())
        return v

    admm_wtdv([guarda], datos, mu=mu, mu2=mu2, target_std=target_std, max_iter=1, device=device)
    if not entradas:
        raise ValueError("el ADMM no llegó al primer denoiser: chi_0 no es finito")
    v = entradas[0].cpu().numpy()
    return np.ascontiguousarray(v[_recorte_centrado(datos["mascara"], lado)])


@contextlib.contextmanager
def _sin_tf32(activo: bool) -> Iterator[None]:
    """Convoluciones y matmul en float32 IEEE (sin TF32) mientras dura; los flags se restauran."""
    if not activo:
        yield
        return
    conv, matmul = torch.backends.cudnn.conv, torch.backends.cuda.matmul
    previos = (conv.fp32_precision, matmul.fp32_precision)
    conv.fp32_precision = matmul.fp32_precision = "ieee"
    try:
        yield
    finally:
        conv.fp32_precision, matmul.fp32_precision = previos


def estabilidad(modelo: torch.nn.Module, x: torch.Tensor | np.ndarray, *,
                iters: int = ITERS_ESTABILIDAD,
                semilla: int = SEMILLA_ESTABILIDAD) -> dict[str, float | int]:
    """lambda_max(hess_R(x)) por iteración de potencia, y el número del paso (T/S)·lambda_max.

    `x` es `[D, H, W]` o `[B, C, D, H, W]`. Hessiano-vector exacto, sin autocast ni TF32, sin
    tocar el generador global. lambda_max es el módulo del autovalor dominante; `rayleigh` da el
    signo.
    """
    t0 = time.perf_counter()
    R = modelo.R
    peso = next(R.parameters())
    x = torch.as_tensor(x)
    if x.ndim == 3:
        x = x[None, None]
    x = x.detach().to(device=peso.device, dtype=peso.dtype).requires_grad_(True)
    # De la clase: `torch.compile` reemplaza el de la instancia, que correría en bf16.
    grad_R = type(R).grad.__get__(R)
    generador = torch.Generator(device="cpu").manual_seed(semilla)
    v = torch.randn(x.shape, generator=generador, dtype=torch.float64)
    v = (v / v.norm()).to(device=x.device, dtype=x.dtype)

    lam, previo, rayleigh, hechas = math.nan, math.nan, math.nan, 0
    with (_sin_tf32(x.device.type == "cuda"), torch.enable_grad(),
          torch.autocast(x.device.type, enabled=False)):
        g = grad_R(x)
        for i in range(iters):
            (Hv,) = torch.autograd.grad(g, x, grad_outputs=v, retain_graph=i < iters - 1)
            hechas += 1
            # En float64: sumas de ~10^6 productos.
            rayleigh = float((v.double() * Hv.double()).sum())
            previo, lam = lam, float(Hv.double().norm())
            if not (math.isfinite(lam) and lam > 0):
                break
            v = Hv / lam
    T = modelo.T.item()
    cambio = abs(lam - previo) / lam if lam > 0 else math.nan
    return {"lambda_max": lam, "rayleigh": rayleigh, "paso": T / modelo.S * lam, "T": T,
            "S": modelo.S, "iteraciones": hechas, "cambio_relativo": cambio,
            "segundos": time.perf_counter() - t0}


# --- LÁMINAS ---------------------------------------------------------------------------------

def _gira(corte: np.ndarray, angulo: int) -> np.ndarray:
    """`rotation_by_permutarion` de `../tdv/ddr/utils.py:9`: -90 es `np.rot90`, 90 traspone."""
    if angulo == 0:
        return corte
    if angulo == 90:
        return corte.T
    if angulo == -90:
        return corte.T[::-1, :]
    # Su rama de 180 descarta una columna: no se copia.
    raise ValueError(f"ángulo {angulo}: sólo 0, 90 y -90")


def _a_uint8(im: np.ndarray, rango: tuple[float, float]) -> np.ndarray:
    """`im` a uint8, con `rango` en 0..255 y lo de afuera saturado."""
    lo, hi = rango
    return np.round(np.clip((im - lo) / (hi - lo), 0.0, 1.0) * 255).astype(np.uint8)


def _junta(piezas: list[np.ndarray], eje: int) -> np.ndarray:
    """Pega `piezas` a lo largo de `eje` con SEPARACION blanca; el otro eje se rellena en negro."""
    otro = 1 - eje
    largo = max(p.shape[otro] for p in piezas)
    salida = []
    for i, p in enumerate(piezas):
        relleno = [(0, 0), (0, 0)]
        relleno[otro] = (0, largo - p.shape[otro])
        salida.append(np.pad(p, relleno))
        if i < len(piezas) - 1:
            forma = [0, 0]
            forma[eje], forma[otro] = SEPARACION, largo
            salida.append(np.full(forma, 255, dtype=np.uint8))
    return np.concatenate(salida, axis=eje)


def _volumen(v: Any) -> np.ndarray:
    """Un tensor o un arreglo como volumen float32 `[D, H, W]`, sin los ejes de tamaño 1."""
    if isinstance(v, torch.Tensor):
        # `.float()`: numpy no tiene bf16.
        v = v.detach().float().cpu()
    a = np.asarray(v, dtype=np.float32).squeeze()
    if a.ndim != 3:
        raise ValueError(f"se esperaba un volumen [D, H, W], llegó {a.shape}")
    return a


def cortes_centrales(vol: Any, rango: tuple[float, float],
                     orientacion: tuple[int, int, int] = ORIENTACION_COSMOS) -> np.ndarray:
    """Los tres cortes centrales de `vol` lado a lado, en uint8, como `imshow_3d` de `../tdv`."""
    vol = _volumen(vol)
    D, H, W = vol.shape
    cortes = (vol[D // 2], vol[:, H // 2], vol[:, :, W // 2])
    return _junta([_a_uint8(_gira(c, a), rango) for c, a in zip(cortes, orientacion)], eje=1)


def lamina_qsm(chi: Any, gt: Any, mascara: Any, rango: tuple[float, float] = RANGO_QSM,
               orientacion: tuple[int, int, int] = ORIENTACION_COSMOS,
               chi0: Any = None) -> np.ndarray:
    """Filas GT | χ₀ (con `chi0`) | reconstrucción | error, en `mascara` y en el mismo `rango`."""
    chi, gt = _volumen(chi), _volumen(gt)
    m = _volumen(mascara) > 0
    previas = (gt * m,) if chi0 is None else (gt * m, _volumen(chi0) * m)
    filas = (*previas, chi * m, (chi - gt) * m)
    return _junta([cortes_centrales(f, rango, orientacion) for f in filas], eje=0)


def lamina_denoising(limpia: Any, ruidosa: Any, salida: Any,
                     rango: tuple[float, float] = RANGO_DENOISING,
                     ampliacion: float = AMPLIACION_ERROR,
                     orientacion: tuple[int, int, int] = ORIENTACION_T1) -> np.ndarray:
    """Filas limpia | ruidosa | salida | ampliacion·|salida − limpia|, todas en `rango`."""
    limpia, ruidosa, salida = _volumen(limpia), _volumen(ruidosa), _volumen(salida)
    error = rango[0] + ampliacion * np.abs(salida - limpia)
    return _junta([cortes_centrales(f, rango, orientacion)
                   for f in (limpia, ruidosa, salida, error)], eje=0)
