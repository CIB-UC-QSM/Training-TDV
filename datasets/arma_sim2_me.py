"""Sim2 del QSM Challenge 2.0 rehecho desde los ecos oficiales con el ajuste multi-eco complejo de
FANSI (`datasets/fit_multieco.py`), en el formato `sim2.npz` que lee `carga_sim2` (`ddr/qsm3d.py`),
con verificación contra el campo verdadero D∗χ_GT:

    CUDA_VISIBLE_DEVICES=1 taskset -c 16-31 .venv/bin/python \\
        datasets/arma_sim2_me.py Sim2Snr1 datasets/qsm_sim2_me
    CUDA_VISIBLE_DEVICES=1 taskset -c 16-31 .venv/bin/python \\
        datasets/arma_sim2_me.py Sim2Snr2 datasets/qsm_sim2_me_snr2

Lee `datasets/qsm_challenge2/datos/<snr>/` (`Phase`, `Magnitude`, `MaskBrainExtracted`; y
`Frequency`, `GT/Chi`, `GT/Segmentation` para verificar y guardar `chi`). Los pasos:

- **Campo:** `nlme_tik` con el arranque de FANSI (ecos 1 y 2 desenvueltos), peso = magnitud/max;
  después θ suavizado (dos medianas 3³, `script_DICOM_Philips.m:233-234`) y un segundo `nlme_tik`
  sobre φ − θ_s con θ residual clavado en 0 (λ = `LAMBDA_THETA_FIJO`), desde el b del primero.
  En ppm: b·1000/(2π)/(γ·B0), con γ y B0 de `script_recon_public_Step2.m:34-35`.
- **Sin campo de fondo:** el challenge especifica «no susceptibility outside the brain region»
  (`script_recon_public_Step2.m:16-21`); no se remueve nada.
- **W de `W2` (FANSI, la magnitud):** M0·máscara (`script_DICOM_Philips.m:319`, `ppdf.weight =
  outt2_tv.m0.*mask2`), con M0 de `Relaxometry/nlT2sTV.m` (`fit_multieco.nlT2sTV`), normalizada a
  media 1 en la máscara (`script_qsmchallenge.m:84-85`, `w_media1`) y a máximo 1 (:106-108,
  `w_max1`, lo que usa el término no lineal de `admm_wtdv`).
- **Ruido y W de MEDI (extra, `w_medi_media1`, `w_absoluta`):** σ̂ del residuo tangencial en la
  máscara corregido por la mediana de χ²₃/3; n_std = σ̂/√(Σ m_j²·TE_j²) en ppm y W = 1/n_std.
- **Máscara (`mascara` en el ADMM, `mascara_eval` oficial para métricas):** `mascara` sale de
  `script_DICOM_Philips.m:123-166` sobre M0 (umbral de Otsu, sin el corte R2* de 3 T ni borrar las
  5 rebanadas inferiores); `mascara_eval` es `MaskBrainExtracted` oficial (`EvaluationScript.m`),
  que es donde `carga_sim2` mide NRMSE, HFEN y XSIM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.fft as sf
import torch
from scipy import ndimage, stats

RAIZ = Path(os.path.abspath(__file__)).parent.parent
sys.path.insert(0, str(RAIZ))
from datasets.fit_multieco import (  # noqa: E402
    LAMBDA, MAX_ITER, MU, TOL_UPDATE, nlT2sTV, nlme_tik, sigma_residuo, var_b_unitaria)

DATOS = RAIZ / "datasets/qsm_challenge2/datos"
TE = (4.0, 12.0, 20.0, 28.0)   # ms, script_recon_public_Step2.m:28
B0 = 7.0                       # T, script_recon_public_Step2.m:34
GYRO = 42.7747892              # MHz/T, script_recon_public_Step2.m:35
EJE_B0 = 2                     # R_tot = eye(3) (:81): B0 en el tercer eje
LAMBDA_THETA_FIJO = 1e3        # A(4) = nE + λ/μ ≫ nE: θ residual ≈ 0 (θ_s es el offset)
MEDIANA = 3                    # medfilt3 de MATLAB, 3x3x3 por defecto
P_RECHAZO = 0.001              # el residuo rechaza una frecuencia por vóxel
# Los radios de la limpieza morfológica de script_DICOM_Philips.m:148-160 (strel 'sphere' 3, 10,
# 6 y 'disk' 2), en vóxeles.
ESFERA_CIERRE, ESFERA_APERTURA, ESFERA_CIERRE_2, DISCO_EROSION = 3, 10, 6, 2
ANILLO = 3                     # vóxeles (distancia de bloque) alrededor de la calcificación
CALCIFICACION = 16             # etiqueta de GT/Segmentation


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dipolo(forma, eje_b0: int, valor_en_cero: float = 0.0) -> np.ndarray:
    """Dipolo discreto 1/3 − k_b0²/|k|² centrado en el índice 0, con D(0) = `valor_en_cero`."""
    k = np.meshgrid(*(np.fft.fftfreq(n) for n in forma), indexing="ij")
    k2 = sum(ki ** 2 for ki in k)
    k2[0, 0, 0] = 1.0
    D = 1 / 3 - k[eje_b0] ** 2 / k2
    D[0, 0, 0] = valor_en_cero
    return D.astype(np.float32)


def campo_acolchado(chi: np.ndarray) -> np.ndarray:
    """D∗χ en un FOV del doble, como se simuló («the forward field was computed on a FOV twice the
    size», :18), recortado; D(0) = 0 como el kernel del ADMM."""
    N = chi.shape
    P = tuple(2 * n for n in N)
    k = np.meshgrid(*(np.fft.fftfreq(n) for n in P), indexing="ij", sparse=True)
    k2 = k[0] ** 2 + k[1] ** 2 + k[2] ** 2
    k2[0, 0, 0] = 1.0
    D = 1 / 3 - k[EJE_B0] ** 2 / k2
    D[0, 0, 0] = 0.0
    del k2
    cp = np.zeros(P)
    cp[:N[0], :N[1], :N[2]] = chi
    return np.real(sf.ifftn(D * sf.fftn(cp, workers=16), workers=16))[:N[0], :N[1], :N[2]]


def mayor_componente(r: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(r)
    return lab == 1 + int(np.argmax(ndimage.sum(r, lab, range(1, n + 1))))


def t2s(mag: np.ndarray, TE_s) -> tuple[np.ndarray, np.ndarray]:
    """`Relaxometry/t2s.m` con peso 1 (`script_DICOM_Philips.m:98`): log(m_j) = log M0 − R2*·TE_j
    por mínimos cuadrados. Devuelve (M0, R2* en 1/s)."""
    te = np.asarray(TE_s, dtype=np.float64)
    lm = np.log(mag + np.finfo(np.float64).eps)
    n, S1, S2 = len(te), te.sum(), (te * te).sum()
    f1, f2 = (lm * te).sum(-1), lm.sum(-1)
    det = n * S2 - S1 * S1
    return np.exp((S2 * f2 - S1 * f1) / det), -(n * f1 - S1 * f2) / det


def otsu(x: np.ndarray, bins: int = 1024) -> float:
    h, e = np.histogram(x, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = ((h * c).sum() - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def esfera(r: int) -> np.ndarray:
    x = np.arange(-r, r + 1)
    return (x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2) <= r * r


def disco(r: int) -> np.ndarray:
    """`strel('disk', r)` de MATLAB es plano: en las dos primeras dimensiones."""
    x = np.arange(-r, r + 1)
    return ((x[:, None] ** 2 + x[None, :] ** 2) <= r * r)[:, :, None]


def mascara_fansi(M0: np.ndarray, umbral: float) -> tuple[np.ndarray, np.ndarray]:
    """`script_DICOM_Philips.m:129-166` sin el R2* ni las 5 rebanadas (ver el docstring). Devuelve
    (la máscara entera, la misma sin la erosión cortical de :157-160)."""
    m = ndimage.binary_fill_holes(mayor_componente(M0 > umbral))          # :129, :135-140
    m = ndimage.binary_closing(m, esfera(ESFERA_CIERRE))                  # :148-150
    m = ndimage.binary_opening(m, esfera(ESFERA_APERTURA))                # :151-153
    m = ndimage.binary_closing(m, esfera(ESFERA_CIERRE_2))                # :154-156
    final = lambda x: ndimage.binary_fill_holes(mayor_componente(x))      # :161-166
    sin_erosion = final(m)
    d = disco(DISCO_EROSION)
    m = ndimage.binary_dilation(ndimage.binary_erosion(ndimage.binary_erosion(m, d), d), d)
    return final(m), sin_erosion


def errores(est: np.ndarray, ref: np.ndarray, zonas: dict) -> dict:
    out = {}
    for n, m in zonas.items():
        e = (est - ref)[m]
        out[n] = {"rms": float(np.sqrt(np.mean(e ** 2))), "media": float(e.mean()),
                  "max_abs": float(np.abs(e).max()), "mediana_abs": float(np.median(np.abs(e))),
                  "n_mas_0.05ppm": int((np.abs(e) > 0.05).sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("snr", help="subcarpeta de --origen (p. ej. Sim2Snr1 o Sim2Snr2)")
    ap.add_argument("destino", type=Path, help="carpeta de salida (escribe sim2.npz e informe.json)")
    ap.add_argument("--origen", type=Path, default=DATOS,
                    help="carpeta con <snr>/{Phase,Magnitude,...}.nii.gz")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="dispositivo para nlme_tik (cuda o cpu)")
    args = ap.parse_args()

    snr = args.snr
    destino = args.destino if args.destino.is_absolute() else (RAIZ / args.destino)
    d = args.origen / snr
    archivos = {n: d / f"{n}.nii.gz" for n in ("Phase", "Magnitude", "Frequency",
                                                  "MaskBrainExtracted", "GT/Chi",
                                                  "GT/Segmentation")}
    L = lambda n: np.asarray(nib.load(archivos[n]).dataobj)
    fase, mag = L("Phase").astype(np.float64), L("Magnitude").astype(np.float64)
    freq = L("Frequency").astype(np.float64)
    Mo = L("MaskBrainExtracted") > 0
    chi_gt, seg = L("GT/Chi").astype(np.float64), L("GT/Segmentation")
    calc = seg == CALCIFICACION
    voxel = tuple(float(v) for v in nib.load(archivos["Phase"]).header.get_zooms()[:3])
    a_ppm = 1000 / (2 * math.pi) / (GYRO * B0)       # rad/ms -> ppm

    # --- CAMPO -------------------------------------------------------------------------------
    peso = mag / mag.max()
    o1 = nlme_tik(fase, TE, peso, voxel=voxel, device=args.device)
    theta_s = ndimage.median_filter(ndimage.median_filter(o1["theta"], MEDIANA), MEDIANA)
    o2 = nlme_tik(fase - theta_s[..., None], TE, peso, lam=LAMBDA_THETA_FIJO, b0=o1["b"],
                  theta0=np.zeros_like(theta_s), device=args.device)
    campo = o2["b"] * a_ppm
    campo_tik = o1["b"] * a_ppm

    # --- MÁSCARA Y RUIDO ---------------------------------------------------------------------
    M0, R2s = t2s(mag, np.asarray(TE) * 1e-3)
    umbral_m0 = otsu(M0[M0 < np.percentile(M0, 99.9)])
    Me, Me_sin_erosion = mascara_fansi(M0, umbral_m0)
    s2 = sigma_residuo(mag, o2["residuo_fase"], parametros=1)
    dof = len(TE) - 1
    sigma = float(np.sqrt(np.median(s2[Me]) / (stats.chi2.median(dof) / dof)))
    esquina = mag[:10, :10, :10, :]
    sigma_fondo = float(np.sqrt(np.mean(esquina ** 2) / 2))   # Rayleigh, aire de una esquina
    vb = var_b_unitaria(mag, TE, theta_libre=False)
    n_std = sigma * np.sqrt(vb) * a_ppm
    umbral = stats.chi2.ppf(1 - P_RECHAZO, dof) / dof * sigma ** 2
    rechazo = s2 > umbral
    n_std_res = np.sqrt(np.where(rechazo, s2, sigma ** 2) * vb) * a_ppm
    W, W_res = 1 / n_std, 1 / n_std_res
    w_medi_media1 = W * Me / (W[Me].mean())
    o_tv = nlT2sTV(mag / mag.max(), TE)                                  # :104-108
    w_m0 = o_tv["m0"].astype(np.float64) * Me                            # :319
    w_media1 = w_m0 * Me.sum() / np.abs(w_m0).sum()                      # qsmchallenge :84-85
    w_max1 = w_m0 / np.abs(w_m0).max()                                   # qsmchallenge :106-108
    w_m0_sin_erosion = o_tv["m0"].astype(np.float64) * Me_sin_erosion
    with np.errstate(divide="ignore", invalid="ignore"):
        w_fansi = np.where(Me, M0 / o2["cnoise"], 0.0)                   # :371
    w_fansi = np.nan_to_num(w_fansi, posinf=0.0) / np.nanmax(w_fansi[np.isfinite(w_fansi)])  # :372

    # --- VERIFICACIÓN ------------------------------------------------------------------------
    D = dipolo(Mo.shape, EJE_B0)
    f_per = np.real(sf.ifftn(D * sf.fftn(chi_gt, workers=16), workers=16))
    f_pad = campo_acolchado(chi_gt)
    anillo = ndimage.binary_dilation(calc, iterations=ANILLO) & ~calc
    lejos = Mo & ~ndimage.binary_dilation(calc, iterations=8)
    zonas = {"mascara_oficial": Mo, "lejos_de_calc": lejos, "calcificacion": calc,
             "anillo_3": anillo}
    S = np.abs(chi_gt) > 1e-3
    medW = lambda w: float(np.median(w[Mo]))
    rel_raiz = lambda p: str(p.relative_to(RAIZ)) if p.is_relative_to(RAIZ) else str(p)
    informe = {
        "snr": snr, "entradas": {n: {"ruta": rel_raiz(p), "sha256": sha256(p)}
                                 for n, p in archivos.items()},
        "TE_ms": list(TE), "B0_T": B0, "gyro_MHz_T": GYRO, "voxel_mm": voxel,
        "eje_b0": EJE_B0, "kernel": "dipolo 1/3 - k_z^2/|k|^2 con D(0) = 0",
        "fase_por_ppm_ADMM_no_lineal": "FASE_POR_PPM_SIM2 de ddr/qsm3d.py (14.98, TE 8 ms)",
        "campo_de_fondo": "ninguno (script_recon_public_Step2.m:16-21)",
        "ajuste": {"metodo": "nlme_tik (FANSI) x2: theta libre, luego theta = medianas 3^3 del "
                             "primero y fijo", "peso": "magnitud/max", "lambda": LAMBDA,
                   "lambda_theta_fijo": LAMBDA_THETA_FIJO, "mu": MU, "max_iter": MAX_ITER,
                   "tol_update_pct": TOL_UPDATE, "iter": [o1["iter"], o2["iter"]],
                   "theta_s_en_mascara_oficial": {"media": float(theta_s[Mo].mean()),
                                                  "std": float(theta_s[Mo].std())}},
        "ruido": {"sigma_residuo": sigma, "sigma_fondo_rayleigh_esquina": sigma_fondo,
                  "n_std_mediana_ppm_oficial": float(np.median(n_std[Mo])),
                  "voxeles_rechazados_en_mascara": int((rechazo & Me).sum()),
                  "rechazados_en_calcificacion": int(rechazo[calc].sum()),
                  "p_rechazo": P_RECHAZO},
        "mascara": {"metodo": "script_DICOM_Philips.m:123-166 (FANSI) sobre M0 de t2s.m; umbral "
                              "de Otsu en vez de 700; sin R2* (:132, de 3 T) ni las 5 rebanadas",
                    "umbral_M0_otsu": umbral_m0, "esferas_cierre_apertura_cierre":
                    [ESFERA_CIERRE, ESFERA_APERTURA, ESFERA_CIERRE_2], "disco_erosion": DISCO_EROSION,
                    "R2s_mediana_por_etiqueta_1_11": {int(l): float(np.median(R2s[seg == l]))
                                                       for l in range(1, 12)}},
        "metodos": {
            "campo": "FANSI MultiechoFit/nlme_tik.m (arranque :85-116 con Unwrapping/unwrap.m); "
                     "theta suavizado y refit como script_DICOM_Philips.m:233-251",
            "W2 (lineal, media 1; el no lineal la pasa a max 1)": "M0*mascara: "
                     "script_DICOM_Philips.m:319 (M0 de nlT2sTV); normalizacion "
                     "script_qsmchallenge.m:84-85 (media 1) y :106-108 (max 1)",
            "w_medi_media1 / w_absoluta": "1/N_std del ajuste complejo (MEDI Fit_ppm_complex / "
                     "dataterm_mask; Liu et al. MRM 2013)",
            "w_fansi": "M0*mask/cnoise, /max: script_DICOM_Philips.m:371-372",
            "w_residuo_absoluta": "diagnostico propio (rechazo chi2 p<0.001), no de la literatura",
            "mascara": "script_DICOM_Philips.m:123-166",
            "mascara_eval": "MaskBrainExtracted oficial (EvaluationScript.m)"},
    }
    mascaras = {"fansi": Me, "fansi_sin_erosion": Me_sin_erosion, "oficial": Mo}
    informe["mascaras"] = {
        n: {"voxeles": int(m.sum()), "soporte_chi_cubierto": float((S & m).sum() / S.sum()),
            "soporte_chi_fuera": int((S & ~m).sum()), "de_mas_fuera_del_soporte": int((m & ~S).sum()),
            "oficial_dentro": float((Mo & m).sum() / Mo.sum()), "calcificacion_dentro": int(m[calc].sum()),
            "etiquetas_13_14_15": [int((m & (seg == l)).sum()) for l in (13, 14, 15)]}
        for n, m in mascaras.items()}
    informe["soporte_chi_voxeles"] = int(S.sum())
    informe["campo_verdadero"] = {"acolchado_vs_periodico": errores(f_per, f_pad, zonas),
                                  "en_calcificacion_ppm": f_pad[calc].round(4).tolist()}
    estimaciones = {"frequency_challenge": freq / (GYRO * B0),
                    "nlme_tik_theta_libre": campo_tik, "multieco_theta_fijo": campo}
    informe["error_campo_vs_acolchado"] = {n: errores(e, f_pad, zonas) for n, e in estimaciones.items()}
    informe["error_campo_vs_periodico"] = {n: errores(e, f_per, zonas)
                                           for n, e in estimaciones.items()}
    informe["pendiente_vs_acolchado_lejos"] = {
        n: float(np.polyfit(f_pad[lejos], e[lejos], 1)[0]) for n, e in estimaciones.items()}
    informe["campo_en_calcificacion_ppm"] = {n: e[calc].round(4).tolist()
                                             for n, e in estimaciones.items()}
    informe["W_en_calcificacion_sobre_mediana_oficial"] = {
        "W_M0_por_defecto": (w_m0[calc] / medW(w_m0)).round(4).tolist(),
        "W_medi": (W[calc] / medW(W)).round(4).tolist(),
        "W_residuo": (W_res[calc] / medW(W_res)).round(4).tolist(),
        "W_fansi": (w_fansi[calc] / medW(w_fansi)).round(4).tolist()}
    informe["W_en_anillo_sobre_mediana_oficial"] = {
        n: {"media": float((w[anillo] / medW(w)).mean()), "min": float((w[anillo] / medW(w)).min())}
        for n, w in (("W_M0_por_defecto", w_m0), ("W_medi", W), ("W_residuo", W_res),
                     ("W_fansi", w_fansi))}
    informe["W_M0_en_mascara"] = {"max_sobre_mediana": float(w_m0[Me].max() / np.median(w_m0[Me])),
                                  "p99_9_sobre_mediana": float(np.percentile(w_m0[Me], 99.9)
                                                               / np.median(w_m0[Me]))}
    informe["W_fansi_en_mascara"] = {"mediana": float(np.median(w_fansi[Me])),
                                     "p99": float(np.percentile(w_fansi[Me], 99))}
    informe["residuo_fase_rms_rad"] = {"mediana_oficial": float(np.median(o2["lnoise"][Mo])),
                                       "calcificacion": o2["lnoise"][calc].round(3).tolist()}

    # --- GUARDADO ----------------------------------------------------------------------------
    if not Me[calc].all():
        raise SystemExit("la máscara deja fuera la calcificación")
    destino.mkdir(parents=True, exist_ok=True)
    f32 = lambda x: np.asarray(x, dtype=np.float32)
    np.savez_compressed(
        destino / "sim2.npz", phase=f32(campo), kernel=D, W2=f32(w_media1 ** 2), mascara=Me,
        chi=f32(chi_gt * (Me | Mo)), mascara_eval=Mo, n_std=f32(n_std), w_absoluta=f32(W),
        n_std_residuo=f32(n_std_res), w_residuo_absoluta=f32(W_res), w_media1=f32(w_media1),
        w_medi_media1=f32(w_medi_media1), w_m0_sin_erosion=f32(w_m0_sin_erosion),
        m0_tv=f32(o_tv["m0"]), r2_tv=f32(o_tv["r2"]), w_m0_loglineal=f32(M0 * Me),
        w_max1=f32(w_max1), residuo=f32(o2["lnoise"]), cnoise=f32(o2["cnoise"]),
        theta=f32(theta_s), w_fansi=f32(w_fansi), mascara_sin_erosion=Me_sin_erosion,
        M0=f32(M0), R2s=f32(R2s), phase_challenge=f32(freq / (GYRO * B0)))
    informe["salida"] = {"archivo": rel_raiz(destino / "sim2.npz"),
                         "claves_carga_sim2": ["phase (ppm)", "kernel", "W2 = (M0·M/media)² (FANSI)",
                                               "mascara (FANSI, ADMM)", "mascara_eval (oficial)",
                                               "chi (GT en mascara|oficial)"],
                         "nota": "carga_sim2 usa mascara en el ADMM y mascara_eval en las metricas"}
    (destino / "informe.json").write_text(json.dumps(informe, indent=1, ensure_ascii=False))
    print(json.dumps({k: informe[k] for k in ("ruido", "mascaras", "error_campo_vs_acolchado",
                                               "W_en_calcificacion_sobre_mediana_oficial",
                                               "W_en_anillo_sobre_mediana_oficial",
                                               "W_fansi_en_mascara", "W_M0_en_mascara", "mascara",
                                               "pendiente_vs_acolchado_lejos")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
