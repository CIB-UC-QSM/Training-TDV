"""Reconstrucción y búsqueda de hiperparámetros QSM (ADMM plug-and-play de `ddr/qsm3d.py` y TV de
FANSI) sobre sujetos simulados (`cosmos`, `sim2`, `sim2_snr2`) o in vivo (`challenge2016`,
`shi:1`…`shi:8`), para checkpoints 3D (`VNet3D`), 2D (`VNet2D` en tríos axiales) o `tv`.

    CUDA_VISIBLE_DEVICES=1 taskset -c 16-31 .venv/bin/python scripts/evalua_qsm.py \\
        reconstruye runs/mi-corrida/best_qsm.pth --sujeto cosmos --salida runs/eval-cosmos
    CUDA_VISIBLE_DEVICES=1 taskset -c 16-31 .venv/bin/python scripts/evalua_qsm.py \\
        busca runs/mi-corrida/best_qsm.pth --sujeto sim2 --datos-modelo nolineal \\
        --target 0.058 --mu 0.001309 --salida runs/grid/mi-sim2.json
    CUDA_VISIBLE_DEVICES=1 taskset -c 16-31 .venv/bin/python scripts/evalua_qsm.py \\
        rejilla checkpoints/Oficiales/tdv3-3-25-f32-color.pth --sujeto cosmos \\
        --target 0.0426 --mu 0.008 --salida runs/grid/rejilla-2d-cosmos.json

`reconstruye` evalúa uno o varios priors (y opcionalmente guarda JSON, láminas PNG, figura de
trayectoria, comparación lado a lado y volúmenes NIfTI). `busca` optimiza (α, μ) por búsqueda en
patrón (paso grueso 1.6×/2× y medio paso √1.6×/√2×) y `rejilla` mide la grilla fija 4×3 alrededor
de un centro; ambas retoman desde el JSON de `--salida` si ya existe.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from ddr import qsm3d  # noqa: E402
from evaluate import load_vnet  # noqa: E402
from train import MODES  # noqa: E402
from train3d import (  # noqa: E402
    QSM_MASCARA_COSMOS, QSM_MAX_ITER, QSM_MU_COSMOS, QSM_MU_NOLINEAL_COSMOS, QSM_MU_NOLINEAL_SIM2,
    QSM_MU_SIM2, QSM_TARGETS_COSMOS, QSM_TARGETS_SIM2)

FILAS_LAMINA = ("GT", "reconstrucción", "error")
LOTE_2D = 128
REJILLA_ALFA = (0.5, 1.0, 2.0, 4.0)
REJILLA_MU = (1 / 3, 1.0, 3.0)
PASOS_PATRON = ((1.6, 2.0), (1.6 ** 0.5, 2.0 ** 0.5))
MEJORA_MIN_PP = 0.05


# --- SUJETOS ---------------------------------------------------------------------------------

def carga_sujeto(nombre: str, datos_dir: Path | None = None,
                 mascara_cosmos: str = QSM_MASCARA_COSMOS, margen_shi: int = 16) -> dict:
    """Carga un sujeto con las claves de `qsm3d.carga_cosmos` más `fase_por_ppm` y `nombre`."""
    clave = nombre.lower()
    if clave == "cosmos":
        d = qsm3d.carga_cosmos(datos_dir or (RAIZ / "datasets/qsm_cosmos"), mascara=mascara_cosmos)
        d["fase_por_ppm"] = qsm3d.FASE_POR_PPM_COSMOS
    elif clave in ("sim2", "sim2_snr2"):
        defecto = "datasets/qsm_sim2_me" if clave == "sim2" else "datasets/qsm_sim2_me_snr2"
        d = qsm3d.carga_sim2(datos_dir or (RAIZ / defecto))
        d["fase_por_ppm"] = qsm3d.FASE_POR_PPM_SIM2
    elif clave == "challenge2016":
        from datasets.challenge2016 import DIRECTORIO, carga_challenge2016
        d = carga_challenge2016(datos_dir or DIRECTORIO)
    elif clave.startswith("shi:"):
        from datasets.shi2022 import DIRECTORIO, carga_shi2022
        suj = int(clave.split(":", 1)[1])
        d = carga_shi2022(datos_dir or DIRECTORIO, sujeto=suj,
                          margen=margen_shi if margen_shi > 0 else None)
        d["fase_por_ppm"] = float(d["fase_por_ppm_eco"][1] - d["fase_por_ppm_eco"][0])
    else:
        sys.exit(f"sujeto desconocido {nombre!r}: usar cosmos, sim2, sim2_snr2, challenge2016 o shi:1..8")
    d["nombre"] = nombre
    return d


def mu_por_defecto(sujeto: str, datos_modelo: str) -> float:
    es_sim2 = sujeto.lower().startswith("sim2")
    if datos_modelo == "nolineal":
        return QSM_MU_NOLINEAL_SIM2 if es_sim2 else QSM_MU_NOLINEAL_COSMOS
    return QSM_MU_SIM2 if es_sim2 else QSM_MU_COSMOS


def targets_por_defecto(sujeto: str) -> list[float]:
    return list(QSM_TARGETS_SIM2 if sujeto.lower().startswith("sim2") else QSM_TARGETS_COSMOS)


# --- PRIORS (3D, 2D Y TV) --------------------------------------------------------------------

def arma_denoiser(prior: str, device: torch.device, precision: str = "auto",
                  compilar: bool = True):
    """Devuelve `(etiqueta, tipo, callable_o_none)`. Para `tv` / `tv-aniso`, el callable es None."""
    if prior in ("tv", "tv-aniso"):
        return prior, prior, None
    ruta = Path(prior)
    run = ruta.resolve().parent
    modo_nombre = "rapido"
    if (run / "config.json").is_file():
        modo_nombre = json.loads((run / "config.json").read_text()).get("mode", "rapido")
    modo = MODES[modo_nombre]
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = modo["benchmark"]
        prec = "ieee" if precision == "fp32" else ("tf32" if modo["tf32"] else "ieee")
        torch.backends.cudnn.conv.fp32_precision = prec
        torch.backends.cuda.matmul.fp32_precision = prec
    amp_dtype = (None if precision == "fp32" or device.type != "cuda"
                 else (torch.bfloat16 if precision == "bf16" else modo["amp"]))

    model, cfg = load_vnet(ruta, device=device)
    es_3d = cfg["R"].get("type") == "tdv3d"
    ck = torch.load(ruta, map_location="cpu", weights_only=False)
    it = ck.get("iteration")
    etiqueta = f"{run.name}/{ruta.stem}" + (f"-it{it}" if it is not None else "")
    if es_3d:
        if compilar and device.type == "cuda":
            model.R.grad = torch.compile(model.R.grad, dynamic=False)
        return etiqueta, "3d", qsm3d.denoiser_3d(model, autocast_dtype=amp_dtype)

    # Red 2D: tríos de cortes axiales consecutivos como RGB, promediando cada corte sobre sus tríos.
    model = model.to(memory_format=torch.channels_last)
    usa_amp = amp_dtype is not None

    def den_2d(v: torch.Tensor) -> torch.Tensor:
        vp = v.permute(2, 0, 1).contiguous()
        D = vp.shape[0]
        acum = torch.zeros_like(vp)
        cuenta = torch.zeros((D, 1, 1), device=v.device)
        for k in (0, 1, 2):
            cuenta[k:D - 2 + k] += 1
        trios = vp.unfold(0, 3, 1).permute(0, 3, 1, 2)
        for b0 in range(0, D - 2, LOTE_2D):
            b1 = min(b0 + LOTE_2D, D - 2)
            lote = trios[b0:b1].contiguous().to(memory_format=torch.channels_last)
            with torch.no_grad(), torch.autocast(device.type, dtype=amp_dtype or torch.float32,
                                                 enabled=usa_amp):
                out = model(lote, lote)[-1].float()
            for k in (0, 1, 2):
                acum[b0 + k:b1 + k] += out[:, k]
        return (acum / cuenta).permute(1, 2, 0).contiguous()

    return etiqueta, "2d", den_2d


def admm_tv(datos: dict, alfa_tv: float, mu1: float, *, max_iter: int = 100,
            datos_modelo: str = "lineal", isotropo: bool = True,
            device: torch.device = torch.device("cpu")) -> dict:
    """wTV / nlTV de FANSI: min ½‖W(D∗χ − φ)‖² (o no lineal) + α_TV‖∇χ‖₁ por ADMM (μ₂ = 1)."""
    if datos_modelo not in ("lineal", "nolineal"):
        raise ValueError(f"admm_tv soporta lineal o nolineal, no {datos_modelo!r}")
    t0 = time.perf_counter()
    kernel = torch.from_numpy(np.ascontiguousarray(datos["kernel"])).to(device)
    W2 = torch.from_numpy(np.ascontiguousarray(datos["W2"])).to(device)
    Wy = torch.from_numpy(np.ascontiguousarray(datos["Wy"])).to(device)
    escala = 1.0
    nolineal = datos_modelo == "nolineal"
    if nolineal:
        escala = float(datos["fase_por_ppm"])
        fase = torch.from_numpy(np.ascontiguousarray(datos["phase"])).to(device) * escala
        W2 = W2 / W2.max()
        Wy = W2 * fase
    Mf = torch.from_numpy(datos["mascara"]).to(device).float()
    gt, Me = datos["chi"], datos["mascara_eval"]
    N = kernel.shape
    EtE = torch.zeros(N, device=device)
    for eje, n in enumerate(N):
        forma = [1, 1, 1]
        forma[eje] = n
        EtE = EtE + (2 - 2 * torch.cos(2 * math.pi * torch.arange(n, device=device) / n)).reshape(forma)
    mu2 = 1.0
    denominador = mu1 * EtE + mu2 * kernel * kernel
    denominador.view(-1)[0] = 1.0
    x = torch.zeros(N, device=device)
    z = [torch.zeros(N, device=device) for _ in range(3)]
    s = [torch.zeros(N, device=device) for _ in range(3)]
    z2 = Wy / (W2 + mu2)
    s2 = torch.zeros(N, device=device)
    umbral = alfa_tv / mu1
    nrmse, update = [], []
    chi_min, best_val, it_min = None, math.inf, 0
    chi = np.zeros(N, dtype=np.float32)
    for t in range(1, max_iter + 1):
        x_prev = x
        grad_t = sum(torch.roll(zi - si, 1, eje) - (zi - si)
                     for eje, (zi, si) in enumerate(zip(z, s)))
        num = mu1 * torch.fft.fftn(grad_t) + mu2 * kernel * torch.fft.fftn(z2 - s2)
        x = torch.real(torch.fft.ifftn(num / denominador)).float()
        update.append(float(100 * torch.sqrt(torch.mean((x - x_prev) ** 2))
                            / torch.sqrt(torch.mean(x ** 2)).clamp_min(1e-12)))
        chi = (x * Mf).cpu().numpy() / escala
        val = qsm3d.nrmse_pct(chi, gt, Me)
        nrmse.append(val)
        if val < best_val:
            best_val, it_min, chi_min = val, t - 1, chi.copy()
        if not math.isfinite(val):
            break
        gx = [torch.roll(x, -1, eje) - x for eje in range(3)]
        g = [gi + si for gi, si in zip(gx, s)]
        if isotropo:
            fac = torch.clamp(1 - umbral / torch.sqrt(sum(gi * gi for gi in g)).clamp_min(1e-12),
                              min=0)
            z = [gi * fac for gi in g]
        else:
            z = [torch.sign(gi) * torch.clamp(gi.abs() - umbral, min=0) for gi in g]
        Dx = torch.real(torch.fft.ifftn(kernel * torch.fft.fftn(x))).float()
        z2 = (qsm3d._z2_nolineal(mu2 * (Dx + s2), fase, W2, mu2) if nolineal
              else (Wy + mu2 * (Dx + s2)) / (W2 + mu2))
        s = [si + gi - zi for si, gi, zi in zip(s, gx, z)]
        s2 = s2 + Dx - z2
    return {"chi": chi, "chi_min": chi_min if chi_min is not None else chi,
            "nrmse": nrmse, "x_update": update, "alpha": alfa_tv, "mu": mu1,
            "iteraciones": len(nrmse), "motivo": "max_iter", "nrmse_final": nrmse[-1],
            "nrmse_min": best_val, "it_min": it_min, "segundos": time.perf_counter() - t0}


# --- EJECUCIÓN DE UN PUNTO -------------------------------------------------------------------

def evalua_punto(tipo: str, den, datos: dict, *, datos_modelo: str, target: float | None,
                 alpha: float | None, mu: float, max_iter: int, subidas: int,
                 device: torch.device, guarda_chi_min: bool = False) -> dict:
    """Corre un ADMM (red o TV) y devuelve métricas escalares, trayectorias y volúmenes χ."""
    if tipo in ("tv", "tv-aniso"):
        a_tv = alpha if alpha is not None else (target if target is not None else 2e-4)
        r = admm_tv(datos, a_tv, mu, max_iter=max_iter, datos_modelo=datos_modelo,
                    isotropo=(tipo == "tv"), device=device)
        chi_fin, chi_min = r["chi"], r["chi_min"]
    else:
        t_usado = target
        if t_usado is None:
            if alpha is None:
                t_usado = qsm3d.TARGET_STD
            else:
                with torch.no_grad():
                    r1 = qsm3d.admm_wtdv([den], datos, device=device, target_std=0.01, mu=mu,
                                         max_iter=1, tol=-math.inf, datos_modelo=datos_modelo,
                                         fase_por_ppm=datos["fase_por_ppm"])
                t_usado = alpha / (r1["alpha"] / 0.01)
        chi_min_box: list[np.ndarray | None] = [None]
        mejor = [math.inf]

        def captura_min(t: int, chi_t: np.ndarray) -> None:
            if guarda_chi_min:
                val = qsm3d.nrmse_pct(chi_t, datos["chi"], datos["mascara_eval"])
                if val < mejor[0]:
                    mejor[0] = val
                    chi_min_box[0] = chi_t.copy()

        t0 = time.perf_counter()
        with torch.no_grad():
            r = qsm3d.admm_wtdv([den], datos, device=device, target_std=t_usado, mu=mu,
                                max_iter=max_iter, tol=-math.inf,
                                subidas_para_cortar=subidas if subidas > 0 else None,
                                datos_modelo=datos_modelo, fase_por_ppm=datos["fase_por_ppm"],
                                con_chi=captura_min if guarda_chi_min else None)
        r["segundos"] = time.perf_counter() - t0
        chi_fin = r["chi"]
        chi_min = chi_min_box[0] if chi_min_box[0] is not None else chi_fin
        target = t_usado

    Me = datos["mascara_eval"]
    m_fin = qsm3d.metricas_chi(chi_fin, datos)
    m_min = qsm3d.metricas_chi(chi_min, datos) if guarda_chi_min else {}
    return {
        "sujeto": datos["nombre"], "datos_modelo": datos_modelo, "target": target,
        "alpha": float(r["alpha"]), "mu": float(mu), "iteraciones": int(r["iteraciones"]),
        "motivo": r["motivo"], "nrmse_final_pct": float(r["nrmse_final"]),
        "nrmse_min_pct": float(r["nrmse_min"]), "iter_min": int(r["it_min"]),
        "xsim_final": float(m_fin["xsim"]), "hfen_final_pct": float(m_fin["hfen_pct"]),
        "xsim_min": float(m_min["xsim"]) if m_min else None,
        "update_final_pct": float(r["x_update"][-1]), "segundos": float(r["segundos"]),
        "nrmse_trayectoria_pct": [float(x) for x in r["nrmse"]],
        "update_trayectoria_pct": [float(x) for x in r["x_update"]],
        "_chi_fin": chi_fin, "_chi_min": chi_min,
        "_Me": Me,
    }


# --- FIGURAS Y SALIDAS -----------------------------------------------------------------------

def guarda_artefactos(res: dict, datos: dict, titulo: str, carpeta: Path,
                      guardar_nifti: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    carpeta.mkdir(parents=True, exist_ok=True)
    chi_fin, chi_min = res["_chi_fin"], res["_chi_min"]
    Me = datos["mascara_eval"]
    for nombre, chi in (("final", chi_fin), ("minimo", chi_min)):
        Image.fromarray(qsm3d.lamina_qsm(chi, datos["chi"], Me)).save(
            carpeta / f"lamina-{nombre}.png")
        if guardar_nifti:
            import nibabel as nib
            nib.save(nib.Nifti1Image(chi.astype(np.float32), np.eye(4)),
                     str(carpeta / f"chi-{nombre}.nii.gz"))

    fig = plt.figure(figsize=(13, 10.5), constrained_layout=True)
    rej = fig.add_gridspec(2, 2, height_ratios=[3, 1.3])
    pares = ((chi_min, f"t={res['iter_min']} (NRMSE mín.): {res['nrmse_min_pct']:.2f} %"),
             (chi_fin, f"t={res['iteraciones'] - 1} (final, {res['motivo']}): "
                       f"{res['nrmse_final_pct']:.2f} %"))
    for col, (chi, sub) in enumerate(pares):
        ax = fig.add_subplot(rej[0, col])
        im = qsm3d.lamina_qsm(chi, datos["chi"], Me)
        ax.imshow(im, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(sub, fontsize=10)
        ax.set_xticks([])
        alto = im.shape[0] / 3
        ax.set_yticks([alto * (i + 0.5) for i in range(3)], FILAS_LAMINA)
    ax = fig.add_subplot(rej[1, :])
    ax.plot(range(len(res["nrmse_trayectoria_pct"])), res["nrmse_trayectoria_pct"], "o-", ms=3)
    ax.axvline(res["iter_min"], color="gray", ls=":")
    ax.set_xlabel("iteración del ADMM (t)")
    ax.set_ylabel("NRMSE en la máscara (%)")
    ax.grid(alpha=0.3)
    fig.suptitle(f"{titulo}\n{datos['nombre']}, gris en ±{qsm3d.RANGO_QSM[1]} ppm", fontsize=11)
    fig.savefig(carpeta / "figura.png", dpi=110)
    plt.close(fig)


def guarda_comparacion(filas: list[tuple[str, dict]], datos: dict, ruta: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ruta.parent.mkdir(parents=True, exist_ok=True)
    m = datos["mascara_eval"]
    n = len(filas) + 1
    fig, ejes = plt.subplots(n, 2, figsize=(13, 2.6 * n), constrained_layout=True)
    gt = qsm3d.cortes_centrales(datos["chi"] * m, qsm3d.RANGO_QSM)
    for col in range(2):
        ejes[0, col].imshow(gt, cmap="gray", vmin=0, vmax=255)
        ejes[0, col].set_title(f"GT ({datos['nombre']})", fontsize=10)
    for i, (etiqueta, r) in enumerate(filas, start=1):
        pares = ((r["_chi_min"], f"mínimo t={r['iter_min']}: {r['nrmse_min_pct']:.2f} %"),
                 (r["_chi_fin"], f"final t={r['iteraciones'] - 1}: {r['nrmse_final_pct']:.2f} %"))
        for col, (chi, sub) in enumerate(pares):
            ejes[i, col].imshow(qsm3d.cortes_centrales(chi * m, qsm3d.RANGO_QSM), cmap="gray",
                                vmin=0, vmax=255)
            ejes[i, col].set_title(f"{etiqueta} — {sub}", fontsize=10)
    for ax in ejes.flat:
        ax.set_axis_off()
    fig.savefig(ruta, dpi=100)
    plt.close(fig)


# --- SUBCOMANDOS -----------------------------------------------------------------------------

def cmd_reconstruye(args) -> None:
    device = torch.device(args.device)
    datos = carga_sujeto(args.sujeto, args.datos_dir, args.mascara_cosmos, args.margen_shi)
    mu = args.mu if args.mu is not None else mu_por_defecto(args.sujeto, args.datos_modelo)
    guarda_imgs = args.salida is not None or args.comparacion is not None
    filas_comp = []

    for prior in args.priors:
        etiqueta, tipo, den = arma_denoiser(prior, device, args.precision, not args.sin_compilar)
        if args.alpha is not None:
            puntos = [(None, args.alpha)]
        elif args.targets:
            puntos = [(t, None) for t in args.targets]
        elif tipo in ("tv", "tv-aniso"):
            puntos = [(None, 2e-4)]
        else:
            puntos = [(t, None) for t in targets_por_defecto(args.sujeto)]

        corridas = []
        for t_val, a_val in puntos:
            r = evalua_punto(tipo, den, datos, datos_modelo=args.datos_modelo, target=t_val,
                             alpha=a_val, mu=mu, max_iter=args.max_iter, subidas=args.subidas,
                             device=device, guarda_chi_min=guarda_imgs)
            corridas.append(r)
            id_escala = f"target={r['target']:.4g}" if r["target"] is not None else f"α={r['alpha']:.4g}"
            print(f"{etiqueta} | {datos['nombre']} ({args.datos_modelo}) {id_escala} μ={mu:.4g} | "
                  f"mín {r['nrmse_min_pct']:.2f} % (t={r['iter_min']}) | final "
                  f"{r['nrmse_final_pct']:.2f} % XSIM {r['xsim_final']:.4f} HFEN "
                  f"{r['hfen_final_pct']:.2f} % | {r['segundos']:.1f} s", flush=True)

        mejor = min(corridas, key=lambda x: x["nrmse_min_pct"])
        filas_comp.append((etiqueta, mejor))
        if args.salida is not None:
            sub = (args.salida if len(args.priors) == 1
                   else args.salida / etiqueta.replace("/", "_"))
            guarda_artefactos(mejor, datos, etiqueta, sub, args.guardar_nifti)
            limpio = [{k: v for k, v in c.items() if not k.startswith("_")} for c in corridas]
            (sub / "resumen.json").write_text(json.dumps(
                {"prior": prior, "etiqueta": etiqueta, "mejor_nrmse_min_pct": mejor["nrmse_min_pct"],
                 "mejor_target": mejor["target"], "corridas": limpio}, indent=2, ensure_ascii=False))
        del den
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.comparacion is not None:
        guarda_comparacion(filas_comp, datos, args.comparacion)
        print(f"comparación -> {args.comparacion}", flush=True)


def _buscador_puntos(args):
    device = torch.device(args.device)
    datos = carga_sujeto(args.sujeto, args.datos_dir, args.mascara_cosmos, args.margen_shi)
    etiqueta, tipo, den = arma_denoiser(args.prior, device, args.precision, not args.sin_compilar)
    mu0 = args.mu if args.mu is not None else mu_por_defecto(args.sujeto, args.datos_modelo)
    res = json.loads(args.salida.read_text()) if args.salida.is_file() else {}
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    razon_alfa: dict[float, float] = {}

    def alfa_por_target(m: float) -> float:
        if tipo in ("tv", "tv-aniso"):
            return 1.0
        if m not in razon_alfa:
            r1 = evalua_punto(tipo, den, datos, datos_modelo=args.datos_modelo, target=0.01,
                              alpha=None, mu=m, max_iter=1, subidas=0, device=device)
            razon_alfa[m] = r1["alpha"] / 0.01
        return razon_alfa[m]

    if args.alpha is not None:
        alfa0 = args.alpha
    elif args.target is not None:
        alfa0 = args.target * alfa_por_target(mu0)
    else:
        t_def = 2e-4 if tipo in ("tv", "tv-aniso") else targets_por_defecto(args.sujeto)[0]
        alfa0 = t_def * alfa_por_target(mu0)

    def punto(alfa: float, m: float, iters: int, etapa: str) -> float:
        cl = f"{alfa:.4g}/{m:.4g}/{iters}"
        if cl not in res:
            t_in = None if tipo in ("tv", "tv-aniso") else alfa / alfa_por_target(m)
            a_in = alfa if tipo in ("tv", "tv-aniso") else None
            r = evalua_punto(tipo, den, datos, datos_modelo=args.datos_modelo, target=t_in,
                             alpha=a_in, mu=m, max_iter=iters, subidas=0, device=device)
            fila = {k: v for k, v in r.items() if not k.startswith("_")}
            fila.update(etiqueta=etiqueta, etapa=etapa)
            res[cl] = fila
            args.salida.write_text(json.dumps(res, indent=1, ensure_ascii=False))
            print(f"{etiqueta} {args.datos_modelo} {datos['nombre']} {etapa:7s} "
                  f"α={fila['alpha']:.4g} μ={m:.4g} | t={iters}: NRMSE {fila['nrmse_final_pct']:.2f} % "
                  f"XSIM {fila['xsim_final']:.4f} | mín {fila['nrmse_min_pct']:.2f} % "
                  f"(t={fila['iter_min']}) | {fila['segundos']:.1f} s", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return float(res[cl]["nrmse_final_pct"])

    return etiqueta, alfa0, mu0, res, punto


def cmd_busca(args) -> None:
    etiqueta, alfa, mu, res, punto = _buscador_puntos(args)
    n0 = punto(alfa, mu, args.iters, "centro")
    for pa, pm in PASOS_PATRON:
        while sum(1 for v in res.values() if v["iteraciones"] == args.iters) < args.tope_puntos:
            vecinos = [(alfa * pa, mu), (alfa / pa, mu), (alfa, mu * pm), (alfa, mu / pm)]
            notas = {v: punto(*v, args.iters, "patron") for v in vecinos}
            mejor = min(notas, key=notas.get)
            if notas[mejor] > n0 - MEJORA_MIN_PP:
                break
            (alfa, mu), n0 = mejor, notas[mejor]
    print(f"{etiqueta}: mejor en t={args.iters} -> α={alfa:.4g}, μ={mu:.4g}, NRMSE={n0:.2f} %",
          flush=True)
    if args.iters_final > args.iters:
        punto(alfa, mu, args.iters_final, "final")


def cmd_rejilla(args) -> None:
    _, alfa_c, mu_c, _, punto = _buscador_puntos(args)
    for fm in REJILLA_MU:
        for fa in REJILLA_ALFA:
            punto(alfa_c * fa, mu_c * fm, args.iters, "rejilla")


def opciones() -> argparse.ArgumentParser:
    comun = argparse.ArgumentParser(add_help=False)
    comun.add_argument("--sujeto", default="cosmos",
                       help="cosmos, sim2, sim2_snr2, challenge2016 o shi:1..8 (default: cosmos)")
    comun.add_argument("--datos-dir", type=Path, default=None,
                       help="carpeta del dataset (si no es la estándar de datasets/)")
    comun.add_argument("--datos-modelo", choices=("lineal", "nolineal", "l1"), default="lineal")
    comun.add_argument("--mascara-cosmos", choices=qsm3d.MASCARAS_COSMOS,
                       default=QSM_MASCARA_COSMOS)
    comun.add_argument("--margen-shi", type=int, default=16,
                       help="margen en vóxeles alrededor de mask1 para shi:N (0 = volumen entero)")
    comun.add_argument("--mu", type=float, default=None,
                       help="peso ADMM μ (por defecto, el calibrado para el sujeto y término)")
    comun.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    comun.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    comun.add_argument("--sin-compilar", action="store_true")

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="comando", required=True)

    p_rec = sub.add_parser("reconstruye", parents=[comun],
                           help="reconstruye uno o varios priors y guarda métricas/láminas")
    p_rec.add_argument("priors", nargs="+",
                       help="rutas a checkpoints (.pth 3D o 2D) o `tv` / `tv-aniso`")
    p_rec.add_argument("--targets", type=float, nargs="+", default=None,
                       help="lista de target_std a evaluar (por defecto, los del sujeto)")
    p_rec.add_argument("--alpha", type=float, default=None,
                       help="fija α directamente en lugar de --targets (en tv es λ_TV)")
    p_rec.add_argument("--max-iter", type=int, default=QSM_MAX_ITER)
    p_rec.add_argument("--subidas", type=int, default=0,
                       help="corta si el NRMSE sube N veces seguidas (0 = sin corte; 2 = train3d)")
    p_rec.add_argument("--salida", type=Path, default=None,
                       help="carpeta donde guardar resumen.json, láminas PNG y figura.png")
    p_rec.add_argument("--guardar-nifti", action="store_true",
                       help="con --salida, guarda además chi-final.nii.gz y chi-minimo.nii.gz")
    p_rec.add_argument("--comparacion", type=Path, default=None,
                       help="ruta PNG con todos los priors lado a lado")

    for nombre, ayuda, it_def in (("busca", "búsqueda en patrón de (α, μ)", 150),
                                  ("rejilla", "grilla gruesa 4×3 alrededor de (α, μ)", 100)):
        p_g = sub.add_parser(nombre, parents=[comun], help=ayuda)
        p_g.add_argument("prior", help="ruta a checkpoint (.pth 3D o 2D) o `tv` / `tv-aniso`")
        p_g.add_argument("--target", type=float, default=None, help="target_std inicial/central")
        p_g.add_argument("--alpha", type=float, default=None, help="α inicial/central (alternativo)")
        p_g.add_argument("--iters", type=int, default=it_def)
        p_g.add_argument("--salida", type=Path, required=True, help="JSON de salida (reanudable)")
        if nombre == "busca":
            p_g.add_argument("--tope-puntos", type=int, default=30)
            p_g.add_argument("--iters-final", type=int, default=300,
                             help="al terminar, evalúa el óptimo a estas iteraciones (0 = no)")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = opciones().parse_args(argv)
    if args.comando == "reconstruye":
        cmd_reconstruye(args)
    elif args.comando == "busca":
        cmd_busca(args)
    else:
        cmd_rejilla(args)


if __name__ == "__main__":
    main()
