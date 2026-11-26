"""
Entrenamiento de TDV 2D sobre BSDS400. Réplica de Kobler et al. (2020), sec. 5.1.
Una iteración: 32 parches de 93x93 con flips y rotaciones -> ruido gaussiano fresco (sigma=25)
-> S=10 pasos del esquema desenrollado -> ||x_S - y||^2 -> backward -> disyuntor de lotes -> Adam
-> re-proyección de las restricciones.

    uv run train.py --out runs/replica
    uv run train.py --out runs/prueba --iterations 2000 --mode rapido
    uv run train.py --out runs/control --guard inf        # brazo de control, sin disyuntor
"""

from __future__ import annotations

import argparse
import json
import copy
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ddr.data import ImageDataset2D, PatchDataset2D, add_noise
from ddr.data3d import add_noise_ciego
from ddr.model import VNet2D
from evaluate import evaluate_denoising

# --- RECETA DEL PAPER (sec. 5.1) -------------------------------------------------------------
# "The ADAM optimizer is employed with a mini batch size of 32 using 1e5 iterations, beta_1 = 0.9
# and beta_2 = 0.999, where the initial learning rate 4e-4 is halved every 25000 iterations."
# No tocar: es la receta de los 31.53 dB publicados.
PATCH_SIZE = 93
BATCH_SIZE = 32
ITERATIONS = 100_000
LR = 4e-4
LR_HALVE_EVERY = 25_000
BETAS = (0.9, 0.999)
SIGMA = 25.0                 # en escala 0-255
STEPS = 10                   # S, pasos desenrollados
FEATURES, SCALES, MACRO_BLOCKS = 32, 3, 3   # TDV33

# El lote se acumula en micro-lotes de 16: el mismo gradiente con la mitad de memoria.
MICRO_BATCH = 16
ACUMULACION = BATCH_SIZE // MICRO_BATCH

# --- CONTROLES APRENDIDOS --------------------------------------------------------------------
DELTA_ADAM = LR / math.sqrt(1 - BETAS[1])   # = 0.01265, el paso de Adam ante un pico
T_INIT = 8 * DELTA_ADAM                     # (porque-del-codigo, CONTROLES APRENDIDOS)
ITERACIONES_TANDA = 10_000                  # el default de --iterations; la receta es ITERATIONS
LAMBDA_INIT = 0.1

# --- DISYUNTOR DE LOTES ----------------------------------------------------------------------
# Cada número, medido (porque-del-codigo, DISYUNTOR DE LOTES).
GUARD_RATIO = 5.0       # relativo: rechaza |g| sobre esta razón de la mediana móvil
GUARD_ABS = 1e4         # absoluto: cubre el tramo en que la mediana no es estimable
GUARD_VENTANA = 100     # largo de la mediana móvil; el relativo se arma cuando se llena
GUARD_SEGUIDOS = 25     # rechazos seguidos que disparan el rebobinado
GUARD_RESPALDO = 250    # cada cuántas iteraciones sanas se refresca el respaldo en RAM
GUARD_LIMPIAS = 3       # sanas seguidas que exige el respaldo

# --- DATASET ---------------------------------------------------------------------------------
DATA_ROOT = "datasets/bsds500"
TRAIN_SPLITS = ("train", "test")   # 400 imágenes; CBSD68 vive en `val` y queda fuera
EVAL_SPLIT = "val"
EVAL_LIST = "datasets/bsds500/cbsd68.txt"
CHANNELS = 3
NOISE_SCALE = 255.0                # sigma en niveles de 8 bits
DATA_RANGE = 1.0

# --- MODOS DE EJECUCIÓN ----------------------------------------------------------------------
MODES = {
    "rapido":     {"amp": torch.bfloat16, "tf32": False, "deterministic": False, "benchmark": True},
    "intermedio": {"amp": None,           "tf32": True,  "deterministic": False, "benchmark": True},
    "referencia": {"amp": None,           "tf32": False, "deterministic": True,  "benchmark": False},
}


def vnet_config(t_init: float, channels: int = CHANNELS) -> dict:
    """Config de la VNet, verificada contra los .pth oficiales."""
    return {
        "S": STEPS,
        "R": {"type": "tdv", "config": {
            "in_channels": channels, "out_channels": 1,
            "num_features": FEATURES, "num_scales": SCALES, "num_mb": MACRO_BLOCKS,
            "multiplier": 1,   # los features NO se duplican al bajar de escala
        }},
        "D": {"type": "denoise", "config": {"use_prox": True}},
        "T_mode": "learned", "T": {"init": t_init, "min": 0.0, "max": 1000.0},
        "lambda_mode": "learned", "lambda": {"init": LAMBDA_INIT, "min": 0.0, "max": 1000.0},
    }


def prepara_backend(seed: int, mode: dict) -> None:
    """La semilla global, el determinismo y la precisión fp32 del modo."""
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = mode["benchmark"]
    if mode["deterministic"]:
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # cuDNN trae TF32 encendido de fábrica: sin esto, una corrida "fp32" no es IEEE.
    precision = "tf32" if mode["tf32"] else "ieee"
    torch.backends.cudnn.conv.fp32_precision = precision
    torch.backends.cuda.matmul.fp32_precision = precision


def rechaza_lote(gnorm: float, amp: float, escala: list[float], ratio: float, abs_max: float,
                 amp_max: float, ventana: int) -> tuple[bool, float]:
    """`True` si hay que saltarse `opt.step()`, y la mediana contra la que se comparó. `escala`
    son las últimas `ventana` normas aceptadas: el pico rechazado no entra y no sube su umbral."""
    centro = float(np.median(escala)) if escala else float("nan")
    fuera = len(escala) >= ventana and gnorm > ratio * centro
    # Un solo paso con NaN o inf vuelve NaN todos los pesos.
    if not math.isfinite(gnorm) or gnorm > abs_max or fuera or amp > amp_max:
        return True, centro
    escala.append(gnorm)
    del escala[:-ventana]
    return False, centro


def respalda(model: torch.nn.Module, opt: torch.optim.Optimizer,
             escala: list[float]) -> tuple[dict, dict, list[float]]:
    """Copia de los pesos, de `m`/`v` de Adam y de la ventana del disyuntor."""
    return copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()), list(escala)


def rebobina(model: torch.nn.Module, opt: torch.optim.Optimizer,
             respaldo: tuple[dict, dict, list[float]], escala: list[float]) -> None:
    """Vuelve pesos, momentos y ventana al respaldo. El lr, que es del calendario, no."""
    model.load_state_dict(respaldo[0])
    lr = [g["lr"] for g in opt.param_groups]
    # `load_state_dict` adopta los tensores: sin copia, los pasos siguientes mutarían el respaldo.
    opt.load_state_dict(copy.deepcopy(respaldo[1]))
    for g, valor in zip(opt.param_groups, lr):
        g["lr"] = valor
    escala[:] = respaldo[2]


def main() -> None:
    """Una corrida 2D con la receta del paper; las banderas, en el README."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="directorio de salida")
    p.add_argument("--mode", choices=MODES, default="referencia")
    p.add_argument("--iterations", type=int, default=ITERACIONES_TANDA)
    p.add_argument("--t-init", type=float, default=T_INIT)
    p.add_argument("--sigma", type=float, default=SIGMA,
                   help="sigma del ruido de entrenamiento y, siempre, el de la evaluación")
    p.add_argument("--sigma-max", type=float, default=0.0,
                   help="> 0 sortea sigma ~ U(--sigma-min, --sigma-max) por parche (ruido ciego)")
    p.add_argument("--sigma-min", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=2000)
    # Cualquier árbol `<raíz>/images/<split>/` con extensiones de `ddr.data.IMAGE_LOADERS`.
    p.add_argument("--data-root", default=DATA_ROOT)
    p.add_argument("--train-splits", default=",".join(TRAIN_SPLITS))
    p.add_argument("--eval-split", default=EVAL_SPLIT)
    p.add_argument("--eval-list", default=EVAL_LIST)
    p.add_argument("--channels", type=int, default=CHANNELS,
                   help="1 para datos en gris (T1, QSM): cambia la primera conv y el conteo")
    p.add_argument("--lr-halve-every", type=int, default=LR_HALVE_EVERY)
    p.add_argument("--lr-halve-start", type=int, default=0,
                   help="iteración del primer halving; 0 la pone en --lr-halve-every")
    p.add_argument("--lr-halvings", type=int, default=0,
                   help="cuántos halvings como máximo; 0 no pone tope")
    # `inf` no recorta y devuelve la norma igual; un umbral finito se aparta de la receta.
    p.add_argument("--clip", type=float, default=float("inf"), help="norma máxima del gradiente")
    p.add_argument("--guard", type=float, default=GUARD_RATIO,
                   help="rechaza el lote si |g| supera esta razón sobre su mediana móvil")
    p.add_argument("--guard-abs", type=float, default=GUARD_ABS,
                   help="rechaza el lote si |g| supera esta cota absoluta. `inf` la apaga")
    p.add_argument("--guard-ventana", type=int, default=GUARD_VENTANA)
    p.add_argument("--guard-seguidos", type=int, default=GUARD_SEGUIDOS,
                   help="rechazos seguidos que disparan el rebobinado al respaldo. 0 lo apaga")
    p.add_argument("--guard-respaldo", type=int, default=GUARD_RESPALDO,
                   help="cada cuántas iteraciones sanas se refresca el respaldo")
    p.add_argument("--guard-limpias", type=int, default=GUARD_LIMPIAS,
                   help="iteraciones sanas seguidas que exige el respaldo antes de refrescarse")
    p.add_argument("--guard-amp", type=float, default=float("inf"),
                   help="rechaza también si la amplificación adjunta ||p_0||/||p_S|| supera esto")
    p.add_argument("--checkpointing", action="store_true",
                   help="recomputa el forward en el backward: -78%% de memoria, +31%% de tiempo")
    args = p.parse_args()
    if args.sigma_max > 0 and not 0 <= args.sigma_min <= args.sigma_max:
        p.error(f"--sigma-min {args.sigma_min:g} tiene que estar en [0, --sigma-max "
                f"{args.sigma_max:g}]")

    mode = MODES[args.mode]
    out = Path(args.out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepara_backend(args.seed, mode)

    config = vnet_config(args.t_init, args.channels)
    model = VNet2D(config, efficient=args.checkpointing).to(device)
    # Se compila el método `R.grad`, que es lo que llama el bucle; así el state_dict queda sin el
    # prefijo `_orig_mod.` y los checkpoints siguen intercambiables con los oficiales.
    model.R.grad = torch.compile(model.R.grad, dynamic=False)

    train_set = PatchDataset2D.from_root(
        args.data_root, tuple(args.train_splits.split(",")), patch_size=PATCH_SIZE,
        channels=args.channels, length=args.iterations * BATCH_SIZE, seed=args.seed * 100,
    )
    loader = DataLoader(train_set, batch_size=MICRO_BATCH, shuffle=False, drop_last=True,
                        num_workers=16, pin_memory=(device.type == "cuda"),
                        persistent_workers=True, prefetch_factor=4)
    names = [l.strip() for l in Path(args.eval_list).read_text().splitlines() if l.strip()]
    eval_set = ImageDataset2D.from_root(args.data_root, args.eval_split, args.channels, names)

    # Un solo grupo y un solo lr, como la receta (AGENTS.md, regla 1).
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=BETAS)
    # Hitos explícitos en vez de StepLR: con los defaults, el mismo lr en cada iteración.
    primero = args.lr_halve_start or args.lr_halve_every
    hitos = list(range(primero, args.iterations + 1, args.lr_halve_every))
    if args.lr_halvings:
        hitos = hitos[:args.lr_halvings]
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=hitos, gamma=0.5)
    noise_gen = torch.Generator(device="cpu").manual_seed(args.seed * 100 + 1)
    mide_amp = math.isfinite(args.guard_amp)

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"parámetros: {sum(p.numel() for p in model.parameters()):,} | "
          f"batch {BATCH_SIZE} = {ACUMULACION}x{MICRO_BATCH} | modo {args.mode} | "
          f"datos {args.data_root} ({args.channels}ch, {len(train_set.images)} imgs, "
          f"{len(eval_set)} de eval) | hitos lr {hitos} | "
          f"T_init={args.t_init:g} | lambda_init={LAMBDA_INIT:g} | "
          + (f"sigma~U({args.sigma_min:g}, {args.sigma_max:g}) | " if args.sigma_max > 0 else "")
          + f"clip={args.clip:g} | "
          f"guard={args.guard:g}x mediana({args.guard_ventana}) | abs={args.guard_abs:g} | "
          f"rebobina a los {args.guard_seguidos} seguidos | respaldo tras "
          f"{args.guard_limpias} limpias | guard_amp={args.guard_amp:g}"
          + ("  [checkpointing]" if args.checkpointing else ""), flush=True)

    history, best_psnr, max_grad, t0 = [], 0.0, 0.0, time.time()
    escala, rechazos, seguidos, max_seguidos = [], 0, 0, 0
    respaldo, it_respaldo, rebobinados, limpias = None, 0, 0, 0
    # Una fila por iteración: las divergencias pasan dentro de una sola.
    traza = np.zeros((args.iterations, 10), dtype=np.float64)
    # loss T dT lambda dlambda |g| centro amp rechazado rebobinado
    # Los análisis la leen por posición; `traza[:, 7]` significa lo mismo en los dos formatos
    # (éste y el de 30 columnas de la medición del adjunto).
    lotes = iter(loader)

    for it in range(1, args.iterations + 1):
        opt.zero_grad(set_to_none=True)
        perdida = torch.zeros((), device=device)
        p0, pS = torch.zeros((), device=device), torch.zeros((), device=device)
        for _ in range(ACUMULACION):
            lote = next(lotes)
            if args.sigma_max > 0:
                noisy = add_noise_ciego(lote, args.sigma_min, args.sigma_max, noise_gen,
                                        NOISE_SCALE)[0].to(device, non_blocking=True)
            else:
                noisy = add_noise(lote, args.sigma, noise_gen, NOISE_SCALE).to(device,
                                                                              non_blocking=True)
            clean = lote.to(device, non_blocking=True)
            if mide_amp:
                noisy.requires_grad_(True)

            with torch.autocast(device.type, dtype=mode["amp"], enabled=mode["amp"] is not None):
                states = model(noisy, noisy)
                loss = (states[-1].float() - clean.float()).pow(2).flatten(1).sum(1).mean()

            (loss / ACUMULACION).backward()
            perdida += loss.detach() / ACUMULACION
            # `states[-1]` es una vista nueva en cada indexado y no retiene `.grad`: p_S sale de la
            # pérdida en forma cerrada.
            if mide_amp:
                p0 += noisy.grad.norm() / ACUMULACION
                pS += 2 * (states[-1].detach().float() - clean.float()).norm() / (
                    MICRO_BATCH * ACUMULACION ** 2)

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip).item()

        amp = (p0 / pS).item() if mide_amp else float("nan")
        rechazado, centro = rechaza_lote(gnorm, amp, escala, args.guard, args.guard_abs,
                                         args.guard_amp, args.guard_ventana)

        # antes del paso: los valores que produjeron esta pérdida
        traza[it - 1, :5] = torch.stack((perdida, model.T.detach(), model.T.grad,
                                         model.lmbda.detach(), model.lmbda.grad)).cpu().numpy()

        # El lote rechazado no da el paso; el calendario del lr sigue.
        if not rechazado:
            opt.step()
        sched.step()
        model.project_()   # media cero y norma <=1 en K1, positividad de T y lambda

        rebobinado = False
        if rechazado:
            rechazos += 1
            seguidos, limpias = seguidos + 1, 0
            max_seguidos = max(max_seguidos, seguidos)
            if respaldo is not None and 0 < args.guard_seguidos <= seguidos:
                rebobina(model, opt, respaldo, escala)
                rebobinados, seguidos, rebobinado = rebobinados + 1, 0, True
                print(f"[{it:6d}] REBOBINADO a la it {it_respaldo} "
                      f"({rebobinados} en lo que va) |g|={gnorm:.3g}", flush=True)
            elif seguidos <= 3 or seguidos % 1000 == 0:
                print(f"[{it:6d}] LOTE RECHAZADO |g|={gnorm:.1f} mediana={centro:.1f} "
                      f"amp={amp:.3g} loss={perdida.item():.3f} (seguidos {seguidos})", flush=True)
        else:
            seguidos = 0
            limpias += 1
            # Cuenta desde el último respaldo, no por múltiplos de `it` (DISYUNTOR DE LOTES).
            if limpias >= args.guard_limpias and (
                    respaldo is None or it - it_respaldo >= args.guard_respaldo):
                respaldo, it_respaldo = respalda(model, opt, escala), it

        traza[it - 1, 5:] = (gnorm, centro, amp, rechazado, rebobinado)
        max_grad = max(max_grad, gnorm)

        if it % args.log_every == 0:
            # `corr`: la corrección en unidades del ruido; ~1 es denoising sano.
            with torch.no_grad():
                corr = ((states[-1] - states[0]).norm() / (noisy - clean).norm()).item()
            eta = (time.time() - t0) / it * (args.iterations - it) / 3600
            print(f"[{it:6d}/{args.iterations}] loss={perdida.item():8.3f} "
                  f"lr={sched.get_last_lr()[0]:.2e} "
                  f"T={model.T.item():.5f} lambda={model.lmbda.item():.5f} "
                  f"|g|={gnorm:.1f} max|g|={max_grad:.3g} corr={corr:.3f} rech={rechazos} "
                  f"reb={rebobinados} ({eta:.1f}h restantes)", flush=True)
            max_grad = 0.0

        if it % args.eval_every == 0 or it == args.iterations:
            model.eval()
            report = evaluate_denoising(model, eval_set, args.sigma, args.sigma, device,
                                        data_range=DATA_RANGE, noise_scale=NOISE_SCALE)
            model.train()
            dB = report["psnr_denoised"]
            history.append({"iteration": it, "psnr": dB,
                            "T": model.T.item(), "lambda": model.lmbda.item()})
            (out / "history.json").write_text(json.dumps(history, indent=2))

            np.save(out / "traza.npy", traza[:it])
            payload = {"config": config, "model": model.state_dict(), "iteration": it,
                       "psnr": dB, "optimizer": opt.state_dict()}
            torch.save(payload, out / "last.pth")
            if dB > best_psnr:
                best_psnr = dB
                torch.save(payload, out / "best.pth")
            print(f"    eval PSNR={dB:.3f} dB ({report['num_images']} imgs)"
                  + ("  *mejor*" if dB == best_psnr else ""), flush=True)

    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    horas = (time.time() - t0) / 3600
    # El estado se escribe, no se deduce de la traza: una corrida muerta no es una censurada.
    (out / "estado.json").write_text(json.dumps({
        "terminada": True, "iteraciones_pedidas": args.iterations,
        "iteraciones_hechas": args.iterations, "mejor_psnr": best_psnr,
        "psnr_final": history[-1]["psnr"] if history else None,
        "rechazos": rechazos, "max_seguidos": max_seguidos, "rebobinados": rebobinados,
        "horas": round(horas, 3), "vram_pico_gb": round(peak, 2)}, indent=2))
    print(f"\nmejor PSNR: {best_psnr:.3f} dB | {horas:.2f} h | "
          f"VRAM pico {peak:.2f} GB | lotes rechazados {rechazos} de {args.iterations} "
          f"(máx. seguidos {max_seguidos}) | rebobinados {rebobinados}", flush=True)


if __name__ == "__main__":
    main()
