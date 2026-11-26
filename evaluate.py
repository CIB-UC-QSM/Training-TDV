"""PSNR de un checkpoint TDV sobre imágenes completas.

    python evaluate.py checkpoints/Oficiales/tdv3-3-25-f32-color.pth --file-list datasets/bsds500/cbsd68.txt
    python evaluate.py runs/replica/best.pth --sigma 50

Para otro sigma se aplica el reescalado del paper (sec. 5.2): la entrada al nivel de ruido de
referencia y la salida de vuelta. Es una aproximación: la red no es escala-equivariante.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ddr.data import ImageDataset2D, add_noise, psnr
from ddr.data3d import UMBRAL_TEJIDO, valor_del_borde
from ddr.model import VNet2D, VNet3D
from ddr.qsm3d import nrmse_pct

__all__ = ["load_vnet", "evaluate_denoising", "evaluate_denoising3d"]


def load_vnet(path, device="cpu", efficient: bool = False) -> tuple[VNet2D | VNet3D, dict]:
    """Carga un checkpoint (oficial o propio), 2D o 3D según el `type` de su regularizador, con
    `strict=True`: si el port divergiera en nombres o formas, falla."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    vnet = VNet3D if ck["config"]["R"].get("type") == "tdv3d" else VNet2D
    model = vnet(ck["config"], efficient=efficient)
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval(), ck["config"]


@torch.no_grad()
def evaluate_denoising(model, dataset, sigma=25.0, sigma_ref=25.0, device="cpu",
                       seed=1234, data_range=1.0, noise_scale=255.0) -> dict:
    """PSNR promedio sobre `dataset`, con una realización de ruido fija por imagen."""
    scale = sigma_ref / sigma
    rows = []
    for i in range(len(dataset)):
        clean, name = dataset[i]
        clean = clean.unsqueeze(0).to(device)
        gen = torch.Generator(device="cpu").manual_seed(seed + i)
        noisy = add_noise(clean.cpu(), sigma, gen, noise_scale).to(device)

        denoised = model(noisy * scale, noisy * scale)[-1] / scale
        rows.append({
            "name": name,
            "psnr_noisy": psnr(noisy, clean, data_range),
            "psnr_denoised": psnr(denoised, clean, data_range),
        })

    return {
        "sigma": sigma,
        "num_images": len(rows),
        "psnr_noisy": float(np.mean([r["psnr_noisy"] for r in rows])),
        "psnr_denoised": float(np.mean([r["psnr_denoised"] for r in rows])),
        "per_image": rows,
    }


@torch.no_grad()
def evaluate_denoising3d(model, dataset, sigma=25.0, device="cpu", seed=1234, data_range=1.0,
                         noise_scale=255.0, amp=None, umbral_tejido=UMBRAL_TEJIDO,
                         devuelve_primero: bool = False, ganancia: float = 1.0) -> dict:
    """PSNR y NRMSE (%) medios sobre los recortes de un `VolumeDataset3D`, con un ruido fijo por
    volumen y sin reescalar sigma.

    Con las máscaras del dataset (`cerebro`), la red recibe M·(v − c), como χ en el ADMM (c, el
    valor del limpio en el borde del cerebro, se suma a la salida), y todo se mide en M
    (docs/porque-del-codigo.md, MÁSCARA DE CEREBRO). Sin ellas, en el recorte y en el tejido.
    `ganancia` multiplica la entrada y divide la salida. `amp` es el dtype de autocast de la
    corrida. Con `devuelve_primero`, `primero` lleva limpia, ruidosa y salida del volumen 0.
    """
    tipo = torch.device(device).type
    cerebro = getattr(dataset, "cerebro", None)
    rows, primero = [], None
    for i in range(len(dataset)):
        clean, name = dataset[i]
        clean = clean.unsqueeze(0)
        gen = torch.Generator(device="cpu").manual_seed(seed + i)
        noisy = add_noise(clean, sigma, gen, noise_scale)
        m = None if cerebro is None else torch.from_numpy(cerebro[i])[None, None]
        c = 0.0 if m is None else valor_del_borde(clean[0, 0].numpy(), cerebro[i])
        entrada = (noisy if m is None else (noisy - c) * m).mul(ganancia).to(device)
        with torch.autocast(tipo, dtype=amp, enabled=amp is not None):
            denoised = model(entrada, entrada)[-1].float().cpu() / ganancia + c
        # En float64: la norma en float32 de 2 M de valores pierde precisión.
        y, x, r = clean.double().numpy(), denoised.double().numpy(), noisy.double().numpy()
        if m is not None:
            mm = m.numpy()
            rows.append({"name": name,
                         "psnr_noisy": psnr(noisy[m], clean[m], data_range),
                         "psnr_denoised": psnr(denoised[m], clean[m], data_range),
                         "nrmse_noisy": nrmse_pct(r, y, mm),
                         "nrmse_denoised": nrmse_pct(x, y, mm)})
        else:
            # La máscara sale del limpio: la del ruidoso cambiaría con cada realización.
            tejido = clean > umbral_tejido
            rows.append({
                "name": name,
                "fraccion_tejido": float(tejido.float().mean()),
                "psnr_noisy": psnr(noisy, clean, data_range),
                "psnr_denoised": psnr(denoised, clean, data_range),
                "psnr_noisy_tejido": psnr(noisy[tejido], clean[tejido], data_range),
                "psnr_denoised_tejido": psnr(denoised[tejido], clean[tejido], data_range),
                "nrmse_noisy": nrmse_pct(r, y),
                "nrmse_denoised": nrmse_pct(x, y),
                "nrmse_denoised_tejido": nrmse_pct(x, y, tejido.numpy()),
            })
        if devuelve_primero and i == 0:
            vista = (lambda v: v) if m is None else (lambda v: v * m)
            primero = (vista(clean)[0, 0].numpy(), vista(noisy)[0, 0].numpy(),
                       vista(denoised)[0, 0].numpy())

    claves = [k for k in rows[0] if k not in ("name", "fraccion_tejido")] if rows else []
    return {
        "sigma": sigma,
        "region": "recorte" if cerebro is None else "cerebro",
        "num_volumenes": len(rows),
        **{k: float(np.mean([r[k] for r in rows])) for k in claves},
        "per_volume": rows,
        **({"primero": primero} if devuelve_primero else {}),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="PSNR de un checkpoint TDV en denoising gaussiano.")
    p.add_argument("checkpoint")
    p.add_argument("--data", default="datasets/bsds500", help="raíz del dataset")
    p.add_argument("--split", default="val")
    p.add_argument("--file-list", help="subconjunto canónico, p.ej. datasets/bsds500/cbsd68.txt")
    p.add_argument("--sigma", type=float, default=25.0)
    p.add_argument("--sigma-ref", type=float, default=25.0, help="sigma con el que se entrenó")
    p.add_argument("--gray", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", help="escribir el reporte JSON acá")
    args = p.parse_args()

    names = None
    if args.file_list:
        names = [l.strip() for l in Path(args.file_list).read_text().splitlines() if l.strip()]

    dataset = ImageDataset2D.from_root(args.data, args.split,
                                       channels=1 if args.gray else 3, names=names)
    model, config = load_vnet(args.checkpoint, args.device)
    report = evaluate_denoising(model, dataset, args.sigma, args.sigma_ref, args.device)

    print(f"checkpoint : {args.checkpoint}")
    print(f"conjunto   : {args.split} ({report['num_images']} imágenes)")
    print(f"sigma      : {args.sigma}   S={config['S']}")
    print(f"PSNR ruido : {report['psnr_noisy']:.2f} dB")
    print(f"PSNR salida: {report['psnr_denoised']:.2f} dB")

    if args.output:
        report["checkpoint"] = str(args.checkpoint)
        Path(args.output).write_text(json.dumps(report, indent=2))
        print(f"reporte    : {args.output}")


if __name__ == "__main__":
    main()
