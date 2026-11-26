"""La Fig. 1 del abstract (28-10): el entrenamiento de la red 3D. a) qué ve la red: tres cubos de 48³
dentro del cerebro de un T1 sintético y, en rojo, el cerebro que ningún cubo cubre; b) un ejemplo
de denoising ciego (ruidosa, salida, limpia) a un SNR por el pico.

    .venv/bin/python scripts/abstract_ismrm/fig_entrenamiento.py <denoising.npz> <snr> <salida.png>

`denoising.npz` sale de `ejemplo_denoising.py` (cortes `limpia_k`, `ruidosa_k`, `salida_k`); la
cobertura, de `28-10-cobertura-sub-004207.npz` (`cobertura_cubos.py`), en `panel_cubos`.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

RAMA = Path(__file__).absolute().parents[2]
sys.path[:0] = [str(RAMA), str(RAMA / "scripts/abstract_ismrm")]
from ddr import qsm3d  # noqa: E402
from fig_comparacion import FONDO  # noqa: E402

T1 = RAMA / "datasets/ldm100k3d/images/val/sub-004207.npy"
MASCARA = RAMA / "datasets/ldm100k3d/mascaras/val/sub-004207.npy"
LADO = 128                   # el recorte de ejemplo_denoising.py
COBERTURA = RAMA / "runs/abstract-ismrm/28-10-cobertura-sub-004207.npz"   # cobertura_cubos.py
GIRO = -90                   # el axial de LDM_100k (eje 1) con lo anterior arriba


def panel_cubos(ax, borde: bool = True) -> None:
    z = np.load(COBERTURA)
    t1, m, cub = z["t1"].astype(np.float32), z["mascara"], z["cubierto"]
    k = int(np.argmax(m.sum(axis=(0, 2))))              # el axial con más cerebro (eje 1)
    corte = qsm3d._gira(t1[:, k, :], GIRO)
    mc, cc = qsm3d._gira(m[:, k, :], GIRO), qsm3d._gira(cub[:, k, :], GIRO)
    ax.imshow(corte, cmap="gray", vmin=0, vmax=0.75, interpolation="nearest")
    if borde:                                           # cerebro que ningún cubo cubre
        capa = np.zeros((*corte.shape, 4))
        capa[mc & ~cc] = [0.88, 0.25, 0.18, 0.72]
        ax.imshow(capa, interpolation="nearest")
    ce = qsm3d._gira(z["centros"][:, k, :], GIRO)
    filas, cols = np.nonzero(ce)
    elegidos = [int(np.argmin(filas)), int(np.argmax(cols)), int(np.argmin(cols))]
    for i in elegidos:                      # tres cubos válidos centrados en este corte
        ax.add_patch(Rectangle((cols[i] - 24, filas[i] - 24), 48, 48, fill=False,
                               edgecolor="#29c5f6", linewidth=2.4))
    ax.set_axis_off()


def main() -> None:
    den = np.load(sys.argv[1])
    snr = sys.argv[2]
    salida = Path(sys.argv[3])
    fig = plt.figure(figsize=(15, 5.6), facecolor=FONDO)
    ax = fig.add_axes([0.005, 0.03, 0.30, 0.82])
    panel_cubos(ax)
    ax.legend(handles=[Patch(facecolor="none", edgecolor="#29c5f6", linewidth=2.4,
                             label="48³ training cubes"),
                       Patch(facecolor=(0.88, 0.25, 0.18, 0.72), label="never inside a cube")],
              loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=2, fontsize=12,
              frameon=True, facecolor="black", edgecolor="none", labelcolor="white",
              handlelength=1.4, columnspacing=1.2)
    fig.text(0.01, 0.93, "a   Training data: brain-interior cubes", color="white",
             fontsize=16, fontweight="bold")
    fig.text(0.335, 0.93, f"b   Blind 3D TDV denoising (peak SNR {snr})", color="white",
             fontsize=16, fontweight="bold")
    # PSNR del corte mostrado dentro del cerebro (pico = 1), con la máscara del mismo recorte
    v = np.load(T1, mmap_mode="r")
    c = [s // 2 for s in v.shape]
    rec = tuple(slice(max(ci - LADO // 2, 0), max(ci - LADO // 2, 0) + LADO) for ci in c)
    m = np.take(np.load(MASCARA)[rec].astype(bool), LADO // 2, axis=1)
    psnr = {k: 20 * np.log10(1 / np.sqrt(np.mean((den[f"{k}_1"][m] - den["limpia_1"][m]) ** 2)))
            for k in ("ruidosa", "salida")}
    print("PSNR en el cerebro, corte mostrado:", psnr)
    for j, (k, t) in enumerate((("ruidosa", "Noisy"), ("salida", "3D TDV"), ("limpia", "Clean"))):
        a2 = fig.add_axes([0.335 + j * 0.222, 0.03, 0.215, 0.80])
        a2.imshow(qsm3d._gira(den[f"{k}_1"], GIRO), cmap="gray", vmin=0, vmax=0.75,
                  interpolation="nearest")
        a2.set_axis_off()
        a2.set_title(t + (f"  ·  PSNR {psnr[k]:.1f} dB" if k in psnr else ""), color="white",
                     fontsize=15, fontweight="bold", pad=6)
    fig.savefig(salida, dpi=200, facecolor=FONDO)
    print(salida)


if __name__ == "__main__":
    main()
