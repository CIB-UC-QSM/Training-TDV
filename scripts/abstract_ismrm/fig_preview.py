"""Preview C del abstract (28-10): el concepto y un resultado en una sola imagen de 3:2 (3000 × 2000,
lo que pide ISMRM), legible en un teléfono. Arriba, un T1 sintético con tres cubos de entrenamiento;
abajo, el mismo recorte de Sim2 en la referencia, con TV y con la 3D (los dos no lineales, a sus
mejores puntos), grande y sin texto chico.

    .venv/bin/python scripts/abstract_ismrm/fig_preview.py <tv.npz:clave> <3d.npz:clave> <salida.png> [lado]

El recorte es el inserto b de la Fig. 3 (sagital, la vena), de `lado` vóxeles (40 por defecto),
con los cortes de `fig_comparacion.planos`; la referencia va con la máscara de evaluación, como los
métodos con la suya.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAMA = Path(__file__).absolute().parents[2]
sys.path[:0] = [str(RAMA), str(RAMA / "scripts/abstract_ismrm")]
import sujetos  # noqa: E402
from fig_comparacion import RANGO, caja, planos, recorta  # noqa: E402
from fig_entrenamiento import panel_cubos  # noqa: E402

FONDO = "#1f1f1f"
ROI = {"plano": 0, "fila": 97, "col": 34}


def main() -> None:
    lado = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    d = sujetos.carga_sim2()
    me, M = d["mascara_eval"], d["mascara"]
    recorte = caja(me)
    centro = tuple((s.start + s.stop) // 2 for s in recorte)
    roi = dict(ROI, lado=lado)
    crops = [recorta(planos(np.where(me, d["chi"], 0.0), recorte, centro)[roi["plano"]], roi)]
    for arg in sys.argv[1:3]:
        ruta, clave = arg.split(":", 1)
        chi = np.load(RAMA / ruta)[clave].astype(np.float32) * M
        crops.append(recorta(planos(chi, recorte, centro)[roi["plano"]], roi))

    fig = plt.figure(figsize=(15, 10), facecolor=FONDO)          # 3000 × 2000 a 200 dpi
    ax = fig.add_axes([0.02, 0.555, 0.285, 0.428])               # cuadrado: 4.28 × 4.28 in
    panel_cubos(ax, borde=False)
    fig.text(0.345, 0.835, "Denoiser trained only on\nsynthetic T1 cubes", ha="left",
             va="center", color="white", fontsize=44, fontweight="bold", linespacing=1.15)
    fig.text(0.345, 0.69, "as a QSM prior: a vein in Challenge 2.0 Sim2", ha="left",
             va="center", color="#d8d8d8", fontsize=28)
    for i, (im, nombre) in enumerate(zip(crops, ("Reference", "TV", "3D TDV (ours)"))):
        ax = fig.add_axes([0.02 + i * 0.325, 0.02, 0.31, 0.465])  # cuadrado: 4.65 × 4.65 in
        ax.imshow(im, cmap="gray", vmin=RANGO[0], vmax=RANGO[1], interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("white")
            s.set_linewidth(2.5)
        ax.set_title(nombre, color="white", fontsize=34, fontweight="bold", pad=10)
    fig.savefig(salida := Path(sys.argv[3]), dpi=200, facecolor=FONDO)
    print(salida)


if __name__ == "__main__":
    main()
