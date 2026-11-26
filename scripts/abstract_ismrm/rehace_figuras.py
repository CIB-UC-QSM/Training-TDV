"""Rehace las figuras finales del abstract (28-10), con el término de datos no lineal: la 3D no
lineal a 300 iteraciones (χ de DIRECTOR), TV no lineal isótropo a su mejor punto en t = 300
(`tv_fansi.py` con `NL=1 ISO=1`) y la 2D, cada una a su mejor punto medido, con sus parámetros bajo
el nombre.

    .venv/bin/python scripts/abstract_ismrm/rehace_figuras.py [COSMOS|Sim2] [--final]

`D2` dice qué χ de la 2D se usa. La Fig. 1 es la de `fig_entrenamiento.py`; la Fig. 4, un solo χ
sin el borde, la 3D no lineal en Sim2 (`fig_erosion.py`), y la preview es la C (`fig_preview.py`). Escribe las especificaciones
`runs/abstract-ismrm/*-nlfinal.json`, llama a los `fig_*.py` y deja las figuras en
`runs/abstract-ismrm/*_nlfinal.png`; con `--final`, también en `runs/abstract-ismrm/final/` con los
nombres que se suben. Imprime el punto elegido de TV y sus métricas.
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

RAMA = Path(__file__).absolute().parents[2]
SAL = RAMA / "runs/abstract-ismrm"
D3 = {"COSMOS": ("runs/grid-mu-alfa/28-10-300-nl-cosmos_chis.npz",
                 "nl/COSMOS/0.0031_0.00054/it300"),
      "Sim2": ("runs/grid-mu-alfa/28-10-300-nl_chis.npz",
               "nl/Sim2/0.0102_0.00055/it300")}
D2 = {"COSMOS": {"npz": "runs/grid-mu-alfa/28-10-2d-nl-cosmos_chis.npz",
                 "clave": "2d/COSMOS/ig_0.0426_0.00568/it300", "params": "target 0.0088, μ 3.9·10⁻⁴"},
      "Sim2": {"npz": "runs/grid-mu-alfa/28-10-2d-nl-sim2-mu2_chis.npz",
               "clave": "2d/Sim2/ig_0.0426_0.02272/it300", "params": "target 0.0113, μ 2.2·10⁻³"}}
FINAL = {"fig1": "Fig1_entrenamiento.png", "fig2": "Fig2_COSMOS.png", "fig3": "Fig3_Sim2.png",
         "fig4": "Fig4_Sim2_sin_borde.png", "fig5": "Fig5_errores.png",
         "previewC": "Preview_C_concepto_y_vena.png"}
# Las ROI de los insertos de las Figs. 2 y 3: (letra, plano, fila, columna), de lado LADO_ROI.
ROIS = {"COSMOS": [("a", 0, 52, 108), ("b", 1, 72, 62), ("c", 2, 93, 62), ("d", 2, 28, 42)],
        "Sim2": [("a", 0, 20, 80), ("b", 0, 97, 34), ("c", 1, 80, 62), ("d", 2, 45, 62)]}
LADO_ROI = 30
DENOISING = ("runs/abstract-ismrm/28-10-ejemplo-denoising-snr50.npz", "50")   # la Fig. 1
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def cientifico(x: float) -> str:
    e = math.floor(math.log10(abs(x)))
    m = round(x / 10 ** e, 2)
    if m >= 10:
        m, e = m / 10, e + 1
    return f"{m:g}·10{str(e).translate(SUP)}"


def params_3d(clave: str) -> str:
    target, mu = (float(v) for v in clave.split("/")[2].split("_"))
    return f"target {target:g}, μ {cientifico(mu)}"


def mejor_tv(s: str) -> tuple:
    r = json.loads((SAL / f"28-10-tv-fansi-{s}-fino-iso-nl.json").read_text())
    clave = min(r, key=lambda k: r[k]["nrmse"][min(299, len(r[k]["nrmse"]) - 1)])
    _, a, k = clave.split("/")
    v = r[clave]
    p = v["profundidad"]["300"]
    print(f"TV no lineal {s}: α {a}, k {k} | t300 NRMSE {v['nrmse'][299]:.2f} XSIM "
          f"{v['xsim']['300']:.4f} | sin borde {p['nrmse'][4]:.2f} {p['xsim'][4]:.4f} | "
          f"puntos {len(r)}", flush=True)
    a, k = float(a), float(k)
    return (f"runs/abstract-ismrm/28-10-chi-tvisonl-{s}-{a:g}_{k:g}.npz",
            f"λ {cientifico(a)}, μ₁ {cientifico(a * k)}")


def figura(script: str, *args: str) -> None:
    subprocess.run([sys.executable, str(RAMA / "scripts/abstract_ismrm" / script), *args],
                   check=True, cwd=RAMA)


def corre(script: str, espec: dict, nombre: str) -> None:
    ruta = SAL / f"{nombre}-nlfinal.json"
    ruta.write_text(json.dumps(espec, indent=1, ensure_ascii=False))
    figura(script, str(ruta), str(SAL / f"{nombre}_nlfinal.png"))


def main() -> None:
    final = "--final" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--final"]
    sujetos = args[:1] or ["COSMOS", "Sim2"]
    tv = {s: mejor_tv(s) for s in sujetos}
    rois = {s: [{"letra": l, "plano": p, "fila": f, "col": c, "lado": LADO_ROI}
                for l, p, f, c in r] for s, r in ROIS.items()}
    hechas = []
    for s in sujetos:
        metodos = [
            {"nombre": "Reference", "npz": "referencia", "clave": ""},
            {"nombre": "TV", "npz": tv[s][0], "clave": "chi300", "params": tv[s][1]},
            {"nombre": "2D TDV", "npz": D2[s]["npz"], "clave": D2[s]["clave"], "params": D2[s]["params"]},
            {"nombre": "3D TDV (ours)", "npz": D3[s][0], "clave": D3[s][1], "params": params_3d(D3[s][1])},
        ]
        nombre = "fig2" if s == "COSMOS" else "fig3"
        corre("fig_comparacion.py", {"sujeto": s, "titulo": s, "metodos": metodos, "rois": rois[s],
                                     "error_plano": 0, "dpi": 200, "voltea_axial": s == "Sim2"}, nombre)
        hechas.append(nombre)
    if len(sujetos) == 2:
        errores = {s: [{"nombre": "TV", "npz": tv[s][0], "clave": "chi300"},
                       {"nombre": "2D TDV", "npz": D2[s]["npz"], "clave": D2[s]["clave"]},
                       {"nombre": "3D TDV (ours)", "npz": D3[s][0], "clave": D3[s][1]}]
                   for s in sujetos}
        corre("fig_errores.py", {"metodos": errores, "rango": 0.05, "dpi": 200}, "fig5")
        for script, nombre, extra in (
                ("fig_erosion.py", "fig4", [f"{D3['Sim2'][0]}:{D3['Sim2'][1]}"]),
                ("fig_preview.py", "previewC", [f"{tv['Sim2'][0]}:chi300", f"{D3['Sim2'][0]}:{D3['Sim2'][1]}"])):
            salida = str(SAL / f"{nombre}_nlfinal.png")
            figura(script, *extra[:1], *([extra[1], salida] if len(extra) > 1 else [salida]))
        figura("fig_entrenamiento.py", *DENOISING, str(SAL / "fig1_nlfinal.png"))
        hechas += ["fig5", "fig4", "previewC", "fig1"]
    if final:
        (SAL / "final").mkdir(exist_ok=True)
        for nombre in hechas:
            shutil.copy(SAL / f"{nombre}_nlfinal.png", SAL / "final" / FINAL[nombre])
            print("final:", FINAL[nombre], flush=True)


if __name__ == "__main__":
    main()
