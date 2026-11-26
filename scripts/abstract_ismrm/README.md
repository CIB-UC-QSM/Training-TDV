# Abstract ISMRM (28-10): las figuras finales

Los scripts que rehacen las figuras del abstract «TDV 3D como prior de QSM»: Figs. 1–5 y la
preview C, en `runs/abstract-ismrm/final/` con los nombres que se subieron. Todo se corre desde
la raíz del repositorio.

```bash
.venv/bin/python scripts/abstract_ismrm/rehace_figuras.py --final
```

## Protocolo

El de los desafíos, en `sujetos.py`.

- **COSMOS:** con `msk.mat` del desafío 2016.
- **Sim2:** con `MaskBrainExtracted` de Sim2Snr1 (QSM Challenge 2.0), y el peso de `prepara_datos`
  normalizado en esa máscara.
- **El Sim2 de acá es el viejo:** `datasets/qsm_sim2/sim2.npz`, que arma
  `datasets/prepara_sim2.py` desde `../tdv/data_mat`. No es `qsm_sim2_me`, el Sim2 rehecho desde
  los ecos que usa hoy `train3d.py`.

Cada método va a su mejor punto medido, con el término de datos no lineal de FANSI:

| método | origen del χ | dónde queda |
|---|---|---|
| 3D TDV (la 14 880) | ADMM no lineal, 300 iteraciones (28-10) | `runs/grid-mu-alfa/28-10-300-nl{,-cosmos}_chis.npz` |
| 2D TDV (la oficial) | ADMM no lineal, 300 iteraciones (28-10) | `runs/grid-mu-alfa/28-10-2d-nl-*_chis.npz` |
| TV isótropo | `tv_fansi.py` | `runs/abstract-ismrm/28-10-chi-tvisonl-*.npz` |

Los χ de la 3D y de la 2D salieron de herramientas de esa fecha que ya no están en el
repositorio: hay que conservar esos npz. El punto de cada método está en `rehace_figuras.py` (`D3`,
`D2`), o lo elige del JSON de TV.

## Archivos

| script | qué hace |
|---|---|
| `rehace_figuras.py` | rehace las seis figuras; con `--final`, las copia a `final/` |
| `sujetos.py` | carga los dos sujetos y define las capas de erosión y el XSIM por capa |
| `tv_fansi.py` | TV de FANSI con el mismo término de datos y las mismas máscaras que el ADMM de la red |
| `cobertura_cubos.py` | qué parte del cerebro cubren los cubos de entrenamiento (Fig. 1a) |
| `ejemplo_denoising.py` | un ejemplo de denoising de la 14 880 sobre un T1 de validación (Fig. 1b) |
| `fig_entrenamiento.py` | Fig. 1: los cubos de entrenamiento y el ejemplo de denoising |
| `fig_comparacion.py` | Figs. 2 y 3, COSMOS y Sim2; también los cortes y recortes que usan las demás |
| `fig_erosion.py` | Fig. 4: la 3D en Sim2 sin los 4 vóxeles del borde |
| `fig_errores.py` | Fig. 5: los mapas de error de cada método |
| `fig_preview.py` | la preview C: el concepto y un recorte de Sim2 |

## Rehacer desde los datos

Sólo hace falta si se pierden las salidas de `runs/abstract-ismrm/`:

```bash
.venv/bin/python datasets/prepara_sim2.py                         # una vez: datasets/qsm_sim2/
NL=1 ISO=1 taskset -c 16-31 .venv/bin/python scripts/abstract_ismrm/tv_fansi.py 16 COSMOS 0.0001,0.0002,0.0003 2,5,15
NL=1 ISO=1 taskset -c 16-31 .venv/bin/python scripts/abstract_ismrm/tv_fansi.py 16 Sim2 0.0002,0.0004,0.0008 2,5,15
.venv/bin/python scripts/abstract_ismrm/cobertura_cubos.py        # sub-004207
SNR=50 .venv/bin/python scripts/abstract_ismrm/ejemplo_denoising.py
.venv/bin/python scripts/abstract_ismrm/rehace_figuras.py --final
```

En `tv_fansi.py`, el tercer y el cuarto argumento son los α y los k = μ₁/α del grid. Con esos
valores se armó el JSON que lee `rehace_figuras.py`.
