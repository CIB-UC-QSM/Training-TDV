# Checkpoints entrenados 3D

Las redes 3D de la rejilla gruesa lineal (2026-11-13), copiadas el 2026-11-26 de los estados de
`runs/`, que se borraron ese día. Son copias **sin el estado del optimizador**: claves `config`,
`model`, `iteration`, `args` (las banderas de su corrida) y `origen` (el estado del que salen).
Cargan con `evaluate.load_vnet` y sirven de punto de partida para `train3d.py --pesos`, que lee
sólo `model`. No sirven para `--reanudar`, que pide el estado completo.

Común a todas: TDV 3D de 32 features y S = 10. Se entrenaron con cubos de 48³ enteros dentro del
cerebro, de `lista_train_1000.txt`, con lote 32, en modo `rapido` (bf16) y por épocas. Las ciegas
sortean σ log-uniforme por parche, en escala 0–255.

| archivo | iteración | corrida de origen | qué es |
|---|---|---|---|
| `3d-14880.pth` | 14 880 | `ciego-epocas-l32-20k` | ciega, σ ∈ [0.81, 55] |
| `3d-24304.pth` | 24 304 | `ciego-epocas-l32-30k` | ciega, σ ∈ [0.81, 55] |
| `3d-reentrena-0992.pth` | 992 | `ciego-reentrena-14880` | re-entrenada desde la 14 880 con `--pesos`: cubos de borde al 30 %, σ ∈ [0.81, 42], lr en rampa; su `best_qsm` |
| `3d-reentrena-12400.pth` | 12 400 | `ciego-reentrena-14880` | la misma, en su última validación |
| `3d-g5-14880-0992.pth` | 992 | `ciego-g5-desde14880` | re-entrenada desde la 14 880 con ganancia relativa ×5 (`--aug-ganancia 5`), σ ∈ [0.81, 42]; su última validación sana |
| `3d-g5-24304-0496.pth` | 496 | `ciego-g5-desde24304` | lo mismo desde la 24 304; su única validación |
| `3d-snr50-1488.pth` | 1 488 | `snr50-cerebro-30k` | σ fijo 5.1 (SNR 50) |

Mejor NRMSE de la rejilla gruesa: ADMM lineal, 100 iteraciones, α × (½, 1, 2, 4) y μ × (⅓, 1, 3)
alrededor del centro de cada sujeto.

| archivo | COSMOS | Sim2 |
|---|---|---|
| `3d-14880.pth` | 26.00 % | 29.73 % |
| `3d-24304.pth` | 27.30 % | 29.76 % |
| `3d-reentrena-0992.pth` | 25.76 % | 30.10 % |
| `3d-reentrena-12400.pth` | 27.64 % | 31.84 % |
| `3d-g5-14880-0992.pth` | 28.50 % | 29.91 % |
| `3d-g5-24304-0496.pth` | 27.46 % | 29.59 % |
| `3d-snr50-1488.pth` | 30.32 % | 39.66 % |
| oficial 2D (`../Oficiales/tdv3-3-25-f32-color.pth`) | 26.17 % | 30.69 % |

```bash
uv run python -c "from evaluate import load_vnet; m, c = load_vnet('checkpoints/Entrenados3D/3d-14880.pth'); print(float(m.T), float(m.lmbda))"
```
