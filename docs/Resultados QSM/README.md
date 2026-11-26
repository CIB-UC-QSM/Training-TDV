# Resultados QSM (desde el 27-10)

Figuras y tablas de la evaluación QSM de la rama a 30 000 (`ciego-epocas-l32-30k`) y sus
checkpoints (contexto y mecanismos en [`docs/porque-del-codigo.md`](../porque-del-codigo.md),
sección EVALUACIÓN QSM). Las figuras llevan sólo NRMSE y XSIM.

Todo QSM es con máscara: en COSMOS, la del desafío 2016 (`msk.mat`, igual a χ ≠ 0) para el ADMM y
la evaluación; en Sim2, `mask_final` para los dos. "Erosionada e" es esa misma máscara sin sus e
capas de borde, sólo para evaluar (el ADMM corre siempre con la estándar).

## Entrenamiento

| figura | qué muestra | fuente |
|---|---|---|
| `27-10-T_lambda_lr.png` | T, λ y lr del linaje 10k → 20k → 30k, con los lr/2 de la meseta. T queda fija desde la 14 880; λ sube de 0.028 a 0.050 | `traza.npy` del linaje |
| `27-10-pareado_lr.png` | Las ramas a 20 000 (lr 4e-4) y a 30 000 (lr/2) desde la 14 880, con los mismos lotes: diferencia de pérdida lote a lote y validación en la 15 872 | `scripts/pares_trazas_3d.py` |
| `27-10-qsm_por_target_rama30k.png` | NRMSE y XSIM de la evaluación del entrenamiento (su protocolo: máscara del autor, μ 0.008, corte) a target 0.02, 0.05 y 0.15, de la 10 416 a la 24 304, en COSMOS y Sim2 | `qsm.jsonl` y `qsm_sim2.jsonl` |

## Máscaras

| figura | qué muestra | fuente |
|---|---|---|
| `27-10-mascaras_qsm.png` | Por qué se cambió la máscara: en COSMOS, la del autor (magnitud) contra χ ≠ 0, que es exactamente el `msk.mat` del desafío; en Sim2, `mask_final` contra el skull-stripping del autor sobre su peso | `docs/porque-del-codigo.md` (`ddr/qsm3d.py`) |

## La 14 880 con las máscaras del desafío en los dos sujetos (28-10)

COSMOS con `msk.mat` y Sim2 (Sim2Snr1) con `MaskBrainExtracted`, en el ADMM y en la evaluación.
La máscara de Sim2 que se usaba antes (`mask_final`) era la del desafío dilatada hasta 3 vóxeles.

| figura | qué muestra | fuente |
|---|---|---|
| `28-10-grid_14880.png` | El grid μ = k·α de la 14 880 en el plano (target, μ): NRMSE y XSIM en t = 100, COSMOS y Sim2; los elegidos con el criterio de k (estrella: los dos sujetos; rombo: el propio) | `runs/grid-mu-alfa/` |
| `28-10-mu_alfa_por_k_14880.png` | El criterio de k: NRMSE a lo largo de k en la línea s*, con sus mínimos locales y su XSIM, para la media de los dos sujetos, COSMOS y Sim2 | ídem |
| `28-10-tabla_14880.png` | La 14 880 a los parámetros elegidos: NRMSE y XSIM con la máscara del desafío y la erosionada 4, y en Sim2 el streaking y el momento de la calcificación (métricas del desafío) | ídem |
| `28-10-mapas_14880.png` | χ, referencia y error de la 14 880 a esos parámetros; en Sim2, el corte de la calcificación y un zoom | ídem |
| `28-10-quien_gana.png` | El veredicto entre la 14 880 y la 23 312 con las máscaras del desafío: cada una a sus parámetros por el criterio de k (conjuntos y propios), con la máscara del desafío y la erosionada 4; NRMSE, XSIM y streaking de la calcificación | `runs/grid-mu-alfa/` |
| `28-10-calcificacion_sim2.png` | La calcificación de Sim2 por término de datos (lineal del autor, lineal con el peso de FANSI y no lineal, igualados): streaking, momento, NRMSE en el anillo, y NRMSE y XSIM de todo Sim2. El no lineal baja el streaking 26–40 % | `docs/porque-del-codigo.md` (`ddr/qsm3d.py`) |

## El último checkpoint (28-10)

| figura | qué muestra | fuente |
|---|---|---|
| `28-10-23312_por_capa.png` | Izquierda: RMSE de la 23 312 sobre el de la 14 880 por capa de profundidad en COSMOS (máscara del desafío): 1.5–1.6 en las 3 primeras capas, 0.90–0.97 desde la 7. Derecha: lo que se probó para sacarle el borde (máscara dilatada en el ADMM: mejora el borde y empeora el interior; relleno fuera de la máscara: empeora todo) | `docs/porque-del-codigo.md` (CUBOS DE BORDE) |
