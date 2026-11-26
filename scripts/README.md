# Scripts operativos y de análisis

Herramientas reutilizables para congelar, vigilar y analizar entrenamientos y para evaluar
reconstrucciones QSM fuera del bucle de entrenamiento. Los constructores y lectores de datasets
viven en [`datasets/`](../datasets/).

| Script | Qué hace |
|---|---|
| `congela_corrida.py` | Copia el código versionado a `runs/<nombre>/codigo/`, guarda `codigo.diff` y escribe `plan.sh` sin lanzar |
| `vigila_corrida.py` | Vigila `salida.log` y la unidad `systemd` de una corrida; termina ante `TRABADA`, errores, alertas o fin |
| `evalua_qsm.py` | Reconstrucción QSM (`reconstruye`), búsqueda en patrón (`busca`) y grilla (`rejilla`) para redes 3D/2D o TV |
| `pares_trazas_3d.py` | Compara dos `traza.npy` de la misma semilla fila a fila (tronco vs rama) y sus validaciones |
| `poder_logrank.py` | Potencia estadística del test log-rank sobre tiempos de evento (modelo Weibull o trazas de referencia) |
| `guardia_tanda.py` | Hook `PreToolUse` (Claude Code y Antigravity) que bloquea mutar `.venv` activo o `runs/<X>/codigo/` |
| `statusline.sh` | Línea de estado opcional para sesiones interactivas |
| `abstract_ismrm/` | Rehace las figuras finales del abstract ISMRM del 28-10 ([README](abstract_ismrm/README.md)) |

## Ejemplos rápidos

```bash
# 1. Congelar código, lanzar en GPU 1 (núcleos E 16–31) y vigilar:
.venv/bin/python scripts/congela_corrida.py mi-corrida -- --iterations 30000 --seed 4 --ciego
systemd-run --user --collect --unit tdv-mi-corrida -p AllowedCPUs=16-31 \
    -E CUDA_VISIBLE_DEVICES=1 runs/mi-corrida/plan.sh
.venv/bin/python scripts/vigila_corrida.py runs/mi-corrida/salida.log tdv-mi-corrida

# 2. Evaluar uno o varios checkpoints en QSM (COSMOS, Sim2, Challenge2016 o Shi 1..8):
CUDA_VISIBLE_DEVICES=1 taskset -c 16-31 .venv/bin/python scripts/evalua_qsm.py \
    reconstruye runs/mi-corrida/best_qsm.pth --sujeto sim2 --datos-modelo nolineal \
    --salida runs/mi-corrida/eval-sim2

# 3. Comparar tronco contra rama y estimar potencia log-rank:
.venv/bin/python scripts/pares_trazas_3d.py runs/tronco:runs/rama
.venv/bin/python scripts/poder_logrank.py --razon 3 --n 12
```
