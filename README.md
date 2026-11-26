# Training-TDV: entrenamiento de Total Deep Variation en 3D y 2D

Este repositorio entrena desde cero el regularizador aprendido *Total Deep Variation* (TDV; Kobler
et al., 2020/2022): un denoiser variacional formulado como $S = 10$ pasos de descenso sobre una
energía convolucional aprendida. Los autores publicaron únicamente el código de inferencia y dos
checkpoints 2D; aquí se reconstruye el entrenamiento completo:

- **En 3D (`train3d.py`, flujo principal):** entrena una red 3D sobre cubos de cerebro extraídos de
  volúmenes T1 y la utiliza como prior (*plug-and-play*) dentro de un solver ADMM de reconstrucción
  de susceptibilidad magnética cuantitativa (**QSM**). Durante el entrenamiento valida tanto la
  eliminación de ruido en el cerebro (PSNR y NRMSE) como la reconstrucción QSM completa en sujetos
  de referencia (COSMOS y Sim2).
- **En 2D (`train.py`, reproducción cerrada):** replica la receta del artículo en BSDS400 y alcanza
  **31.547 dB** en CBSD68 a $\sigma = 25$ frente a los **31.53 dB** publicados. `train3d.py` importa
  sus constantes y operadores directamente desde `train.py`.

---

## Estructura del repositorio

```text
.
├── train3d.py          entrenador 3D con validación de denoising y ADMM-QSM integrado
├── train.py            entrenador 2D (receta base del artículo, compartida con train3d.py)
├── ddr/                arquitectura TDV 2D/3D, carga de datos, solver ADMM-QSM y seguimiento W&B
├── evaluate.py         carga de checkpoints 2D/3D (`load_vnet`) y evaluación de denoising
├── a_qsm_tdv.py        exporta un checkpoint 3D al formato externo de ../QSM-TDV
├── scripts/            congelado y vigilancia de corridas, evaluación/grillas QSM y análisis
├── datasets/           listas y constructores/lectores de T1 (LDM_100k) y QSM (Sim2, in vivo)
├── checkpoints/        pesos Oficiales/ (autores, 2D), Entrenados/ (propios, 2D) y Entrenados3D/
├── tests/              suite de pruebas (contrato aritmético, serialización y reanudación)
├── docs/               guía de auditoría del código (`porque-del-codigo.md`) y notas de papers
└── AGENTS.md           reglas operativas y contexto técnico para agentes de IA
```

Los volúmenes e imágenes de `datasets/` y las carpetas de corridas (`runs/`) no se versionan en git.
Para auditar el código línea por línea (qué proviene de `VLOGroup/tdv` frente a qué se añadió aquí y
de dónde sale cada constante), tener abierto al lado
[`docs/porque-del-codigo.md`](docs/porque-del-codigo.md).

---

## 1. Instalación y preparación de datos

### Entorno

Requiere Python 3.12+ gestionado con [`uv`](https://docs.astral.sh/uv/) y una GPU NVIDIA para
entrenar (las pruebas y la evaluación en pequeña escala corren también en CPU):

```bash
uv sync    # crea .venv respetando exactamente uv.lock (no usar pip)
```

### Datos para entrenamiento 3D

1. **Volúmenes T1 y máscaras de cerebro (`datasets/ldm100k3d/`, obligatorios).**
   `train3d.py` entrena exclusivamente dentro del cerebro (incluir aire y cráneo degrada el prior en
   el borde durante el ADMM). A partir de LDM_100k (Pinaya et al., 2022), los volúmenes se cachean
   en `float16` `[0, 1]` con [`datasets/cache_ldm100k3d.py`](datasets/cache_ldm100k3d.py) y sus
   máscaras binarias (`deepbet ∩ HD-BET`) se generan con
   [`datasets/mascaras_ldm100k3d.py`](datasets/mascaras_ldm100k3d.py):

   ```bash
   R=/ruta/a/LDM_100k/rawdata
   uv run python datasets/cache_ldm100k3d.py cachea --lista lista_eval.txt --split val --rawdata "$R"
   uv run python datasets/cache_ldm100k3d.py cachea --lista lista_train_8000.txt --split train --rawdata "$R"
   # Generar luego mascaras/{val,train}/*.npy siguiendo el docstring de datasets/mascaras_ldm100k3d.py
   ```

   *Con datos propios:* colocar volúmenes isotrópicos `.npy` `[D, H, W]` en `[0, 1]` dentro de
   `<raíz>/images/{train,val}/` y sus máscaras booleanas del mismo nombre y forma en
   `<raíz>/mascaras/{train,val}/`, pasando `--data-root`, `--train-list` y `--eval-list`.

2. **COSMOS (`datasets/qsm_cosmos/`, obligatorio salvo `--qsm-datos '' --meseta 0`).**
   Sujeto del QSM Challenge 2016 con fase simulada. Colocar en `datasets/qsm_cosmos/` los archivos
   `params.mat` y `chi_cosmos.mat` (de `data_mat/` en
   [CIB-UC-QSM/TDV](https://github.com/CIB-UC-QSM/TDV)) junto con `msk.mat` (`data_challenge/` de
   FANSI-toolbox). COSMOS gobierna la elección de `best_qsm.pth` y la bajada del `lr` por meseta.

3. **Sim2 multi-eco (`datasets/qsm_sim2_me/`, opcional en entrenamiento).**
   Sujeto simulado del QSM Challenge 2.0 reconstruido desde los 4 ecos complejos oficiales con el
   ajuste no lineal de FANSI ([`datasets/arma_sim2_me.py`](datasets/arma_sim2_me.py)):

   ```bash
   uv run python datasets/arma_sim2_me.py Sim2Snr1 datasets/qsm_sim2_me
   ```

   Si `datasets/qsm_sim2_me/sim2.npz` no existe, `train3d.py` desactiva la evaluación en Sim2 con un
   aviso y continúa entrenando normalmente.

4. **Sujetos *in vivo* para evaluación externa (opcionales):**
   [`datasets/challenge2016.py`](datasets/challenge2016.py) lee la fase real del Challenge 2016 en
   `datasets/qsm_challenge2016/`, y [`datasets/shi2022.py`](datasets/shi2022.py) (`descarga`, `arma`,
   `verifica`) prepara los 8 sujetos multi-orientación de Shi et al. (2022) en `datasets/shi2022/`.

---

## 2. Entrenar en 3D

### Arranque rápido

```bash
# 1. Medir VRAM y velocidad por micro-lote en la GPU disponible (no entrena):
uv run python train3d.py --out runs/sonda --sonda-vram

# 2. Corrida corta de verificación (sin requerir cuenta de W&B):
uv run python train3d.py --out runs/humo --iterations 40 --eval-every 20 --seguimiento no

# 3. Entrenamiento 3D con ruido ciego y cubos de borde:
uv run python train3d.py --out runs/mi-corrida --iterations 30000 --seed 4 --ciego --fraccion-borde
```

Para corridas largas en segundo plano conviene congelar primero una copia inmutable del código con
[`scripts/congela_corrida.py`](scripts/congela_corrida.py) (así editar el repositorio después no
afecta al proceso en vuelo) y acompañar la unidad `systemd` con
[`scripts/vigila_corrida.py`](scripts/vigila_corrida.py):

```bash
.venv/bin/python scripts/congela_corrida.py mi-corrida -- \
    --iterations 30000 --seed 4 --ciego --fraccion-borde --meseta-desde 5000
systemd-run --user --collect --unit tdv-mi-corrida \
    -E CUDA_VISIBLE_DEVICES=0 runs/mi-corrida/plan.sh
.venv/bin/python scripts/vigila_corrida.py runs/mi-corrida/salida.log tdv-mi-corrida
```

### Banderas principales (`train3d.py --help`)

`--help` muestra únicamente las banderas de configuración experimental; las banderas auxiliares de
diagnóstico o hardware (`--features`, `--patch`, `--lote`, `--micro-lote`, `--eval-every`,
`--guardar-cada`, `--seguimiento`, `--checkpointing`, `--sobreajuste`, etc.) conservan los valores
de la receta salvo que se pasen explícitamente.

| Bandera | Default | Efecto |
|---|---|---|
| `--out DIR` | *(obligatoria)* | Carpeta de salida de la corrida |
| `--iterations N` | `40000` | Techo de iteraciones (la meseta puede cortar antes) |
| `--seed N` | `0` | Semilla de muestreo de parches y ruido |
| `--sigma S` | `25` | $\sigma$ del ruido gaussiano (escala `0–255`) en entrenamiento fijo y siempre en validación |
| `--ciego` | apagada | Muestrea $\sigma \in [0.81, 42]$ (escala `0–255`) log-uniforme por parche |
| `--aug-ganancia G` | `1` | Con `--ciego`: multiplica limpia y ruidosa por $g \in [1/G, G]$ log-uniforme y pondera la pérdida por $1/g^2$ |
| `--fraccion-borde [F]` | `0` (`0.3` sin valor) | Fracción de parches que cruzan el borde del cerebro (cero fuera de $M$, pérdida sólo en $M$, como en el ADMM) |
| `--lr LR` | $4\cdot 10^{-4}\sqrt{\kappa}$ | `lr` inicial de Adam, escalado con $\kappa = \text{lote}/32$ |
| `--betas B1 B2` | $1 - \kappa(1 - \beta)$ | Momentos de Adam (`0.9 0.999` a lote 32; `0.85 0.9985` a lote 48) |
| `--t-inicial T` | $8\,\delta_{\text{Adam}}$ | Tiempo total inicial $T$ del esquema (`0.10119` en la receta) |
| `--lambda-inicial L` | $0.1\,\delta/\delta_{\text{receta}}$ | Peso inicial $\lambda$ del término de fidelidad al dato |
| `--pasos S` | `10` | Número de pasos desenrollados $S$ de la red |
| `--meseta P` | `2` | Evaluaciones QSM seguidas sin récord antes de bajar el `lr` (`0` desactiva) |
| `--meseta-desde IT` | `0` | Iteración a partir de la cual la meseta empieza a contar |
| `--meseta-mitades M` | `5` | Bajadas máximas del `lr` antes de cortar la corrida por meseta |
| `--lr-bajada F` | `0.5` | Factor multiplicativo de cada bajada de `lr` |
| `--qsm-target-std ...` | `0.0175 0.042 0.11` | `target_std` evaluados en el ADMM de COSMOS (gobierna el mejor) |
| `--qsm-target-std-sim2 ...` | `0.058 0.092` | `target_std` evaluados en el ADMM de Sim2 |
| `--reanudar RUTA` | — | Reanuda exactamente una corrida o abre una rama desde `estado-<it>.pth` |
| `--pesos RUTA` | — | Inicia una corrida nueva en `it = 0` desde los pesos de otro checkpoint |

### Qué hace por defecto la receta 3D

- **Muestreo y memoria:** extrae cubos de $48^3$ con aumento por las 48 simetrías del cubo, por
  épocas sobre `lista_train_8000.txt` (250 iteraciones por época a lote 32; lee los volúmenes del
  disco y deja en RAM sólo el índice de los cubos, ~10 GB).
  `--micro-lote auto` divide automáticamente los 32 parches en pasadas que entren en la VRAM de la
  GPU (p. ej. `3` por pasada en 16 GB, `16` en 96 GB) acumulando el gradiente exacto del lote.
- **Escalado con el tamaño de lote:** si se cambia `--lote` sin fijar `--lr` ni `--betas`, aplica la
  regla de raíz cuadrada de Adam ($\text{lr} \propto \sqrt{\kappa}$, $1 - \beta \propto \kappa$;
  Malladi et al., 2022), que mantiene invariante el paso máximo $\delta_{\text{Adam}} = \text{lr}/\sqrt{1-\beta_2}$.
- **Cadencias y precisión:** corre en modo `rapido` (`bfloat16` + TF32 + `R.grad` compilado); cada
  `500` iteraciones valida denoising, reconstruye QSM y guarda `estado-<it>.pth`; imprime progreso
  cada `25` iteraciones. Por defecto exige seguimiento `online` en Weights & Biases (`uv run wandb login`),
  o bien `--seguimiento offline` / `--seguimiento no`.
- **Meseta conjunta (QSM + PSNR):** el `lr` baja únicamente cuando en `--meseta` evaluaciones
  seguidas **ni** el NRMSE QSM mínimo en COSMOS baja de su récord **ni** el PSNR en el cerebro sube
  del suyo. Agotadas `--meseta-mitades` bajadas, la siguiente meseta termina limpiamente la corrida.

### Re-entrenar (`--pesos`), reanudar (`--reanudar`) y `control.json`

- **Re-entrenar sobre otra receta (`--pesos <ckpt.pth>`):** arranca en `it = 0`, conserva los
  momentos de Adam si el archivo los incluye (`estado-<it>.pth`, `best.pth`) y sube el `lr` en rampa
  desde `lr/10` duplicándolo tras cada validación sana hasta alcanzar `--lr`.
- **Reanudar o bifurcar (`--reanudar`):** restaura pesos, Adam, generadores pseudoaleatorios,
  ventana/respaldo del disyuntor, historia y traza. Se repite el comando original completo añadiendo
  `--reanudar`:

  ```bash
  BANDERAS="--iterations 30000 --seed 4 --ciego --meseta-desde 5000"
  # Seguir en la misma carpeta tras una interrupción:
  uv run python train3d.py --out runs/x $BANDERAS --reanudar runs/x/estado-010000.pth
  # Abrir una rama con distinto calendario en otra carpeta:
  uv run python train3d.py --out runs/x-rama $BANDERAS --reanudar runs/x/estado-005000.pth --meseta-desde 0
  ```

- **Modificar parámetros en caliente (`<out>/control.json`):** `train3d.py` detecta cambios en ese
  archivo antes de cada iteración sin detener el proceso:

  ```bash
  echo '{"lr_mitad": true, "gracia_hasta": 6000}' > runs/mi-corrida/control.json
  ```

  Claves admitidas: `lr_factor` (`> 0`, factor absoluto sobre el calendario), `lr_mitad` (`true`,
  aplica una bajada y se auto-consume), `disyuntor` (`true`/`false`), `guard` (`> 1` o `null` para
  volver al valor de CLI) y `gracia_hasta` (iteración hasta la cual la meseta no penaliza).

---

## 3. Archivos de salida y lectura del entrenamiento

| Archivo en `--out` | Contenido |
|---|---|
| `best_qsm.pth` | **Checkpoint recomendado para QSM:** menor NRMSE mínimo alcanzado por el ADMM en COSMOS |
| `best.pth`, `last.pth` | Mejor checkpoint de denoising (PSNR en cerebro) y último evaluado |
| `estado-<it>.pth` | Estado completo para `--reanudar` (cada 500 iteraciones y al finalizar) |
| `qsm.jsonl`, `qsm_sim2.jsonl` | Métricas y trayectorias completas del ADMM en cada evaluación |
| `history.json` | Historial de validaciones de denoising, estado de rampa y eventos |
| `traza.npy` | Matriz `[it, 14]` float64 con `loss`, `T`, `dT`, `λ`, `dλ`, `‖g‖`, mediana, rechazos, `lr`, efectiva y `σ` |
| `config.json` | Todas las banderas efectivas y el commit base |
| `estado.json` | Se escribe **sólo al terminar** (`"terminada": true`, motivo de `corte`, mejores métricas) |
| `seguimiento.json`, `wandb/` | Identificador de corrida y archivos locales de W&B |

> **Qué checkpoint elegir:** un PSNR alto en denoising **no** garantiza que el ADMM converja en QSM.
> Para reconstruir QSM usar siempre `best_qsm.pth` y revisar en `qsm.jsonl` la trayectoria
> `nrmse_trayectoria_pct` (si semiconverge o se estabiliza tras el mínimo).

Lectura rápida de una línea del log:

```text
[  9750/30000] loss= 112.667 lr=4.00e-04 T=0.09039 lambda=0.01655 |g|=4676.5 max|g|=8.66e+03 corr=1.228 rech=7 reb=0 ef=9750 (3.1h restantes)
```

- `loss`: error cuadrático medio sumado por parche $\Vert x_S - y\Vert_2^2$ (no hacer nada a $48^3$
  con $\sigma = 25$ vale $48^3 \cdot (25/255)^2 \approx 1\,063$).
- `corr`: $\Vert x_S - x_0\Vert / \Vert x_0 - y\Vert$ (~0.95 en régimen sano; `> 1` indica sobrecorrección).
- `rech`, `reb`, `ef`: lotes rechazados por el disyuntor, rebobinados acumulados e iteración
  efectiva (`it` descontando los pasos deshechos al rebobinar).
- **Autodestrabado (`TRABADA`):** si la corrida rebobina dos veces seguidas al mismo respaldo,
  `train3d.py` retrocede automáticamente al último `estado` validado sano, reduce el `lr` y sondea
  20 lotes sin actualizar pesos para recalibrar la mediana de `‖g‖`.

---

## 4. Evaluar y usar checkpoints

### Evaluación QSM y búsqueda de $(\alpha, \mu)$ fuera del entrenamiento

TDV no es equivariante a escala: dentro del ADMM el volumen se multiplica por $\alpha$ (fijado
directamente o mediante `target_std` $= \alpha \cdot \text{std}(\chi_0)$) antes de entrar a la red y
se divide por $\alpha$ al salir. [`scripts/evalua_qsm.py`](scripts/evalua_qsm.py) evalúa checkpoints
3D, checkpoints 2D (en tríos axiales) o `tv` sobre `cosmos`, `sim2`, `sim2_snr2`, `challenge2016` o
`shi:1..8`, con término de datos `lineal`, `nolineal` (FANSI) o `l1`:

```bash
# Reconstruir un sujeto y guardar resumen.json, láminas PNG, figura de convergencia y NIfTI:
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evalua_qsm.py reconstruye \
    runs/mi-corrida/best_qsm.pth --sujeto sim2 --datos-modelo nolineal \
    --salida runs/mi-corrida/eval-sim2 --guardar-nifti

# Comparar varios checkpoints (o TV) lado a lado en una misma figura:
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evalua_qsm.py reconstruye \
    runs/mi-corrida/best_qsm.pth checkpoints/Oficiales/tdv3-3-25-f32-color.pth tv \
    --sujeto cosmos --comparacion runs/comparacion-cosmos.png

# Buscar (α, μ) óptimos en patrón o medir la rejilla de sensibilidad 4×3 (JSON reanudable):
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evalua_qsm.py busca \
    runs/mi-corrida/best_qsm.pth --sujeto sim2 --datos-modelo nolineal \
    --target 0.058 --mu 0.001309 --salida runs/grid-sim2.json
```

### Aplicar un checkpoint desde Python (denoising 2D o 3D)

```python
import torch
from evaluate import load_vnet

model, config = load_vnet("runs/mi-corrida/best.pth", device="cuda")   # detecta 2D o 3D
with torch.no_grad():
    # z: tensor ruidoso en [0, 1] con forma [B, C, H, W] (2D) o [B, 1, D, H, W] (3D).
    # En redes entrenadas a σ fijo se reescala con c = 25 / σ; en redes ciegas (--ciego), c = 1.
    x_limpio = model(z, z)[-1]
```

### Exportar a `QSM-TDV`

Para cargar un checkpoint 3D en el repositorio externo `QSM-TDV`:

```bash
uv run python a_qsm_tdv.py runs/mi-corrida/best_qsm.pth salida_qsm_tdv/
```

Genera `checkpoint.pt` y `report.json` (`use_amp=False`). Nota: en el interior del volumen ambos
operadores coinciden, pero junto a las caras $\nabla R$ difiere `1.2–3.6 %` por el orden de
padding y antialias en la bajada de escala (`docs/porque-del-codigo.md`, sección `a_qsm_tdv.py`).

---

## 5. Llevar el entrenamiento a otro servidor

1. **Requisitos del servidor:** driver NVIDIA compatible con CUDA 13 (≥ 580), `build-essential`
   instalado (Triton / `torch.compile`), ~16 GB de RAM y ~160 GB de disco libre (~141 GB de datos
   con `lista_train_8000.txt`).
2. **Clonar e instalar el entorno exacto:**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   git clone https://github.com/CIB-UC-QSM/Training-TDV.git && cd Training-TDV
   uv sync --locked --managed-python && mkdir -p runs
   uv run wandb login
   ```
3. **Copiar los datos preparados desde la máquina de origen:**
   ```bash
   rsync -aRL --info=progress2 datasets/ldm100k3d/images datasets/ldm100k3d/mascaras \
       datasets/qsm_cosmos datasets/qsm_sim2_me usuario@servidor:Training-TDV/
   ```
4. **Verificar antes de la corrida larga:** ejecutar `uv run pytest -k "not published_psnr"`, medir
   la tarjeta con `--sonda-vram` y correr una prueba de 40 iteraciones reanudándola desde
   `estado-000020.pth`. Para que el entrenamiento sobreviva al cierre de SSH, habilitar
   `sudo loginctl enable-linger $USER` y lanzarlo con `scripts/congela_corrida.py` + `systemd-run`.

---

## 6. Cómo funciona TDV y por qué lleva disyuntor

El denoiser ejecuta $S = 10$ pasos desde la entrada ruidosa $x_0 = z$ sobre la energía variacional
$E(x) = \frac{\lambda}{2T}\Vert x - z\Vert_2^2 + R(x)$, explícitos en el regularizador aprendido $R$
e implícitos (proximales) en el término de datos:

$$x_{s+1} = \frac{x_s - \frac{T}{S}\nabla R(x_s) + \frac{\lambda}{S} z}{1 + \lambda / S}, \qquad \text{salida: } x_S.$$

$R(x)$ suma sobre píxeles/vóxeles el potencial de una red multiescala sin sesgos (primera
convolución `K1` de media cero y norma $\ell_2 \le 1$, más tres macro-bloques U-Net con activación
suave $\phi(a) = \frac{1}{2}\log(1 + a^2)$). Como el entrenamiento retropropaga a través de
$\nabla R$, la arquitectura exige activaciones $C^2$ con derivadas acotadas (sin ReLU, BatchNorm,
LayerNorm ni autoatención).

**Estallidos del gradiente y disyuntor.** Al entrenar desde cero aparecen picos genuinos de
$\Vert g\Vert$ ($10^8\text{–}10^{13}$). Ante cualquier pico, Adam acota el salto por coordenada a
$\delta_{\text{Adam}} = \text{lr}/\sqrt{1-\beta_2} \approx 0.01265$ y cancela el reescalado global
(por lo que `clip_grad_norm_` no protege la corrida). Dos mecanismos hacen estable el entrenamiento:
1. **$T_{\text{init}} = 8\,\delta_{\text{Adam}}$:** aleja $T$ de su barrera en `0` para que un pico
   aislado no anule la rama aprendida.
2. **Disyuntor con rebobinado:** descarta todo lote cuya $\Vert g\Vert$ supere $10\times$ (en 3D;
   $5\times$ en 2D) la mediana móvil de las últimas 100 iteraciones aceptadas, sin tocar pesos ni
   momentos de Adam. Si acumula 25 rechazos consecutivos, **rebobina** pesos, Adam y ventana al
   último respaldo sano en memoria. Mientras no rechaza, la aritmética es bit a bit la de la receta.

---

## 7. Fase 2D y pruebas

```bash
# Suite completa de pruebas (en CPU si las GPUs están ocupadas):
CUDA_VISIBLE_DEVICES="" uv run pytest -k "not published_psnr"

# Entrenar y evaluar la réplica 2D del artículo (requiere datasets/bsds500/images/):
uv run python train.py --out runs/replica --iterations 100000 --seed 1
uv run python evaluate.py checkpoints/Entrenados/t8delta-100k-s1.pth \
    --file-list datasets/bsds500/cbsd68.txt
```

| PSNR en CBSD68 (dB) | $\sigma = 15$ | $\sigma = 25$ | $\sigma = 50$ |
|---|---|---|---|
| Publicado (Kobler et al., 2022) | 34.12 | 31.53 | 28.26 |
| Checkpoint oficial evaluado aquí | 34.122 | 31.537 | 28.264 |
| **`t8delta-100k-s1` (entrenado aquí)** | **34.125** | **31.547** | **28.268** |

Detalles de los checkpoints 2D incluidos: [`checkpoints/Entrenados/README.md`](checkpoints/Entrenados/README.md).

---

## Referencias y licencia

- Kobler, Effland, Kunisch, Pock. *Total Deep Variation: A Stable Regularizer for Inverse Problems.*
  *IEEE TPAMI* 44(12):9163–9180, 2022 ([doi:10.1109/TPAMI.2021.3124086](https://doi.org/10.1109/TPAMI.2021.3124086);
  [arXiv:2006.08789v1](https://arxiv.org/abs/2006.08789v1)).
- Effland, Kobler, Kunisch, Pock. *Variational Networks: An Optimal Control Approach to Early
  Stopping Variational Methods for Image Restoration.* *J. Math. Imaging Vis.* 62(3):396–416, 2020.
- Milovic et al. *Fast Nonlinear Susceptibility Inversion with Variational Regularization.*
  *Magn. Reson. Med.* 80(2):814–821, 2018 (FANSI); Milovic et al., *ISMRM* 2021 (TDV-QSM).
- Langkammer et al. *Quantitative Susceptibility Mapping: Report from the 2016 Reconstruction
  Challenge.* *Magn. Reson. Med.* 79(3):1661–1673, 2018.
- Shi et al. *NeuroImage* 261:119522, 2022 (dataset QSM multi-orientación *in vivo*).
- Pinaya et al. *DGM4MICCAI*, 2022 (LDM_100k); Isensee et al. *Hum. Brain Mapp.* 40(17), 2019
  (HD-BET); Fisch et al. *Comput. Biol. Med.* 179, 2024 (deepbet); Arbeláez et al. *IEEE TPAMI*
  33(5), 2011 (BSDS500).

Licencia MIT ([`LICENSE`](LICENSE)). El regularizador de `ddr/` deriva de la implementación oficial
de inferencia [VLOGroup/tdv](https://github.com/VLOGroup/tdv) (MIT).
