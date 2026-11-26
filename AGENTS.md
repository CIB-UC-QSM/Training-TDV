# Contexto para agentes

Training-TDV entrena *Total Deep Variation* (Kobler et al., 2020/2022) en 3D (`train3d.py`) como
prior de un ADMM *plug-and-play* de QSM. Entrena sobre cubos de cerebro de T1 (`datasets/ldm100k3d`,
no QSM); valida el denoising en el cerebro (PSNR a `--sigma` y a SNR 25, 50 y 100) y reconstruye QSM
en COSMOS (elige `best_qsm.pth` y gobierna la meseta del `lr`) y en Sim2 (sólo registro). La corrida
larga corre en otra máquina. **La fase 2D está cerrada**: `train.py` se conserva porque `train3d.py`
importa su receta.

Dónde vive cada cosa (aquí no se repite lo que ya está allí):
- **Uso, banderas y archivos de salida:** [`README.md`](README.md).
- **Flujo del código, qué viene de TDV original vs qué agregamos, porqué de cada constante e hipótesis descartadas:** [`docs/porque-del-codigo.md`](docs/porque-del-codigo.md).
- **Bibliografía destilada:** `docs/papers/notes/` (skill `papers`).

## Por dónde empezar

- **Qué corre hoy en esta máquina (mirar siempre antes de usar GPU o tocar entornos):**
  `systemctl --user list-units 'tdv-*'` y `nvidia-smi` (máquina compartida: verificar dueño de cada
  proceso con `ps -o user= -p <pid>`). Cada corrida local vive en `runs/<nombre>/` (`plan.sh`,
  `codigo/`, `salida.log`); el seguimiento remoto, en W&B (`training-tdv3d`).
- **Para auditar o modificar código:** tener abierto al lado [`docs/porque-del-codigo.md`](docs/porque-del-codigo.md),
  que sigue el orden de lectura de `ddr/` → `train.py` → `train3d.py` → `ddr/qsm3d.py` → `ddr/seguimiento.py`.
- **Skills bajo demanda** (en `.claude/skills/<nombre>/SKILL.md`, enlazadas en `.agents/skills/`):
  `huella` (estilo de código y cuándo no usar clases), `afirmar` (verificar o retirar afirmaciones),
  `tanda` (pre-registro y cierre de tandas), `papers` (notas de los artículos).

## Mecánica de la sesión

- **Ágil en el análisis, estricto en la operación.** Las reglas de hardware, entorno y contratos de
  serialización (abajo) no se negocian nunca. Las decisiones científicas previas («Lo que no sirve»,
  «Qué NO tocar») están para no proponer por reflejo trucos de manual que acá ya fallaron; **si el
  autor pide explorar una variante o probar un mecanismo nuevo, se diseña o se implementa sin
  bloquearlo burocráticamente**.
- **Subagentes:** sólo cuando ahorran tiempo real o para auditar/refutar una conclusión; acotados y
  con el modelo o `effort` mínimo que alcance (`low` / modelo liviano para buscar o listar; `medium`
  para leer y auditar; `high` sólo para verificar un razonamiento difícil). Nunca para lanzar
  corridas ni usar GPU.
- **Herramientas y mediciones:** scripts operativos y de evaluación QSM versionados en `scripts/`
  (`congela_corrida.py`, `vigila_corrida.py`, `evalua_qsm.py`, `pares_trazas_3d.py`,
  `poder_logrank.py`); constructores y lectores de datos en `datasets/`. Python de más de ~20
  líneas va a un archivo, no inline en bash; no dejar scripts desechables con rutas muertas.
- **Lanzar una corrida** (sólo si el autor lo pide, y tras verificar Reglas 2, 11 y 12): primero se
  congela el código con `.venv/bin/python scripts/congela_corrida.py <nombre> -- <banderas>`
  (copia lo versionado a `runs/<nombre>/codigo/`, guarda `codigo.diff` y escribe `plan.sh`; archivos
  nuevos requieren `git add` previo). Luego se lanza como unidad:
  `systemd-run --user --collect --unit tdv-<nombre> -p AllowedCPUs=16-31 -E CUDA_VISIBLE_DEVICES=1 runs/<nombre>/plan.sh`.
  Una cola espera mirando la unidad (`systemctl --user is-active -q`), nunca con `pgrep`.
- **Toda corrida lanzada lleva su vigilante** en segundo plano en el mismo turno:
  `.venv/bin/python scripts/vigila_corrida.py runs/<nombre>/salida.log tdv-<nombre>`.
  Sale únicamente cuando aparece una línea que pide atención (`TRABADA`, `Traceback`/`Error`/`FALLÓ`,
  corte por meseta, `ALERTA:` de validación/QSM, `AVISO:` de `control.json`) o cuando la unidad
  termina; si la corrida sigue viva tras revisar el aviso, se relanza. Nota: ante `TRABADA`,
  **`train3d.py` ejecuta solo su protocolo de destrabado** (`responde_trabada`: vuelve a la última
  validación sana, parte el `lr` y sondea 20 lotes); el agente avisa al autor y no mata ni relanza
  por su cuenta.
- **Parar una corrida** (`systemctl --user stop tdv-<nombre>`) lo decide exclusivamente el autor.
  `pgrep`/`pkill`, sólo sobre procesos propios y anclados:
  `pgrep -u "$USER" -af '^[^ ]*python[0-9.]*( +-[^ ]+)* +[^ ]*train(3d)?\.py'`.
- **Trato con el autor:** el número antes que la interpretación, cada término definido la primera
  vez, medición vs derivación vs suposición dichas explícitamente, y un puntero al archivo antes que
  una paráfrasis.

## Reglas

Las 1–10 salieron de errores caros; las 11–13 son condiciones de trabajo del autor. Otros archivos
las citan por número: se editan en su lugar y **no se renumeran**.

1. **Un cambio entra por su mecanismo, no para tapar un síntoma.** Poner `lr` propio a los escalares
   o un piso `t_min` creó modos de fallo nuevos, y recortar el gradiente (`clip`) no rescató nada.
   El disyuntor es inerte mientras no rechaza: sin rechazos, la corrida es bit a bit la de la receta.
2. **Lo que corre largo corre de una copia congelada, y ni la copia ni el `.venv` activo se tocan.**
   Así el checkout principal y los worktrees se editan libremente mientras una corrida entrena. Sí
   afectan a una corrida viva: su carpeta `runs/<nombre>/codigo/` y `plan.sh` (registro inmutable),
   el `.venv` compartido (**con un python propio del `.venv` corriendo, prohibido `uv sync`,
   `uv add`, `pip` y editar `pyproject.toml` o `uv.lock`**) y sus datos al reanudar. Si algo corre
   del árbol vivo y abre subprocesos (un grid, `pytest`), no tocar los módulos que importa hasta que
   termine.
3. **Tiempos y reproducibilidad.** Un tiempo se compara en la misma GPU, libre de otros procesos, y
   a la misma iteración (el ETA inicial incluye `torch.compile`). `cudnn.benchmark` (activo en
   `rapido` e `intermedio`) cambia de algoritmo bajo contención: comparaciones bit a bit van en
   `referencia` o en CPU. **Con las GPUs ocupadas, correr los tests en CPU:**
   `CUDA_VISIBLE_DEVICES="" taskset -c 16-31 uv run pytest -k "not published_psnr"`.
4. **Una variable por vez**, o declarar explícitamente cuáles cambian juntas y qué queda confundido.
   `referencia` e `intermedio` difieren en TF32, determinismo y `benchmark`; `rapido` e `intermedio`,
   sólo en la precisión (`bfloat16` vs TF32).
5. **La comparación se diseña antes de lanzar, sobre el endpoint que se va a leer.** En 3D una
   corrida contra otra se compara rama contra tronco con los mismos parches y ruido
   (`scripts/pares_trazas_3d.py`); tasas de estallidos se comparan por log-rank sobre tiempos de
   evento (`scripts/poder_logrank.py`). Dejar pregunta y criterio escritos antes de correr (skill
   `tanda`).
6. **No re-correr una semilla para explicar una muerte puntual.** Un redondeo de `float32` cientos
   de iteraciones antes borra el estallido: lo que pertenece a una configuración es la **tasa**. De
   una corrida individual sólo se reporta qué ocurrió y si el disyuntor la contuvo (`REBOBINADO`,
   columnas 8–9 de `traza.npy`).
7. **Una hipótesis descartada vale tanto como una confirmada** si queda documentado el porqué y el
   número en `docs/porque-del-codigo.md` (o en el bloque final del módulo correspondiente).
8. **Registrar el resultado apenas termina la prueba:** configuración, número y conclusión, aunque
   el efecto sea nulo.
9. **El repositorio versionado es la única fuente.** Lo que deba perdurar va a `README.md`,
   `AGENTS.md`, `docs/porque-del-codigo.md`, `scripts/` o los docstrings; no queda sólo en `runs/`
   ni en el historial del chat.
10. **Toda afirmación se verifica antes de escribirse y, si se retira o cambia, se limpia en todos
    los sitios en el mismo cambio** (skill `afirmar`): buscar tanto el término como la cifra con
    `grep -rin --exclude-dir={.venv,runs,.git}` (o `rg`).
11. **GPU (regla estricta en máquina compartida).** Antes de lanzar, medir o tocar nada que use
    CUDA, ejecutar `nvidia-smi` y verificar dueños (`ps -o user= -p <pid>`). Por defecto se usa la
    GPU 1 (`CUDA_VISIBLE_DEVICES=1`); la GPU 0 **sólo si el autor la habilita explícitamente** (es
    compartida con otra persona). **Nunca lanzar ni medir sobre una GPU ocupada**, y jamás tocar un
    proceso ajeno. Todo comando con CUDA lleva `CUDA_VISIBLE_DEVICES` explícito.
12. **CPU: sólo los hilos 16–31** (los 16 núcleos E del i9-14900KF). Todo comando pesado (`pytest`,
    entrenamientos, barridos, scripts de datos) lleva `taskset -c 16-31` (o `-p AllowedCPUs=16-31`),
    y cualquier paralelismo de procesos se limita a 16 como máximo.
13. **Commits, push e historial.** No hacer `git commit` salvo pedido explícito del autor (en un
    worktree se entrega un solo commit final) y **nunca hacer `git push`**. No citar hashes, tags ni
    estados pasados del repo en código, tests o docs: se escribe únicamente cómo funciona hoy y lo
    obsoleto se reemplaza.

## El código

- **`ddr/` respeta el contrato de `state_dict` de `VLOGroup/tdv`:** los nombres de atributos (`K1`,
  `mb`, `KN`, `T`, `lmbda`, `conv1`, `conv2`, `conv_down`, `conv_up`) **son** las claves serializadas
  y `evaluate.py` carga con `strict=True`. Renombrarlos rompe los checkpoints oficiales y los
  propios. `../tdv` contiene el port 2D y los solvers ADMM-QSM de referencia; `a_qsm_tdv.py`
  traduce checkpoints 3D al formato externo de `QSM-TDV` (inexacto junto al borde).
- **`train3d.py` importa objetos y funciones directamente de `train.py`** (`LR`, `BETAS`, `SIGMA`,
  `STEPS`, `T_INIT`, `LAMBDA_INIT`, `MODES`, `vnet_config`, `rechaza_lote`, `respalda`, `rebobina`):
  modificar `train.py` cambia ambos entrenadores (`tests/test_train3d.py` verifica identidad con `is`).
- **Los tests son el contrato** (`uv run pytest`). Un cambio que no debe alterar la aritmética tiene
  que conservar intactos los tests de `tests/test_train3d.py` que comparan `traza.npy` bit a bit.
- **Sin `break` por `NaN` ni early stopping ad hoc:** los análisis cuentan filas de `traza.npy`. Una
  corrida terminó si existe `estado.json` con `"terminada": true`. El único corte válido en `train3d.py`
  es la meseta, que deja `corte` registrado en `estado.json`.
- **Clases nuevas, sólo si heredan de `nn.Module` o `Dataset`** (skill `huella`): el resto son
  funciones puras o sobre namespaces explícitos (`piezas`, `corrida`).
- **Estado nuevo que deba sobrevivir a un rebobinado** (p. ej. EMA) se restaura **por copia
  profunda** (`opt.load_state_dict` adopta referencias y mutaría el respaldo; ver `tests/test_disyuntor.py`).
- **Banderas de CLI en `train3d.py`:** visibles sólo las de experimento y las de la receta del paper
  (`test_los_defaults_son_la_receta`); cualquier bandera auxiliar o de diagnóstico entra con `help=OCULTA`.

## Lo que ya se sabe

Resumen ejecutivo de las trampas medidas (el detalle y los números están en
[`docs/porque-del-codigo.md`](docs/porque-del-codigo.md)):

- **Los estallidos de `‖g‖` ($10^8\text{–}10^{13}$) son gradientes exactos, no bugs numéricos**
  (`tests/test_gradient.py`): nacen en el backward con pérdida normal. Un pico mueve cualquier
  parámetro a lo sumo $\delta_{\text{Adam}} = \text{lr}/\sqrt{1-\beta_2}$ (`0.01265` en la receta),
  por eso `T_INIT = 8 * DELTA_ADAM` evita que un pico inicial clave `T` en su pared `0`.
- **Recupera rebobinar al respaldo, no sólo rechazar el lote** (cuando `‖g‖` salta, el paso anterior
  ya metió los pesos en la cuenca mala), y `‖g‖` se compara contra la **mediana móvil** de aceptadas
  (razón 10 en 3D, sin cota absoluta porque el arranque 3D sano da picos altos que se resuelven solos).
- **El PSNR de denoising no elige un buen prior PnP para QSM:** redes casi idénticas en PSNR pueden
  converger o divergir dentro del ADMM. Por eso `best_qsm.pth` y la meseta miran el NRMSE mínimo en
  COSMOS, evaluando varios `target_std` porque la red **no es equivariante a escala** y el $\alpha$
  óptimo cambia al avanzar el entrenamiento y entre sujetos.
- **La red 3D debe ver sólo cerebro (adentro y en validación):** validar con cráneo y aire hace
  divergir el borde y corrompe `best.pth` y la meseta. En datos QSM *in vivo*, el ADMM-PnP
  semiconverge (toca mínimo y luego sube) y la calibración $(\alpha, \mu)$ de simulaciones no se
  traslada directo: $\mu$ sigue al término de datos del sujeto, no a $1/\text{SNR}^2$.

## Lo que no sirve

Hipótesis ya medidas y descartadas en este problema (no proponerlas por defecto sin un mecanismo
nuevo; detalle en [`docs/porque-del-codigo.md`](docs/porque-del-codigo.md)):

- **Para estabilizar el entrenamiento:** `clip_grad_norm_` a cualquier umbral (Adam cancela la
  escala y los lotes que desvían la corrida tienen `‖g‖ ≤ 510`); `lr` separado para `T` y `λ`; piso
  `t_min > 0`; warmup del `lr` arrancando desde cero (distinto de la rampa de `--pesos` sobre una
  red ya entrenada); atar `λ = T` (Adam no es invariante de gauge); cambiar precisión o `T_init`
  entre `2·δ` y `10·δ` buscando bajar la tasa de eventos; rechazar lotes sin rebobinar o usar cota
  absoluta de `‖g‖` en 3D; reglas de deriva sobre la pérdida.
- **Para elegir checkpoints o hiperparámetros QSM sin referencia (GT):** el PSNR solo; el cociente
  `λ/T`; el número de estabilidad `(T/S)·λ_max(∇²R)` como predictor de convergencia del ADMM;
  principio de discrepancia, estacionariedad del update, estadísticas simples de `χ₀`/`W²` o el
  criterio espectral fuera del cono ($\zeta_{23}$ de Milovic, no unimodal con la red); escalar `μ`
  con `1/SNR²`.

## Qué NO tocar

Salvo pedido explícito del autor para un experimento nuevo, no alterar la arquitectura base que fija
la compatibilidad y las pruebas (`tests/test_conv.py`, `tests/test_conv3d.py`):
- **Sin ReLU, BatchNorm, LayerNorm ni autoatención:** el backward del entrenamiento deriva `∇R`, que
  exige activación $C^2$ (`StudentT2`); el jacobiano de `LayerNorm` explota como $1/\sqrt{\varepsilon}$
  en regiones planas.
- **Operadores de `ddr/conv*.py`:** padding simétrico con su adjunta exacta (no `reflect` de PyTorch),
  antialias **binomial** `[1, 4, 6, 4, 1]/16` sobre el kernel antes del `stride=2` (no bilineal),
  subida y bajada con pesos independientes, todas las capas sin `bias`, `K1` con media cero y norma
  $\ell_2 \le 1$, y potencial final identidad.
- **Mejoras baratas aún abiertas (con condiciones):** EMA de pesos (su estado debe copiarse y viajar
  con el respaldo del disyuntor), `channels_last_3d`, o AdamW excluyendo explícitamente `T` y `lmbda`
  del *weight decay*.

## Lo que no está en un clon

`.claude/`, `.agents/`, `CLAUDE.md`, `runs/`, los volúmenes/imágenes de `datasets/` y los PDFs de
`docs/papers/` existen sólo en la máquina del autor (ignorados por git). `scripts/` y los lectores
de `datasets/*.py` sí están versionados.

- **Crear un worktree:** `git worktree add -b <rama> <ruta> HEAD` y enlazarle `.venv` (respetando
  Regla 2), `runs`, `datasets/bsds500/images`, `datasets/ldm100k3d/images`,
  `datasets/ldm100k3d/mascaras`, `datasets/qsm_cosmos` (obligatorio para arrancar `train3d.py`) y
  `datasets/qsm_sim2_me` (además de `qsm_sim2_me_snr2`, `qsm_challenge2016` y `shi2022` si se
  evalúan esos sujetos con `scripts/evalua_qsm.py`).
- **`scripts/guardia_tanda.py`:** hook `PreToolUse` (activo en `.claude/settings.json` y
  `.agents/hooks.json`) que protege la Regla 2 mirando procesos propios en `/proc`: bloquea escribir
  en `runs/<X>/codigo/` (y en `runs/<X>/*.sh` si la corrida vive) y bloquea `uv sync/add/remove/lock/pip`
  o editar `pyproject.toml` / `uv.lock` cuando hay procesos usando `.venv`.
