# Guía de auditoría y porqué del código

Este documento está pensado para **tenerlo abierto al lado del editor mientras auditás el código de
principio a fin**. Para cada módulo sigue el orden real de sus líneas, explica el flujo de datos y
de llamadas, justifica cada constante con su medición o derivación, registra qué alternativas se
probaron y fallaron, y distingue explícitamente **de dónde salió cada pieza**:

- **[TDV original]** — de Kobler et al. (*Total Deep Variation*, 2020/2022) y su repositorio oficial
  `VLOGroup/tdv` (que publicó **sólo inferencia 2D** y dos checkpoints `.pth`, nunca el código de
  entrenamiento).
- **[Port QSM 2D / `../tdv`]** — del port PyTorch sin `optox` y del solver ADMM *plug-and-play*
  pseudo-3D (`wTDV_QSM_torch_3d.py`, Milovic et al., 2022) en `../tdv`.
- **[FANSI]** — traducido línea por línea desde MATLAB (`nlTV.m`, `nlL1TV.m`, `compute_hfen.m`,
  `compute_xsim.m` del FANSI-toolbox).
- **[Propio]** — reconstruido o diseñado en este repositorio (extensión 3D exacta, receta e inits de
  entrenamiento, disyuntor con rebobinado y destrabado automático, muestreo en máscara cerebral y
  cubos de borde, ruido ciego y ganancia relativa, evaluación QSM multi-target con parada por
  subidas, meseta conjunta QSM+PSNR, reanudación bit a bit, re-entrenamiento en rampa, control en
  caliente y seguimiento tolerante a fallos).

> **Búsqueda rápida desde los comentarios del código:** los `.py` citan secciones en mayúsculas
> (`RECETA 3D`, `MESETA`, `TRAZA`…); todas conservan su encabezado exacto y se ubican con
> `grep -n '^### ' docs/porque-del-codigo.md`. Cómo correr y las banderas están en [`README.md`](../README.md).

---

## Mapa de lectura para auditar todo el repositorio

Si querés revisar el sistema sin saltar hacia atrás, este es el orden en que cada archivo se apoya
únicamente en los anteriores:

| Orden | Archivo(s) | Líneas | Qué implementa y qué mirar al auditar | Origen principal |
|---:|---|---:|---|---|
| **1** | `ddr/conv.py` / `ddr/conv3d.py` | 246 / 218 | Operadores lineales `K`, adjuntas exactas `K^T`, padding simétrico, antialias binomial y proyección de `K1`. | [TDV original] → [Port `../tdv`] → **3D [Propio]** |
| **2** | `ddr/tdv.py` / `ddr/tdv3d.py` | 286 / 247 | Energía aprendida $R(x)$, activación $C^2$ Student-t, `MicroBlock`, U-Net persistente `MacroBlock` y $\nabla R(x)$ escrito a mano con caché local. | [TDV original] + **caché local y 3D [Propio]** |
| **3** | `ddr/model.py` | 130 | Esquema variacional desenrollado `VNet2D` / `VNet3D` ($S$ pasos, controles aprendidos `T` y `lmbda`, `prox`, `project_()`). | [TDV original] + **`VNet3D`/checkpointing [Propio]** |
| **4** | `ddr/data.py` / `ddr/data3d.py` | 177 / 469 | Carga en `float16`, las 48 simetrías del cubo, indexación por suma acumulada en máscara cerebral, cubos de borde, épocas y ruido ciego. | 2D [TDV original]; **todo `data3d.py` [Propio]** |
| **5** | `train.py` | 363 | Entrenador 2D base: receta del paper reconstruida, `T_INIT = 8·δ_Adam`, modos de precisión y primitivas del disyuntor que hereda `train3d.py`. | Hiperparámetros [TDV original]; **bucle, inits y disyuntor [Propio]** |
| **6** | `train3d.py` | 2 001 | Entrenador 3D completo (se lee desde `main` en `L1933` o de arriba abajo por bloques): micro-lotes, VRAM, calendario/meseta/rampa, `control.json`, reanudación y validación doble. | **100 % [Propio]** sobre la receta de `train.py` |
| **7** | `ddr/qsm3d.py` | 601 | ADMM *plug-and-play* (`k=3` pseudo-3D y `k=1` 3D), término de datos lineal y no lineal/L1, métricas QSM, estabilidad espectral y láminas. | Base lineal [Port `../tdv`]; no lineal [FANSI]; **`k=1`, parada y estabilidad [Propio]** |
| **8** | `ddr/seguimiento.py` | 346 | Integración W&B aislada de fallos y de RNGs, identidad de corridas/ramas (`seguimiento.json`) y alertas. | **100 % [Propio]** |
| **9** | `evaluate.py` / `a_qsm_tdv.py` | 165 / 124 | Evaluación standalone 2D/3D (`strict=True`) y traductor de checkpoints 3D al formato externo `QSM-TDV`. | **100 % [Propio]** |

---

## 1. El núcleo del modelo (`ddr/conv*.py`, `ddr/tdv*.py`, `ddr/model.py`)

### `ddr/conv.py` y `ddr/conv3d.py` — Operadores lineales con adjunta exacta

TDV no es una red feedforward común: define una energía escalar $R(x)$ y el esquema variacional usa
su **gradiente respecto de la entrada**, $\nabla_x R(x)$. En vez de construir un grafo doble de
autograd en cada uno de los $S=10$ pasos, `ddr/` calcula $\nabla_x R(x)$ explícitamente recorriendo
la red hacia atrás con las **adjuntas exactas** de cada operador lineal: $\langle K x, y \rangle =
\langle x, K^\top y \rangle$ (verificada a precisión de máquina en `tests/test_conv.py` y
`tests/test_conv3d.py`). Ojo al leer: el método `.backward(y)` de estas clases **no es el backward de
PyTorch respecto de los pesos**, sino la aplicación de $K^\top y$ (durante el entrenamiento, PyTorch
deriva a su vez a través de ambos métodos para obtener $\partial \mathcal{L} / \partial \theta$).

**Recorrido de `ddr/conv3d.py` (espejo 3D de `ddr/conv.py`):**

1. **`symmetric_pad3d` y `symmetric_pad3d_transpose` (`L29–52`) — [TDV original / `../tdv`, extendido a 3D]:**
   - Espeja copiando también el vóxel del borde (`[a, b, c] -> [b, a, a, b, c, c, b]`). **No**
     equivale a `F.pad(..., mode="reflect")` de PyTorch (que no repite el borde).
   - Su adjunta exacta (`symmetric_pad3d_transpose`) no recorta simplemente las tiras exteriores:
     **suma** lo que cayó en la zona espejada de vuelta sobre los vóxeles interiores de donde había
     salido (`L45–51`) y luego recorta. Si usaras un recorte simple, $\nabla R$ dejaría de ser el
     gradiente exacto de $R$ en los bordes.
2. **`Conv3d` (`L55–160`) — [TDV original, simplificado en 3D]:**
   - Todas las convoluciones de TDV van **sin sesgo** (`bias=False`). Inicialización gaussiana
     $\mathcal{N}(0, 1/(C_{\text{in}} k^3))$ (`L90`). (`self.weight.L_init = 1e4` en `L92` es un
     remanente inocuo del optimizador primal-dual de `VLOGroup/tdv`).
   - **Proyección en `K1` (`L93–110`):** cuando `zero_mean=True` y `bound_norm=True` (en TDV sólo se
     activan en la primera capa `K1`), se adjunta el closure `self.weight.proj = l2_proj`. Al
     inicializar (`L110`) proyecta a la **esfera** unitaria (`surface=True`, $\|w\|_2 = 1$); tras
     cada paso de Adam (`model.project_()`), proyecta a la **bola** unitaria (`surface=False`,
     $\|w\|_2 \le 1$) después de restar la media de cada filtro. Esto garantiza dos invariantes del
     paper: $R(x + c\mathbf{1}) = R(x)$ (invariancia a constantes) y acotación de Lipschitz de `K1`.
   - **Qué cambió de `conv.py` a `conv3d.py` [Propio]:** en `conv.py` (`L91–101`) existe la rama
     `invariant` y un buffer `mask` heredados de `VLOGroup/tdv` (necesarios para que los `.pth` 2D
     oficiales carguen con `strict=True`, porque traen las claves `*.mask` llenas de unos). Como
     `invariant=False` en toda la arquitectura TDV, en `conv3d.py` se eliminó `mask`: hace
     exactamente la misma cuenta con una clave menos por capa en el `state_dict` 3D.
   - **`forward` (`L115–122`) y `backward` (`L124–143`):** `forward` aplica `symmetric_pad3d` de
     ancho `k // 2` y luego `F.conv3d(..., padding=0)`; `backward` aplica primero
     `F.conv_transpose3d` (calculando `output_padding` desde `output_shape` para dimensiones impares
     cuando `stride > 1`) y después `symmetric_pad3d_transpose`.
3. **`ConvScale3d` (`L162–209`) y `ConvScaleTranspose3d` (`L211–218`) — [TDV original, extendido a 3D]:**
   - Bajada de escala con antialias **binomial** $b = [1, 4, 6, 4, 1]/16$ (`blur` registrado como
     buffer $5\times 5\times 5$, producto externo en los tres ejes, `L190–193`).
   - **Detalle crítico para auditar (`get_weight`, `L195–208`):** el filtro binomial **no** se aplica
     al volumen de activaciones, sino **al kernel aprendido** $3\times 3\times 3$ con `padding=4`,
     convirtiéndolo en un kernel efectivo $7\times 7\times 7$ antes de llamar a `Conv3d.forward`
     (que por eso espeja `7 // 2 = 3` vóxeles en el borde antes de convolucionar con `stride=2`).
   - `ConvScaleTranspose3d` invierte los roles (`forward` llama a `super().backward`, `backward` a
     `super().forward`), pero **instancia su propio `self.weight`**: en TDV los operadores de bajada
     (`conv_down`) y subida (`conv_up`) **no comparten pesos**.

### `ddr/tdv.py` y `ddr/tdv3d.py` — La energía aprendida $R(x)$

Define la densidad por píxel/vóxel $\rho(x) = \frac{1}{m} K_N \circ M_{N_{\text{mb}}} \circ \dots
\circ M_1 \circ K_1(x)$ ($m = \text{num\_features} = 32$) y la energía total $R(x) = \sum \rho(x)$.

**Recorrido de `ddr/tdv.py` + `ddr/tdv3d.py`:**

1. **Activación `student_t` y `StudentT2` (`ddr/tdv.py:33–50`) — [TDV original + precisión `bf16` Propia]:**
   - Potencial derivado del log-Student-t ($\alpha = 1$):
     $$\phi(a) = \frac{\log(1 + \alpha a^2)}{2\alpha}, \qquad \phi'(a) = \frac{a}{1 + \alpha a^2}.$$
   - Es $C^\infty$ y su derivada $\phi'(a)$ es **redescendente** (crece cerca de $0$, alcanza máximo
     $\pm 1/2$ en $a = \pm 1$ y decae como $1/a$ para saltos grandes, preservando bordes igual que un
     prior robusto no convexo). **Nunca se puede cambiar por ReLU**: $\nabla_x R$ multiplica por
     $\phi'$, y entrenar con Adam requiere derivar $\nabla_x R$, es decir $\phi''$, que en ReLU es
     cero/delta.
   - **[Propio, `L39`]:** si `x` entra en `bfloat16` o `float16` (modo `rapido`), `student_t` lo
     promueve a `float32` antes de `square()` y `log()`, respetando `float64` para los tests de
     diferencias finitas.
2. **`MicroBlock` (`tdv3d.py:28–44`) — [TDV original + caché local Propia]:**
   - Bloque residual sin sesgo $v = u + K_2 \phi(K_1 u)$ (`conv1`, `act`, `conv2`).
   - Su transpuesta exacta del jacobiano es $J(u)^\top q = q + K_1^\top (\phi'(K_1 u) \odot K_2^\top q)$
     (`L43`).
   - **Corrección clave respecto de `../tdv/ddr/tdv.py` [Propia]:** en `../tdv`, `MicroBlock.forward`
     guardaba `self.act_prime` dentro del módulo. Eso rompe `torch.utils.checkpoint` y cualquier
     doble evaluación antes del backward. Aquí `forward` devuelve `(v, act_prime)` como variable
     local (`MacroCache`), manteniendo el módulo 100 % sin estado mutable y sin tocar los nombres del
     `state_dict`.
3. **`MacroBlock` (`tdv3d.py:46–142`) — [TDV original]:**
   - U-Net de `num_scales = 3` niveles con `multiplier = 1` (32 canales en las 3 escalas; **no** se
     duplican al bajar). Tiene **5 micro-bloques**: dos en las escalas 0 y 1 (`mb[0][0..1]`,
     `mb[1][0..1]`, uno a la bajada y otro a la subida) y uno solo en el fondo (`mb[2][0]`).
   - **Persistencia multiescala (`L110`):** a diferencia de una U-Net clásica, `MacroBlock` recibe y
     devuelve la lista completa `x = [x_0, x_1, x_2]`. En el primer macro-bloque `x_1` y `x_2` entran
     como `None`; en los macro-bloques 2 y 3 ya vienen poblados y el submuestreo **se les suma**
     (`x[i + 1] = x[i + 1] + x_down`). `backward` (`L125–142`) aplica exactamente las operaciones en
     orden inverso y transpuesto.
4. **`TotalDeepVariation2D` / `TotalDeepVariation3D` (`tdv3d.py:145–247`) — [TDV original, 3D Propio]:**
   - Arquitectura `TDV33` (`num_mb=3`, `num_scales=3`, `num_features=32`): `self.K1` ($C_{\text{in}}
     \to 32$, $3^d$, media cero y norma $\le 1$) $\to$ 3 `MacroBlock`s (`self.mb`) $\to$ `self.KN`
     ($32 \to 1$, kernel $1^d$). En 3D con 1 canal de entrada suma **1 162 112 parámetros** en $R$
     (+ 2 escalares en `VNet3D` = **1 162 114**), casi $3\times$ el 2D porque cada filtro $3^3$ tiene
     27 pesos contra 9.
   - **Potencial final lineal (`_potential` / `_activation`, `L218–224`):** $\psi(u) = u / m$, por lo
     que $\psi'(u) = \mathbf{1}/m$ (ablación de la Tabla 1 de Kobler et al., 2020: una no linealidad
     final no mejora y complica la escala).
   - **`grad(x)` (`L232–237`)** corre `_transformation(x)` guardando `caches` y luego
     `_transformation_T(ones / m, caches)`. `forward(x)` delega a `grad(x)`.
     `grad_autograd_reference(x)` (`L239–244`) calcula $\nabla_x \sum \text{energy}(x)$ por autograd
     sólo para verificar en `tests/test_gradient*.py` que el adjunto manual coincide a precisión de
     máquina.

### `ddr/model.py` — La red variacional desenrollada (`VNet2D` / `VNet3D`)

**Recorrido de `ddr/model.py` (`L1–130`):**

1. **`L2DenoiseDataterm` (`L31–45`) — [TDV original]:** fidelidad gaussiana $\frac{1}{2}\|x - z\|_2^2$
   ($A = I$), cuyo operador proximal tiene forma cerrada píxel a píxel:
   $$\operatorname{prox}_{\tau D}(u, z) = \frac{u + \tau z}{1 + \tau}.$$
2. **`VNet2D` (`L47–125`) y `VNet3D` (`L127–130`):**
   - **Desacople de `T` y `lmbda` (`L59–85`) — [Código oficial de `VLOGroup/tdv`]:** en el texto del
     paper (ec. 7) el paso de regularizador y el de datos comparten un único escalar; en el código
     publicado por los autores son **dos parámetros aprendidos independientes** (`self.T` y
     `self.lmbda`), cada uno con su `proj` que hace `clamp_(0.0, 1000.0)`. Atarlos (`lmbda = T`) se
     probó y descartó aquí porque Adam no es invariante a reparametrizaciones de escala.
   - **Los $S$ pasos (`forward`, `L87–110`):** arrancando de $x_0 = x$ (en denoising se llama
     `model(noisy, noisy)`, así que $x_0 = z$), repite para $s = 1, \dots, S$:
     $$x_s = \frac{\bigl(x_{s-1} - \frac{T}{S}\nabla R(x_{s-1})\bigr) + \frac{\lambda}{S} z}{1 + \frac{\lambda}{S}},$$
     y devuelve `x_all` de forma `[S + 1, B, C, ...]` (la pérdida mira únicamente `x_all[-1] = x_S`).
   - **Detalle sutil de `efficient` / checkpointing (`L99–102`) — [Propio]:** `cp.checkpoint` sólo se
     activa si `self.efficient and x.requires_grad`. En el paso $s = 1$, la entrada $x_0 = \text{noisy}$
     **no tiene `requires_grad=True`** (salvo que se active `--guard-amp`), por lo que el paso 1
     corre normal y guarda sus activaciones para derivar respecto de los pesos de $R$; recién desde
     $s = 2$ el tensor $x_{s-1}$ arrastra gradiente de los pesos y los pasos $2 \dots S$ se
     checkpointean (`use_reentrant=False`). Eso explica el término extra `POR_VOXEL[modo, False] / S`
     en el modelo de memoria de `train3d.py` (`MEMORIA`).
   - **`project_()` (`L112–121`) — [TDV original]:** recorre `self.parameters()` ejecutando `p.proj()`
     donde exista (`K1.weight`, `T` y `lmbda`). Debe llamarse tras **cada** `opt.step()`.
   - **`VNet3D` (`L127–130`) — [Propio]:** cambia únicamente el atributo de clase
     `TDV = TotalDeepVariation3D` (definido en la clase y no como `nn.Module` hijo para no alterar
     los prefijos `R.*` del `state_dict`).
   - **Por qué `VNet` es invariante a constantes pero NO equivariante a escala:** sumar $c\mathbf{1}$
     a $x$ y a $z$ anula $K_1(x + c\mathbf{1}) = K_1 x$ (`zero_mean=True`), luego $\nabla R$ no
     cambia y el `prox` traslada $+c\mathbf{1}$ intacto hasta $x_S$. En cambio, multiplicar la
     entrada por $\alpha$ cambia el punto de trabajo de $\phi'(a) = a/(1+a^2)$: aunque no haya sesgos,
     `VNet(α·z, α·z) / α != VNet(z, z)` (en 3D cambia 14–16 % en redes ciegas y 54–94 % en redes de
     $\sigma$ fijo). De ahí que la escala $\alpha$ importe tanto dentro del ADMM de QSM.

---

## 2. Datos y muestreo (`ddr/data.py` y `ddr/data3d.py`)

### `ddr/data.py` (`L1–177`) — Datos 2D de la réplica
- **[TDV original, reconstruido de la sec. 5.1]:** imágenes RGB o gris en `[0, 1]` (`_load_pil`
  divide por `255.0`), BSDS400 = `train + test` dejando `val` reservado para `CBSD68`, parches
  aleatorios $93\times 93$ con flips horizontales/verticales y rotaciones de $90^\circ$ (8 simetrías
  del cuadrado), `add_noise` con $\sigma$ expresado sobre `255.0` y `psnr` con rango `1.0`.
- **[Propio, `L140`]:** `PatchDataset2D.__getitem__(index)` crea su propio generador
  `np.random.default_rng((self.seed, index))`: el parche `index` es función pura de `(seed, index)`
  sin importar cuántos `num_workers` usen el `DataLoader`.

### `ddr/data3d.py` (`L1–469`) — Volúmenes T1, cerebro, borde, épocas y ruido ciego [100 % Propio]

Entrenamos en cubos de cerebro T1 de `LDM_100k` cacheados como `.npy` en `[0, 1]` (percentil 99.5 de
cada T1 escalado a 1), nunca sobre mapas QSM.

**Recorrido de `ddr/data3d.py`:**

1. **Carga y recortes (`L54–78`):** `PatchDataset3D` mapea del disco los volúmenes **`np.float16`**
   (`L240` y `_del_disco`, `L407–422`: 8 000 en RAM serían ~78 GB) y convierte cada parche a
   `float32` al entregarlo; `VolumeDataset3D` (`L371–405`) recorta una ventana fija de
   `EVAL_RECORTE = 128` ($128^3$) centrada en la caja del tejido (`_recorte_centrado`).
2. **Indexación exacta de esquinas interiores (`_sumas_cubo` y `esquinas_validas`, `L80–114`):**
   - `LDM_100k` trae cráneo y fondo: al azar, sólo el **4 %** de los cubos $48^3$ caía entero dentro
     del cerebro.
   - `_sumas_cubo` calcula en $O(N)$ por tabla de suma acumulada 3D (inclusión-exclusión en 8
     esquinas, `L86–87`, restringida a la caja de la máscara para ir $\sim 3\times$ más rápido) todos
     los orígenes cuyo cubo de lado $P + 2\cdot\text{MARGEN\_CEREBRO}$ está 100 % lleno de máscara, y
     guarda sólo el vector `uint32` de índices planos (`esquinas`), descartando la máscara booleana
     (8 000 máscaras crudas ocuparían ~39 GB).
   - `MARGEN_CEREBRO = 1` porque las máscaras (`deepbet ∩ HD-BET`) tienen ~1 vóxel de incertidumbre
     en la piamadre.
3. **Geometría de cubos de borde (`L116–163`, ver `CUBOS DE BORDE` abajo):**
   - `valor_del_borde` (`L118`): media del limpio en la cáscara exterior de 1 vóxel de la máscara.
   - `esquinas_borde` (`L125`): orígenes que cruzan el borde con a lo sumo `FUERA_MAX = 0.25` afuera
     (submuestreados uniformemente si superan `MAX_ESQUINAS_BORDE = 100_000`). Las máscaras para
     borde se guardan comprimidas con `np.packbits(..., axis=-1)` (`L275`, ~0.6 MB por volumen).
   - `enmascara_cubo` (`L156`): erosiona `0..EROSION_BORDE` (`5`) vóxeles, resta `c = valor_del_borde`
     y anula el exterior: entrega `(M·(limpia - c), M)` igual que la entrada $M\cdot v$ del ADMM.
4. **Las 48 simetrías del cubo (`ORIENTACIONES` y `orienta`, `L165–183`):** las $3! \times 2^3 = 48$
   permutaciones de ejes y flips (extensión natural de las 8 de 2D).
5. **Ruido ciego (`add_noise_ciego`, `L185–212`):** sortea en orden fijo `u -> sigmas` (uniforme o
   log-uniforme) $\to$ `limpias` (si `fraccion_limpias > 0`) $\to$ `noise` gaussiano. Por ese sorteo
   previo de `sigmas`, aun con `sigma_min == sigma_max` no consume la misma secuencia aleatoria que
   `add_noise`.
6. **Determinismo y épocas en `PatchDataset3D` (`L216–369`):**
   - Cada muestra global `m = self.offset + index` instancia `np.random.default_rng((seed, m))`.
   - Con `lote_epoca` activo (`--epocas`, default en 3D), `_volumen_de` (`L298–305`) divide `m` en
     `(epoca, lugar)` y toma `permutation(n)[lugar]` con semilla `(seed, epoca, 1)`: cada volumen con
     esquinas válidas aporta exactamente un parche por época antes de repetir ninguno.
   - Los sorteos de geometría van **antes** que los de intensidad (`signo`), de modo que prender un
     aumento de intensidad o reanudar en `offset = it0 * lote` mantiene exactamente los mismos cubos
     y orientaciones (`tests/test_data3d.py` lo fija por `sha256`).

---

## train.py (la receta que hereda el 3D)

`train.py` (`L1–363`) está cerrado como experimento 2D, pero **es un módulo vivo**: `train3d.py`
importa directamente de él `LR`, `BETAS`, `SIGMA`, `STEPS`, `FEATURES`, `SCALES`, `MACRO_BLOCKS`,
`DELTA_ADAM`, `T_INIT`, `LAMBDA_INIT`, `GUARD_LIMPIAS`, `GUARD_SEGUIDOS`, `GUARD_VENTANA`, `MODES`,
`NOISE_SCALE`, `DATA_RANGE`, `vnet_config`, `prepara_backend`, `rechaza_lote`, `respalda` y `rebobina`
(`tests/test_train3d.py` verifica identidad de objetos con `is`).

**Mapa rápido de `train.py`:**
- `L31–78`: constantes de la receta del paper (`L31–48`), `DELTA_ADAM` y `T_INIT` (`L49–54`),
  constantes del disyuntor (`L55–63`), rutas BSDS (`L64–71`) y `MODES` (`L73–78`).
- `L81–140`: `vnet_config`, `prepara_backend` y las tres funciones puras del disyuntor (`rechaza_lote`,
  `respalda`, `rebobina`).
- `L142–245`: `main()` — banderas, compilación de `model.R.grad` (`L200`, se compila el **método** y
  no el módulo para que `model.state_dict()` no tenga el prefijo `_orig_mod.`), `DataLoader`, Adam de
  un solo grupo y `MultiStepLR`.
- `L247–360`: el bucle de iteraciones y la escritura final de `estado.json`.

### BUCLE

`main()` de `train.py` repite `--iterations` veces (`L247–347`):

1. **Micro-lotes exactos (`L251–275`) [Propio]:** acumula 2 micro-lotes de `MICRO_BATCH = 16` parches
   $93\times 93$ para formar el lote de `BATCH_SIZE = 32` del paper con la mitad de VRAM y el mismo
   gradiente exacto (ninguna capa de TDV mezcla muestras del lote, tipo BatchNorm).
2. **Ruido fresco (`L253–258`) [TDV original]:** cada iteración suma ruido gaussiano nuevo sobre el
   parche limpio `y`; la ruidosa `z` entra como condición y estado inicial `model(noisy, noisy)`.
3. **Los $S = 10$ pasos y la pérdida (`L263–267`) [TDV original]:** pérdida cuadrática
   $\|x_S - y\|_2^2$ sumada espacialmente por imagen y promediada en el lote; sólo interviene $x_S$.
4. **Disyuntor antes de Adam (`L276–312`) [Propio]:** `clip_grad_norm_` calcula `‖g‖` global antes de
   recortar (con `--clip inf`, default, no toca los gradientes). `rechaza_lote` decide si se ejecuta
   `opt.step()`; `sched.step()` avanza igual para respetar el calendario fijo.
5. **Re-proyección (`L290`) [TDV original]:** `model.project_()` impone media cero y norma $\le 1$ en
   `K1` y recorta `T` y `lmbda` a `[0, 1000]`.
6. **Traza y cierre (`L283, L313, L351`) [Propio]:** se graban `traza[it - 1, :5]` **antes** de
   `opt.step()` (los valores de `T` y `lmbda` que produjeron esa pérdida) y `traza[it - 1, 5:]`
   después. No hay `break` ni aborto por `NaN`: sólo al completar todas las iteraciones se escribe
   `estado.json` con `"terminada": true`.

### CONTROLES APRENDIDOS

- **Origen:** aprender `T` (tiempo total de parada, $S$ pasos de $T/S$) y `lmbda` (peso del dato) con
  pared en `0` es **[TDV original]**; la regla de inicialización `T_INIT = 8 * DELTA_ADAM` es
  **[Propia]** (los autores no publicaron sus valores iniciales: el `0.001` que aparece guardado en
  el `config` de sus `.pth` no sirve para arrancar y llevó `T` a `0` en tres corridas).
- **`DELTA_ADAM = LR / sqrt(1 - BETAS[1]) = 0.01265` (`L50`):** ante un pico aislado de gradiente de
  cualquier magnitud $G \gg 1$, el primer momento de Adam salta como $(1 - \beta_1) G$ y el segundo
  como $\sqrt{1 - \beta_2}\,G$, de modo que $G$ se cancela y el paso efectivo sobre cualquier
  parámetro vale a lo sumo $\text{lr}\cdot\frac{1-\beta_1}{\sqrt{1-\beta_2}} < \frac{\text{lr}}{\sqrt{1-\beta_2}} = \delta_{\text{Adam}}$,
  proporcional al `lr` vigente. Por eso el peligro de clavar `T` en `0` (donde el modelo colapsa a la
  identidad $x_S = z$) ocurre en la primera fase del `lr`.
- **`T_INIT = 8 * DELTA_ADAM ≈ 0.1012` y `LAMBDA_INIT = 0.1` (`L51–53`):** con `8·δ`, la réplica 2D a
  $10^5$ iteraciones en `referencia` alcanzó **31.547 dB** en CBSD68 ($\sigma = 25$) frente a los
  **31.53 dB** publicados. Bajar `T_init` no tiene un piso duro sino un costo gradual en rechazos (en
  2D a $10^5$: `2·δ` dio $-0.011\text{ dB}$ y $1.99\times$ rechazos; `1.1·δ`, $-0.022\text{ dB}$ y
  $4.7\times$; `test_regla_2delta` exige $\ge 2\delta$ como margen de higiene).
- **Gauge e invariantes:** `T` aislado no se compara entre redes; lo efectivo es $T\cdot\|\nabla R\|$
  y $\lambda\cdot\|x - z\|$. En denoising puro $\lambda$ es casi plana (poner $\lambda = 0$ en el
  checkpoint oficial baja apenas $0.033\text{ dB}$).

### DISYUNTOR DE LOTES

**100 % [Propio]** (`L55–62`, `L110–140`, `L279–312`). En una corrida 2D sana `‖g‖` ronda $10^2$,
pero de una iteración a otra puede saltar $400\times$ y llegar a $10^8\text{–}10^{13}$ con la pérdida
todavía normal. No es un error de código (`tests/test_gradient.py` verifica el gradiente contra
diferencias finitas en `float64`): unos pocos pasos aceptados con `‖g‖` moderado ($\le 510$) empujan
los pesos a una región de alta curvatura del esquema desenrollado donde todo lote subsiguiente explota.

Por qué **no sirve `clip_grad_norm_`** y sí el par **rechazo + rebobinado**:
- Un clip escala todos los gradientes por el mismo factor, pero Adam divide $m$ por $\sqrt{v}$ y
  cancela gran parte de la escala; además el lote malo igual contamina $m$ y $v$.
- Rechazar un lote saltea `opt.step()` (no toca pesos ni momentos de Adam y tampoco mete ese `‖g‖` en
  la ventana `escala`, para que un pico no infle su propio umbral, `L117–120`).
- Pero cuando `‖g‖` explota en `it`, el daño lo hizo el paso aceptado en `it - 1` o antes: por eso
  hace falta **`respalda` / `rebobina`**, que guarda en RAM copia profunda de `model.state_dict()`,
  `opt.state_dict()` y `escala`, y al acumular `GUARD_SEGUIDOS` rechazos seguidos restaura ese punto
  y continúa sorteando lotes frescos.
- **Trampa de PyTorch en `rebobina` (`L135–138`):** `opt.load_state_dict(...)` adopta referencias a
  los tensores recibidos; si no se le pasa `copy.deepcopy(respaldo[1])`, los pasos siguientes mutan
  en vivo el respaldo guardado (`tests/test_disyuntor.py`). Además `rebobina` preserva el `lr` actual
  de `param_groups` para no deshacer un halving ocurrido entre el respaldo y el rebobinado.

Constantes medidas en 2D (BSDS400):
- **`GUARD_RATIO = 5.0`:** las entradas a la cuenca mala ocurrieron a $7.70\text{–}8.97\times$ la
  mediana; `5.0` corta antes y sólo descarta el $0.15\,\%$ de lotes sanos ($318 / 205\,829$).
- **`GUARD_VENTANA = 100`:** mediana móvil (nunca EMA: en las primeras 12 iteraciones `‖g‖` sube
  naturalmente de $\sim 26$ a $\sim 830$ y una media exponencial se auto-bloquearía).
- **`GUARD_ABS = 1e4`:** protege las primeras 100 iteraciones en 2D mientras la ventana se llena
  (separa excursiones transitorias $\le 6\,113$ de roturas $\ge 1.97\cdot 10^5$). En 3D se apaga
  (`DISYUNTOR EN 3D`).
- **`GUARD_LIMPIAS = 3`, `GUARD_RESPALDO = 250`, `GUARD_SEGUIDOS = 25`:** exige 3 aceptadas seguidas
  y 250 iteraciones desde el último respaldo (no múltiplos de `it`), y rebobina a los 25 rechazos
  consecutivos (la racha sana máxima observada en BSDS fue 18).
- **`--guard-amp` (`inf` por defecto):** mide $\|\partial\mathcal{L}/\partial x_0\| /
  \|\partial\mathcal{L}/\partial x_S\|$; apagada porque obliga a pedir gradiente en `noisy`
  (desactivando el ahorro de memoria o alargando el backward hasta $x_0$) y `‖g‖` avisa igual o antes.

### MODOS DE EJECUCIÓN

**100 % [Propio]** (`MODES` en `L74–78` y `prepara_backend` en `L96–108`). La misma receta con tres
puntos en el frente velocidad–reproducibilidad:

| Modo | `amp` (autocast) | `tf32` | `deterministic` | `cudnn.benchmark` | Uso |
|---|---|---|---|---|---|
| `rapido` | `torch.bfloat16` | `False` | `False` | `True` | **Default en 3D** ($16\text{–}21\times$ más rápido por vóxel que `referencia`; en 2D a $10^5$ dio $31.546$ vs $31.547\text{ dB}$). |
| `intermedio` | `None` (fp32) | `True` | `False` | `True` | Aísla el efecto de `bfloat16` frente a TF32 manteniendo `benchmark`. |
| `referencia` | `None` (fp32 IEEE) | `False` | `True` | `False` | **Default en 2D y en tests exactos:** repite `traza.npy` bit a bit y hace exacto `--checkpointing`. |

Detalle en `prepara_backend` (`L105–107`): PyTorch/cuDNN trae TF32 encendido de fábrica en Ampere+,
así que hay que fijar explícitamente `fp32_precision = "ieee"` tanto en `cudnn.conv` como en
`cuda.matmul`; si no, una corrida «fp32» sigue truncando mantisas a 10 bits.

### OPTIMIZADOR

- **Un solo grupo de Adam con `LR = 4e-4` y `BETAS = (0.9, 0.999)` [TDV original, sec. 5.1]:** poner
  un `lr` menor separado para `T` y `lmbda`, un piso `t_min > 0` o un warmup lineal desde cero se
  probaron y descartaron (crearon modos de fallo nuevos o no redujeron la tasa de eventos; Regla 1).
- **Calendario:** en `train.py` usa `MultiStepLR` partiendo a la mitad cada `25_000` iteraciones
  (`25k/50k/75k/100k`, como el paper; tras la `50_000` en 2D sólo sumó $+0.030\text{ dB}$ en $18.8\text{ h}$).
  En `train3d.py` no se usa `MultiStepLR`: el `lr` se calcula como función pura de la iteración y lo
  gobierna la meseta (`CALENDARIO DEL LR`).

---

## train3d.py

`train3d.py` (`L1–2001`, **100 % [Propio]** apoyado en la receta base de `train.py`) está escrito
sin clases auxiliares: cada función aparece definida antes de quien la invoca, así que se puede leer
**desde `main()` (`L1933`) hacia arriba** o **de arriba abajo siguiendo sus cuatro grandes tramos**:

| Líneas | Tramo en `train3d.py` | Qué contiene |
|---|---|---|
| `L57–184` | **Constantes por tema** | `RECETA 3D`, `MEMORIA`, `DISYUNTOR EN 3D`, `RE-ENTRENAR`, `CONTROL EN CALIENTE`, `DATOS`, `EVALUACIÓN QSM`, `VALIDACIÓN`, `MESETA`, `REANUDACIÓN` (`LIBRES`, `CALENDARIO`), `TRAZA`. |
| `L186–886` | **Piezas puras y estado** | `vnet_config3d` (`L188`), modelo y partición de VRAM (`L201–256`), `lr_en`, `paso_meseta` y `paso_rampa` (`L261–333`), `aplica_control` (`L360`), escritura atómica y `aparta` (`L398–453`), envoltorios QSM (`evalua_qsm`, `evalua_targets`, `L458–639`), `sonda_vram` (`L644`), CLI `opciones` (`L728`) y los namespaces `corrida_nueva` / `corrida_desde_estado` (`L825–885`). |
| `L888–1312` | **Pasos de armado de `main`** | `completa_receta` (`L890`), `revisa_banderas` (`L920`), `elige_micro_lote` (`L975`), `lee_estado` (`L1010`), `arma_modelo` (`L1056`), `carga_adam` (`L1078`), `lotes_por_epoca` y `arma_entrenamiento` (`L1102–1174`), `arma_validacion` (`L1177`), `prepara_salida` (`L1193`), `imprime_arranque` (`L1215`), `abre_seguimiento` (`L1291`), `restaura_generadores` (`L1306`). |
| `L1314–2001` | **El bucle, validación y cierre** | `gradiente_del_lote` (`L1316`), `responde_trabada` y `sondea` (`L1410–1450`), `aplica_disyuntor` (`L1453`), `registra_progreso` (`L1499`), `valida_denoising` / `valida_niveles` / `valida_ganancias` / `valida_sim2` / `aplica_meseta` / `valida_qsm` / `aplica_rampa` / `valida` (`L1518–1753`), `guarda_estado` (`L1756`), `lr_vigente` y `lee_control` (`L1772–1831`), `entrena` (`L1834`), `cierra` (`L1891`) y `main` (`L1933`). |

### BUCLE

El diseño separa toda la corrida en dos `SimpleNamespace`:
- **`piezas` (`L1980`):** todo lo que se arma una sola vez en `main()` (modelo, optimizador,
  datasets, iterador de lotes, sujetos COSMOS y Sim2 en CPU, conexión a W&B).
- **`corrida` (`corrida_nueva`, `L825`):** todo lo mutable que evoluciona iteración a iteración y
  viaja serializado dentro de `estado-<it>.pth`.

**Orden delicado al final de `main()` (`L1987–1993`):**
1. Primero `piezas.lotes = iter(loader)`: arranca los procesos worker de `DataLoader` (que consumen
   una semilla del RNG global de PyTorch).
2. Recién después `abre_seguimiento(...)`: así los workers **no se forkean con los hilos internos de
   `wandb` ya vivos** (evita cuelgues de multiprocessing).
3. Por último `restaura_generadores(estado)` si hay `--reanudar`: restaura `rng_cpu` y `rng_cuda`
   exactamente al punto posterior a `iter(loader)`, logrando reanudación bit a bit.

**Qué hace cada iteración `it` en `entrena(piezas, corrida, t0)` (`L1834–1888`):**
1. `lee_control` (`L1839`): hace un único `stat()` sobre `<out>/control.json` y sólo lo parsea si
   cambió su `mtime_ns`.
2. Fija `grupo["lr"] = lr_vigente(...)` (`L1842`): calendario + meseta $\times$ rampa $\times$
   `control.json`.
3. `gradiente_del_lote` (`L1845`): corta el lote con `torch.split` en `piezas.tamanos`, sortea ruido
   (y ganancia/máscara de borde si corresponden), corre forward+backward micro-lote por micro-lote
   ponderando por `1 / veces` y mide `g_micro` tras el primer backward.
4. `clip_grad_norm_` mide `gnorm` sin recortar (`args.clip = inf`). Si `corrida.sondeo > 0` (tras un
   destrabado), `sondea` registra `gnorm` sin dar paso; si no, `rechaza_lote` evalúa el disyuntor.
5. Escribe las columnas `0..4` de `traza` antes del paso, ejecuta `opt.step()` si no fue rechazado,
   llama siempre a `model.project_()`, ejecuta `aplica_disyuntor` y completa las columnas `5..13`.
6. Cada `LOG_CADA = 25` imprime progreso y manda a W&B; cada `EVAL_CADA = 500` (y en la última)
   ejecuta `valida`; cada `GUARDAR_CADA = 500` (después de validar, o al cortar) escribe
   `estado-<it>.pth`.
7. **Único `break` del bucle (`L1887`):** `if corrida.corte: break` (cortado por la meseta). No
   corta por `NaN`, rechazos, fallos de W&B ni fallos del ADMM (`valida_denoising` sí propagaría un
   OOM propio si ni $128^3$ entrara en memoria).

### RECETA 3D

`completa_receta` (`L890–918`) combina las constantes heredadas de `train.py` con las reglas 3D:

- **Regla de raíz cuadrada de Adam al cambiar `--lote` (`L902–906`):** con $\kappa = \text{lote} / 32$
  (Malladi et al., NeurIPS 2022, def. 5.2), escala $\text{lr} = 4\cdot 10^{-4}\sqrt{\kappa}$ y
  $1 - \beta_i \mapsto \kappa(1 - \beta_i)$ ($\varepsilon$ no se toca porque sólo actúa donde
  $v \sim 10^{-16}$). Mantiene la misma SDE límite de Adam (con lote 48: $\text{lr} \approx
  4.90\cdot 10^{-4}$, $\beta_1 = 0.85$, $\beta_2 = 0.9985$; con lote 32 recupera `LR` y `BETAS`
  exactos).
- **`T` y `λ` iniciales atados a $\delta = \text{lr}/\sqrt{1-\beta_2}$ (`L909–913`):**
  `t_init = 8 * delta` y `lambda_init = 0.1 * (delta / DELTA_ADAM)`. Como la regla de raíz cuadrada
  deja $\delta$ invariante ($\sqrt{\kappa}/\sqrt{\kappa} = 1$), al escalar `--lote` quedan en `T_INIT`
  (`0.1012`) y `0.1`; si se cambia `--lr` a mano, acompañan proporcionalmente el paso máximo de Adam.
- **Lo propio del 3D frente a `train.py` (`L60–68`):**
  - **`PATCH_SIZE = 48`:** óptimo de costo por vóxel medido en `rapido` en la RTX 5070 Ti ($2.26\,\mu\text{s}$
    a $48^3\times 4$, contra $2.77$ a $32^3\times 4$ y $2.36$ a $64^3\times 1$; $64^3\times 2$ no
    cabe en 16 GB).
  - **`LOTE = 32`:** mismo tamaño de lote del paper ($32 \times 48^3 = 3.54\text{ M}$ vóxeles,
    $4.26\times$ los valores de $32 \times 93^2 \times 3$ en 2D).
  - **`EVAL_CADA = GUARDAR_CADA = 500`:** 2 épocas exactas de 250 iteraciones con `lista_train_8000.txt`
    y lote 32 (con lote 48 una época son 166 iteraciones y se pasa `--eval-every 498 --guardar-cada 498`,
    3 épocas). Validar y guardar estado juntos permite abrir ramas desde cualquier evaluación.
  - **`--mode rapido` (`bfloat16`) por defecto:** en 3D `referencia` cuesta $\sim 21\times$ por vóxel
    ($47.9$ vs $2.26\,\mu\text{s}$). En la 5070 Ti con micro-lote 2–3 rinde $\sim 9\text{ s/it}$ sin
    contar las evaluaciones QSM. Un `estado-<it>.pth` ocupa $\sim 47\text{–}51\text{ MB}$ (pesos +
    Adam triplicados entre corrida, respaldo y validado, más `best.pth`, `best_qsm.pth` y `traza`).

### MEMORIA

`vram_predicha` (`L201–211`) estima el pico de `max_memory_allocated` del entrenamiento (sin QSM):
$$\text{VRAM (GiB)} = \text{FIJA} + n \cdot P^3 \cdot \text{por\_vóxel}(\text{modo}, \text{ckpt}, S) \cdot \frac{\text{features}}{32},$$
ajustado sobre la RTX 5070 Ti (`FIJA = 0.61`):
- **Sin `--checkpointing`:** `3.19e-5` GiB/vóxel en `rapido` y `7.0e-5` en `intermedio`/`referencia`
  (escala linealmente con `--pasos / 10`).
- **Con `--checkpointing` (`L209–210`):** `3.4e-6` en `rapido` y `5.6e-6` en `referencia`, **más
  `POR_VOXEL[modo, False] / STEPS`** cuando `--guard-amp` es `inf` (porque el paso $s=1$ no lleva
  `requires_grad` en $x_0$ y guarda sus activaciones; ver `ddr/model.py` arriba). Reduce la VRAM
  $\sim 5\times$ ($\sim 9\times$ con `--guard-amp`).
- **`MARGEN = 0.10` (`L82`, supuesto) y `elige_micro_lote` (`L975–1007`):** el presupuesto es
  `min(--vram-gb, total_tarjeta)` (`VRAM_GB = 96.0` por defecto, pensado para la RTX PRO 6000
  Blackwell). Si `--vram-gb` es menor que la tarjeta, fija `set_per_process_memory_fraction` para
  preferir un OOM propio antes que invadir memoria ajena. En 15.45 GiB (5070 Ti) elige micro-lote 3
  ($11.19\text{ GiB}$ predichos vs $11.47$ medidos); en 96 GiB elige 16 ($57.1\text{ GiB}$).
- **`--sonda-vram` (`sonda_vram`, `L644–721`):** mide empíricamente en la tarjeta real todos los
  candidatos de `tamanos_utiles(--lote)` corriendo `SONDA_ITERACIONES = 4` iteraciones compiladas
  (descarta la primera que compila, `SONDA_DESCARTADAS = 1`), sube `recompile_limit` de Dynamo y
  escribe `sonda-vram.json` con GiB medidos y `s_por_parche`. No corre la evaluación QSM (que en
  COSMOS $160^3$ pide $5.19\text{ GiB}$ en `rapido`; si diera OOM, `evalua_qsm` lo atrapa sin matar
  el entrenamiento). Con `--features 48` la parte fija sube cuadráticamente ($\sim 0.4\text{ GiB}$
  extra no modelados), por lo que conviene correr siempre `--sonda-vram` en una tarjeta nueva.

### CALENDARIO DEL LR

`lr_en` (`L261–264`) y `lr_vigente` (`L1772–1777`). A diferencia de `train.py` (donde el `lr` vive
dentro del estado de `MultiStepLR`), en `train3d.py` el optimizador no tiene scheduler y el `lr` se
recalcula **desde cero al inicio de cada iteración**:
$$\text{lr\_vigente}(\text{it}) = \text{lr} \cdot \text{bajada}^{\#\{h \in \text{hitos} + \text{meseta.hitos} \,:\, h \le \text{it}-1\}} \cdot \text{rampa.factor} \cdot \text{control.lr\_factor}.$$
Con esto, ni un rebobinado ni una reanudación arrastran jamás un `lr` viejo en `opt.param_groups`, y
una rama puede cambiar libremente las banderas de `CALENDARIO`. `--hitos` viene vacío por defecto:
toda bajada automática proviene de la meseta, de `responde_trabada` o de `lr_mitad` en `control.json`.

### MICRO-LOTES

`particion` (`L214–219`) y `tamanos_utiles` (`L222–224`). El micro-lote no necesita dividir a
`--lote`: `particion(lote, micro)` divide el lote en `ceil(lote / micro)` trozos casi iguales
(`particion(32, 12) -> [11, 11, 10]`), y `micro_lote_auto` elige sólo entre `tamanos_utiles` (para
32: `[1, 2, 3, 4, 5, 6, 7, 8, 11, 16, 32]`), porque pedir 12 haría las mismas 3 pasadas que 11
gastando más pico de VRAM.

En `gradiente_del_lote` (`L1326–1368`), cada trozo de tamaño $n_i$ divide su pérdida por
`veces = lote / len(trozo)`, promediando exactamente cada parche con peso $1/\text{lote}$ aunque los
trozos sean desiguales (`test_un_lote_en_trozos_desiguales_es_el_mismo_lote`). Como dos tamaños de
trozo distintos compilan dos grafos de `R.grad` (`dynamic=False`), `arma_modelo` (`L1074`) sube
`torch._dynamo.config.recompile_limit` a 16.

### SOBREAJUSTE

`--sobreajuste` (`L924–926`, `L1162–1163`, `L1843–1844`) es la prueba rápida de sanidad del grafo:
fija un único lote de `--lote` parches en `arma_entrenamiento` y resetea `noise_gen` a la misma
semilla en cada iteración. Apaga las cotas del disyuntor (`guard = guard_abs = inf`), las épocas y la
meseta: si el disyuntor rechazara ese lote fijo, la iteración siguiente recibiría exactamente el
mismo lote y ruido y quedaría en un lazo infinito (sigue activo el rechazo de `NaN`/`Inf`). Registra
`psnr_lote` en `history.json`.

### MESETA

`paso_meseta` (`L272–301`) y `aplica_meseta` (`L1643–1673`). Como el PSNR no distingue buenos de
malos priores PnP, el calendario de `lr` lo gobierna la evaluación QSM en COSMOS:
- Mira **`nrmse_min_pct`** (el menor NRMSE alcanzado a lo largo de la trayectoria del ADMM, al mejor
  `target_std`), no el NRMSE final, que cuando el ADMM semiconverge salta decenas de puntos de una
  evaluación a otra mientras el mínimo varía $< 1\text{ pp}$.
- **Doble condición con PSNR (`--meseta-psnr`, `True` por defecto, `L284–297`):** para bajar el `lr`
  (`×LR_BAJADA = 0.5`), exige `MESETA = 2` evaluaciones QSM seguidas sin récord de `nrmse_min_pct`
  **y a la vez** `2` sin récord del PSNR cerebral que elige `best.pth` (sin esta guarda, una meseta
  temprana del NRMSE partió el `lr` 4 veces mientras el PSNR seguía subiendo $+1.5\text{ dB}$).
- **Sin umbral mínimo de mejora:** simulaciones Monte Carlo mostraron que exigir una mejora de $1\sigma$
  triplica las bajadas falsas.
- **`--meseta-desde` (`L1714`):** ignora evaluaciones tempranas para la meseta (donde una red casi
  sin entrenar suele tener accidentalmente un mínimo inicial aceptable que bloquearía futuros récords),
  aunque `best_qsm.pth` sí mira toda la corrida.
- **Gracia y corte (`L290, L298–301`):** mientras sube la rampa de `--pesos` o hasta `gracia_hasta`
  de `control.json`, las evaluaciones sin récord no suman paciencia (pero un récord sí actualiza el
  mejor). Agotadas `MESETA_MITADES = 5` bajadas (sumando meseta, `TRABADA` y `lr_mitad`), la
  siguiente meseta marca `corrida.corte = it`, guarda estado y corta limpiamente el bucle dejando
  `corte` documentado en `estado.json` (censura explícita para no distorsionar análisis de trazas).

### REANUDACIÓN

`lee_estado` (`L1010–1053`), `corrida_desde_estado` (`L872–885`) y `guarda_estado` (`L1756–1769`).
Cada `estado-<it>.pth` es **autónomo**: contiene pesos, Adam, `CUENTAS` y `NUEVAS_DE_LA_CORRIDA` del
disyuntor/sondeo/rampa/control, `traza[:it]`, `history`, `qsm_hist`, copias completas de `best.pth`
y `best_qsm.pth`, y los estados de los tres generadores (`noise_gen`, `rng_cpu`, `rng_cuda`). Por eso
se puede abrir una rama (`--reanudar` apuntando a otro `--out`) aun mientras el tronco sigue corriendo.

- **Contrato de banderas (`L1018–1032`):** en el mismo `--out` sólo pueden cambiar las banderas de
  `LIBRES` (iteraciones, cadencias, memoria/micro-lote, seguimiento, evaluación QSM y umbrales del
  disyuntor); en una rama (otro `--out`) también `CALENDARIO`. Cualquier cambio de receta (lote,
  `--ciego`, `--fraccion-borde`, `--aug-ganancia`, `lr`, `betas`) es rechazado antes de arrancar.
  `ANTES_DE_LA_BANDERA` y `RETIRADAS` mantienen compatibilidad con estados viejos, pero un estado sin
  `mascara_cerebro=True` se rechaza.
- **Cambio de tarjeta / micro-lote (`L1042–1052`):** si cambia `micro_lote` (p. ej. pasar de 16 GB a
  96 GB), `lee_estado` avisa qué deja de ser bit a bit: cambia el orden de suma en float32 y, con
  `--ciego`, también el sorteo de ruido porque `add_noise_ciego` sortea `sigmas` micro-lote por
  micro-lote (en `--sigma` fijo con $48^3$ múltiplo de 16 el ruido coincide). En el mismo hardware y
  modo `referencia`/`cpu`, reanudar es idéntico bit a bit (`test_reanudar_da_la_misma_corrida_bit_a_bit`).

### DIRECTORIO DE SALIDA

`prepara_salida` (`L1193–1212`) y `aparta` (`L412–430`) reconcilian `--out` con el estado elegido al
arrancar:
- Borra `estado.json` (mientras una corrida entrena o si murió por señal externa, `estado.json` **no
  existe**).
- Reescribe `config.json` (con el `micro_lote` efectivo resuelto y `commit` de `git`), `history.json`,
  `qsm.jsonl` y `traza.npy` truncados exactamente hasta `it0`.
- Si en `--out` había un `last.pth`, `best.pth` o `best_qsm.pth` posterior (de un tramo abortado o
  descartado), **no lo borra**: `aparta` lo renombra a `<nombre>-descartada-<it>.pth` y repone el
  vigente desde el estado. Todas las escrituras de `.npy` y `.pth` pasan por archivo `.tmp` +
  `replace` atómico (`guarda_traza`, `guarda_pth`, `L398–409`).

### TRAZA

`traza.npy` (`float64`, `COLUMNAS = 14`, `L178–184`, `L1860–1870`), una fila por iteración. Las
columnas `0..9` coinciden en posición y significado con las de `train.py`:

| Col. | Clave W&B (`seguimiento.COLUMNAS_TRAZA`) | Qué registra y cuándo se mide |
|---:|---|---|
| `0` | `train/loss` | Pérdida media del lote (antes de `opt.step()`). |
| `1`, `2` | `train/T`, `train/dT` | Valor de `T` que produjo esa pérdida y $\partial\mathcal{L}/\partial T$. |
| `3`, `4` | `train/lambda`, `train/dlambda` | Valor de `lmbda` y $\partial\mathcal{L}/\partial\lambda$. |
| `5` | `train/grad_norm` | Norma global `‖g‖` del lote completo sin recortar. |
| `6` | `train/grad_mediana` | Mediana móvil de la ventana del disyuntor contra la que se comparó. |
| `7` | `train/amp` | Amplificación adjunta $\|p_0\|/\|p_S\|$ (`NaN` si `--guard-amp` es `inf`). |
| `8` | *(acumulada en `train/rechazos`)* | `1` si no hubo `opt.step()` (rechazo o iteración de `sondeo`), `0` si dio paso. |
| `9` | *(acumulada en `train/rebobinados`)* | `1` si en esa iteración se rebobinó al respaldo. |
| `10` | `train/grad_norm_micro` | `‖g‖` tras el primer micro-lote multiplicada por `veces` (con la col. `5` estima offline el *gradient noise scale* de McCandlish et al., 2018; si `micro_lote == lote`, iguala a la `5`). |
| `11` | `train/lr` | `lr_vigente` efectivamente usado en esa iteración. |
| `12` | `train/iteracion_efectiva` | `it - corrida.descartadas` (iteraciones netas descontando tramos rebobinados). |
| `13` | `train/sigma_medio` | `--sigma`, o la media de los $\sigma$ sorteados en el lote con `--ciego`. |

### DISYUNTOR EN 3D

`aplica_disyuntor` (`L1453–1496`) reutiliza `rechaza_lote`, `respalda` y `rebobina` de `train.py`,
pero cambia tres parámetros para 3D (`L88–90`, `L914`):
1. **`GUARD_3D = 10.0` (en vez de `5.0`):** en 3D con ruido ciego aparecen escalones benignos de
   `5–12×` la mediana con pérdida sana (con `5.0` rebobinaba cada ~93 iteraciones; con `10.0` los
   lotes sanos pasan y los estallidos reales saltan $> 1\,000\times$).
2. **Sin cota absoluta (`args.guard_abs = inf`, fijo en `completa_receta`):** en las primeras 100
   iteraciones en 3D la red produce picos transitorios de $10^4\text{–}4.8\cdot 10^7$ que se
   acomodan solos; rechazarlos congelaba los pesos y rebobinaba en bucle a la iteración 3. En el
   arranque 3D sólo se rechaza lo no finito (`NaN`/`Inf`).
3. **`GUARD_RESPALDO_3D = 50`, y sólo cuando el detector relativo ya está armado (`L1462–1468`):** el
   primer respaldo se toma a las `GUARD_LIMPIAS = 3` aceptadas; después, sólo se refresca cada 50
   iteraciones si la ventana ya tiene las 100 muestras y el disyuntor está encendido (evita pisar el
   respaldo con pesos rotos si el disyuntor se apagó o la ventana está vacía).

### CORRIDA TRABADA

**100 % [Propio]** (`responde_trabada` en `L1410–1429` y `sondea` en `L1432–1450`).
Una corrida queda **`TRABADA`** cuando sufre **dos rebobinados seguidos al mismo respaldo**
(`corrida.it_rebobinado > corrida.it_respaldo`, `L1476`) sin haber logrado refrescarlo en el medio.

**Por qué ocurre:** el respaldo rodante de 50 iteraciones sólo mira que `‖g‖` no haya superado `10×`
la mediana; si `‖g‖` subió gradualmente con pasos aceptados (p. ej. de 100 a 310 mientras la ventana
vieja tenía mediana 32), el respaldo se guarda ya al borde de la inestabilidad con una ventana de
pesos anteriores, y al rebobinar allí todo lote nuevo vuelve a dar $> 10\times$.

**Qué hace automáticamente `train3d.py` (`--trabada responde`, activo por defecto):**
1. **Vuelve a `corrida.validado` (`L1413–1418`):** el respaldo tomado en la **última validación de
   denoising sana** (`valida_denoising`, `L1554`: aquella con $\text{PSNR} \ge \text{best\_psnr} -
   \text{TOLERANCIA\_PSNR}$, `0.3 dB`), certificado por PSNR real y no sólo por `‖g‖`.
2. **Parte el `lr` (`mitad_extra`, `L1422`):** agrega un hito más a `corrida.meseta["hitos"]`
   (consume una de las `MESETA_MITADES = 5`; si se sigue trabando, agota las mitades y corta por
   meseta).
3. **Sondea `SONDEO = 20` lotes sin paso de Adam (`L1424`, `sondea` en `L1432`):** mide `‖g‖` en los
   pesos restaurados y rellena `corrida.escala` con esas 20 normas frescas, calibrando la mediana al
   estado real al que volvió (en `traza.npy` esas 20 filas llevan col. `8 = 1` y col. `9 = 0`, pero
   **no** incrementan `corrida.rechazos`).
- *Alternativa descartada:* detectar deriva de la pérdida: en la falla real la razón de medianas de
  pérdida llegó a `1.12`, menor que el `1.15` de corridas sanas.

### RE-ENTRENAR

`--pesos <archivo.pth>` (`L1062–1065`, `carga_adam` en `L1078–1099`, `paso_rampa` en `L311–333`,
`aplica_rampa` en `L1718–1732`) arranca una corrida nueva en `it = 0` sobre pesos ya entrenados con
otra receta (no confundir con `--reanudar`, que continúa la misma corrida):
1. **Recupera momentos de Adam (`carga_adam`):** si el `.pth` trae `"optimizer"` y todas las formas
   coinciden (`estado-<it>.pth` o `best.pth`; `best_qsm.pth` no guarda `optimizer`), carga `m` y `v`
   conservando las `betas` nuevas (con Adam frío en cero, los primeros $\sim 1/(1-\beta_2) = 1\,000$
   pasos tienen $|m/\sqrt{v}| \approx 1$ en todas las direcciones y sacan a una red ya convergida de
   su cuenca).
2. **Rampa del `lr` (`RAMPA_INICIO = 0.1`):** empieza en $\text{lr}/10$ y duplica el factor (`0.1 ->
   0.2 -> 0.4 -> 0.8 -> 1.0`) tras cada validación sana (`rebobinados == 0`, fracción de rechazos
   $\le \text{RAMPA\_RECHAZOS} = 0.05$ y $\text{PSNR} \ge \text{best\_psnr} - 0.3\text{ dB}$). Si en
   `RAMPA_VALIDACIONES = 10` no llegó a `1.0`, se apaga dejando el factor donde quedó. Mientras la
   rampa está activa, la meseta queda en gracia. (No contradice haber descartado el warmup desde
   cero: desde pesos aleatorios no bajó la tasa de eventos; sobre pesos convergidos evita el salto
   inicial de $-0.57\text{ dB}$ observado sin rampa).

### CONTROL EN CALIENTE

`aplica_control` (`L360–388`) y `lee_control` (`L1780–1831`). Permite ajustar una corrida viva
escribiendo `<out>/control.json` sin detener el proceso:
- `lr_factor` (`> 0`, absoluto: escribir `0.5` dos veces mantiene `0.5`).
- `lr_mitad` (`true`, **consumible**: agrega un hito en `it - 1` que gasta una mitad de la meseta y
  reescribe atómicamente `control.json` quitando la clave para no aplicarla dos veces).
- `disyuntor` (`bool`: en `false` sólo rechaza `NaN`/`Inf` y congela el refresco del respaldo).
- `guard` (`> 1` o `null` para volver a `--guard`).
- `gracia_hasta` (entero $\ge 0$: silencia la meseta y la alerta de caída de 3 dB hasta esa iteración).
Un JSON inválido o clave desconocida nunca corta la corrida: imprime `AVISO: control.json: ...`
(que despierta a `vigila_corrida.py`) y sigue entrenando.

### RUIDO CIEGO Y AUMENTOS

En `completa_receta` (`L915–917`) y `gradiente_del_lote` (`L1333–1350`):
- **Convención de SNR:** $\text{SNR} = \text{pico}/\sigma$ con pico $= 1.0$ (el percentil 99.5 de
  cada volumen T1 completo; $\sigma = 25/255$ equivale a $\text{SNR } 10.2$, y $\sigma = 5.1/255$ a
  $\text{SNR } 50$). Una red 3D entrenada a $\sigma$ fijo se especializa en ese nivel de ruido y
  falla fuera de él incluso aplicando el reescalado del paper.
- **`--ciego` (`CIEGO_MIN, CIEGO_MAX = 0.81, 42.0` en escala `0..255`):** sortea un $\sigma$ por
  parche con distribución **log-uniforme** (igual peso por octava de SNR), cubriendo desde imágenes
  casi limpias hasta el nivel de artefactos de la primera iteración del ADMM ($\chi_0$).
- **`--aug-ganancia G` (`L1344–1350`, sólo permitida con `--ciego`):** multiplica limpia y ruidosa de
  cada parche por $g \sim \text{logU}(1/G, G)$ (manteniendo fijo el SNR) y multiplica su pérdida por
  $1/g^2$ para medir el error en la escala original. Busca aplanar la sensibilidad a la escala
  $\alpha$ en QSM: en pruebas cortas con $G = 5$ hizo la red más tolerante a $\alpha$ en Sim2 sin
  perder su óptimo, a cambio de $+1.5\text{–}2.5\text{ pp}$ en el mejor punto de COSMOS. Con $\sigma$
  fijo se prohíbe (`revisa_banderas`, `L940`) porque allí $\alpha$ es el único grado de libertad que
  adapta el nivel de ruido visto por la red.

### MÁSCARA DE CEREBRO

Fija y obligatoria en 3D (`args.mascara_cerebro = True` en `completa_receta`, `L893`; verificada en
`arma_entrenamiento` `L1128` y `arma_validacion` `L1180` antes de escribir en `--out`).
Tanto al entrenar como al validar, la red ve **únicamente tejido cerebral** (máscaras
`deepbet ∩ HD-BET`), tal como en el ADMM donde recibe $M\cdot v$:
- Con parches interiores (`--fraccion-borde 0`), cada cubo $48^3$ está a $\ge 1$ vóxel hacia adentro
  del borde (cubre el $66\,\%$ del volumen cerebral y el $18.5\,\%$ de la corteza a $\le 6\text{ mm}$).
- **Por qué es obligatoria también en validación:** cuando se validaba sobre el recorte $128^3$ con
  cráneo y aire, una red que sólo había visto cerebro divergía afuera y propagaba el artefacto hacia
  adentro ($7.6\text{ dB}$ medidos en el cerebro frente a $41.1\text{ dB}$ enmascarando la entrada),
  arruinando la elección de `best.pth` y la meseta.

### CUBOS DE BORDE

`--fraccion-borde [F]` (`FRACCION_BORDE = 0.3` si se pasa sin número; `ddr/data3d.py:116–163`,
`train3d.py:1330–1364`). Enseña a la red la discontinuidad real del borde de la máscara del ADMM:
- La fracción `F` de los parches se toma de cubos que cruzan el borde de la máscara cerebral,
  erosionada al azar entre `0` y `EROSION_BORDE = 5` vóxeles (en QSM la máscara útil es más ajustada
  que el borde anatómico) y filtrada para tener entre `5 %` y `25 %` de vóxeles afuera y soporte
  conexo (`cubo_de_borde_valido`).
- El dataset entrega 2 canales `[M·(limpia - c), M]` (con `c = valor_del_borde`); `gradiente_del_lote`
  agrega el ruido y recién **después** multiplica `noisy * mascara` (`L1352`, ceros exactos afuera,
  igual que $M\cdot(\alpha\chi)$ en el ADMM) y evalúa la pérdida cuadrática sólo dentro de `M`
  (`L1363`, `test_con_cubos_de_borde_el_ruido_y_la_perdida_van_en_m`).
- Con `--fraccion-borde 0` no agrega el segundo canal y preserva bit a bit el sorteo clásico. Además,
  a $64^3$ es imprescindible: ~21 % de los cerebros no alojan ningún cubo interior de $66^3$, pero
  con cubos de borde todos los volúmenes entran al sorteo de épocas.

### EVALUACIÓN Y ARCHIVOS DE SALIDA

`valida_denoising` (`L1518–1574`), `valida_niveles` (`L1577`) y `valida_ganancias` (`L1602`) llaman a
`evaluate_denoising3d` (`evaluate.py:66–127`) sobre los 12 recortes $128^3$ de `lista_eval.txt` con
semilla fija `SEMILLA_VAL + i` (`1234 + i`):
- **Centrado en el borde (`evaluate.py:87–90`):** antes de anular el exterior de la máscara `M`, resta
  `c = valor_del_borde` ($\approx 0.18$ en T1), pasa `(noisy - c) * M` por la red y suma `c` a la
  salida. Sin restar `c`, el escalón artificial a cero en el borde del cerebro T1 valía $1.7\,\text{std}$
  (contra $0.4\text{–}0.6\,\text{std}$ en mapas $\chi$ de QSM); centrado baja a $0.48\,\text{std}$, y
  en el interior no cambia nada porque `K1` tiene media cero.
- Calcula PSNR y NRMSE (`100·‖x̂ - x‖/‖x‖`) en `float64` exclusivamente dentro de `M`.
- **Diferencia entre `best.pth`, `best_qsm.pth` y `estado-<it>.pth`:** `best.pth` (mejor PSNR) lleva
  `optimizer`; `best_qsm.pth` (menor `nrmse_min_pct` en COSMOS) **no** lleva `optimizer` (~4.7 MB,
  listo para inferencia QSM) y guarda `target_std`, `nrmse_min_pct`, `iter_min`, `nrmse_final_pct`,
  `iteraciones` y `motivo`; para reanudar siempre se usa `estado-<it>.pth`. En `estado.json`, ojo al
  leer: `qsm_nrmse_mejor_pct` resume el menor NRMSE *final*, mientras que `best_qsm.nrmse_min_pct` es
  el menor NRMSE *mínimo*.

### SEGUIMIENTO

`abre_seguimiento` (`L1291`), `registra_progreso` (`L1499`) y `ddr/seguimiento.py` (`L1–346`). W&B es
sólo un espejo de lo escrito en `--out`:
- En `train3d.py` el default de `--seguimiento` es `"online"`, y `revisa_banderas` (`L970`) verifica
  `falta_para_online()` antes de cargar datos para fallar rápido en un segundo si falta `wandb` o
  credencial (`--seguimiento auto` cae a `offline`; `--seguimiento no` ni siquiera importa `wandb`).
- Cinco alertas automáticas (`alerta`, `L1387`): cada rebobinado, `TRABADA`, PSNR menor que la
  ruidosa de entrada, caída $\ge \text{CAIDA\_PSNR} = 3.0\text{ dB}$ bajo `best_psnr` (fuera de
  `gracia_hasta`) y `iter_min == 0` en COSMOS (el ADMM no mejoró $\chi_0$).

### EVALUACIÓN QSM

`evalua_qsm` (`L516`), `evalua_targets` (`L545`), `valida_qsm` (`L1676`) y `valida_sim2` (`L1622`).
Evalúa la red 3D completa como paso proximal (`k = 1`, `denoiser_3d`) dentro de `admm_wtdv` en dos
sujetos simulados:
1. **COSMOS (`datasets/qsm_cosmos`, $160^3$, obligatorio con meseta):** crimen inverso ($\varphi =
   D * \chi_{\text{COSMOS}} + \text{ruido}$ SNR 100), con máscara `QSM_MASCARA_COSMOS = "desafio"`
   (`msk.mat`, soporte exacto de $\chi_{\text{COSMOS}}$). Decide `best_qsm.pth` y la meseta.
2. **Sim2 (`datasets/qsm_sim2_me`, opcional):** sujeto del QSM Challenge 2.0 rehecho desde los ecos
   con ajuste multi-eco de FANSI (trae desajuste físico real de modelo y bordes). Sólo se registra en
   `qsm_sim2.jsonl` y W&B; no elige checkpoints ni mueve el `lr`.

Decisiones y constantes vigentes (`L124–142`):
- **Barrido de `target_std` por sujeto:** como la red no es equivariante a escala y el $\alpha$
  óptimo sube a medida que avanza el entrenamiento, cada validación corre varios targets y toma el de
  menor `nrmse_min_pct`: en COSMOS `QSM_TARGETS_COSMOS = (0.0175, 0.042, 0.11)` con
  `QSM_MU_COSMOS = 0.008` (o `QSM_MU_NOLINEAL_COSMOS = 4.342e-4 * 1.318` si `--qsm-datos-modelo
  nolineal`); en Sim2 `QSM_TARGETS_SIM2 = (0.058, 0.092)` con `QSM_MU_SIM2 = 0.0232` (o
  `QSM_MU_NOLINEAL_SIM2 = 0.001309`). En Sim2 existe una cresta diagonal donde $\alpha$ y $\mu$ suben
  juntos: entre $\mu = 0.0164$ y $0.0328$ el mejor NRMSE al barrer $\alpha$ varía apenas $0.36\text{ pp}$,
  por lo que fijar $\mu$ por sujeto y barrer `target_std` alcanza. Re-entrenar la red con cambios de
  receta no estabilizó $(\alpha, \mu)$ entre sujetos.
- **Parada con referencia (`QSM_MAX_ITER = 100`, `tol = -inf`, `subidas_para_cortar = QSM_SUBIDAS = 2`):**
  los umbrales `TOL`/`CORTE` del script 2D no cortan en 3D. En su lugar, `evalua_qsm` frena en cuanto
  el NRMSE contra `chi_gt` sube **2 iteraciones seguidas** (`motivo = "empeora"`, en 25 de 26
  trayectorias captura el mínimo global con sólo 1–2 pasos extra; en COSMOS cae cerca de $t \approx
  40$ y en Sim2 cerca de $t \approx 70\text{–}80$) y devuelve el mapa $\chi$ del mínimo visto. Sirve
  **sólo para comparar checkpoints durante el entrenamiento** porque mira `chi_gt`; antes de usar un
  checkpoint afuera conviene revisar en `qsm.jsonl` si tras el mínimo se queda plano o diverge.
- **Aislamiento total:** corre bajo `torch.no_grad()`, sin tocar generadores de PyTorch ni de NumPy, y
  envuelta en `try/except Exception` + `torch.cuda.empty_cache()` (`L535–542`): ni un `NaN` ni un OOM
  en QSM pueden alterar un bit ni abortar el entrenamiento (`test_la_evaluacion_qsm_no_toca_el_entrenamiento`).
  En la 5070 Ti (`rapido`), evaluar 3 targets en COSMOS + 2 en Sim2 cuesta ~8 min cada 500 iteraciones
  (~11 % del tiempo total).

### ESTABILIDAD

Se retiró del bucle de `train3d.py` (`"estabilidad_lado"` figura en `RETIRADAS`, `L170`, para poder
reanudar estados antiguos): medir $(T/S)\cdot\lambda_{\max}(\nabla^2 R)$ costaba ~62 s y ~9 GB extra
por validación y **no predice si el ADMM converge**. La función se conserva en `ddr/qsm3d.py` para
diagnóstico offline (ver sección `ESTABILIDAD` abajo).

---

## ddr/qsm3d.py

`ddr/qsm3d.py` (`L1–601`) implementa el solver ADMM *plug-and-play* de QSM, las métricas estándar de
reconstrucción, el cálculo espectral de estabilidad y las láminas ortogonales.

**Mapa rápido del archivo:**
- `L45–94`: constantes del protocolo de `../tdv` (`L45–59`), del término no lineal FANSI (`L60–72`),
  del skull-stripping del autor (`L73–79`), de `estabilidad` (`L80–85`) y de láminas (`L86–94`).
- `L96–167`: `prepara_datos`, `carga_cosmos`, `carga_sim2` y `nrmse_pct`.
- `L169–235`: `hfen_pct`, `xsim` (ports de FANSI), `residuo_dato_pct`, `factor_cono` y `metricas_chi`.
- `L237–441`: pasos internos `_z2_nolineal`, `_prox_l1_complejo`, `_z2_l1`, el bucle principal
  `admm_wtdv` (`L282–430`) y el envoltorio `denoiser_3d` (`L433–441`).
- `L444–524`: `punto_qsm3d`, `_sin_tf32` y `estabilidad` por iteración de potencia con VJP exacta.
- `L526–601`: `cortes_centrales`, `lamina_qsm` y `lamina_denoising`.

### PROTOCOLO DEL AUTOR

**Origen:** estructura base de `../tdv/wTDV_QSM_torch_3d.py` (Milovic et al., 2022) **[Port `../tdv`]**,
generalizada aquí a $k$ denoisers arbitrarios (`k = 3` para la red 2D oficial pasada corte a corte en
los 3 ejes; `k = 1` para `VNet3D` sobre el volumen entero, **[Propio]**).

El problema variacional $\min_\chi \frac{1}{2}\|W(D\chi - \varphi)\|_2^2 + R(\chi)$ se separa con
$z_2 = D\chi$ (fidelidad, peso $\mu_2 = 1.0$) y $k$ copias $z_i = \chi$ (prior, peso $\mu/k$ cada una)
con variables duales escaladas $s_2, s_i$:

```text
1. x-update (en Fourier, L352–358):
   χ   = Re F⁻¹[ (μ₂ · D · F(z₂ − s₂) + (μ/k) · Σᵢ F(zᵢ − sᵢ)) / (μ₂ · D² + μ) ]

2. Calibración inicial en t = 0 (sólo con el dato, L360–367):
   χ₀  = M · χ,     α = target_std / std(χ[M])

3. Paso proximal PnP con máscara dura M en entrada y salida (L401–404):
   zᵢ  = M · Dᵢ(α · M · (χ + sᵢ)) / α,      sᵢ += χ − zᵢ

4. Paso del dato z₂ (lineal en L407–408; no lineal/L1 abajo) y su dual (L414):
   z₂  = (W² · φ + μ₂ · (Dχ + s₂)) / (W² + μ₂),      s₂ += Dχ − z₂
```

Puntos clave al auditar `admm_wtdv` (`L282–430`):
- **Dos máscaras distintas (`L105, L130–133`):** `datos["mascara"]` ($M$) es la máscara dura que usa
  el ADMM para fijar $\alpha$ y anular exterior en `z_i` (donde $W^2 = 0$ el TDV sin datos amplifica
  ruido); `datos["mascara_eval"]` ($M_e$, soporte de `chi_gt != 0` en COSMOS) es donde se miden
  NRMSE, HFEN y XSIM. En COSMOS con `mascara="desafio"`, ambas son `msk.mat`.
- **Equivalencia exacta $k=1 \leftrightarrow k=3$:** como cada copia pesa $\mu/k$, repetir tres veces
  el mismo denoiser ($k=3$) da el mismo iterado que $k=1$ salvo redondeo (`test_k1_es_k3_con_el_mismo_denoiser`).
- **La red se usa entera (`denoiser_3d`, `L433–441`):** ejecuta `modelo(x, x)[-1]` (los $S=10$ pasos
  con sus `T` y `lmbda` aprendidos adentro), haciendo `.clone()` porque `[-1]` es una vista del
  tensor `[S+1, ...]` que de otro modo retendría los $S$ estados intermedios en VRAM.
- **Criterios de parada (`L380–396`):**
  1. `TOL = 1.15` y `CORTE = 1.30` **[Port `../tdv`]**: el update relativo porcentual (`x_update`,
     calculado sin máscara como en el script original, `L370`) marca `converged = True` al bajar de
     `TOL` y corta si luego el paso previo supera `CORTE`. Dependen fuertemente de la red y quedan
     apagados (`tol = -inf`) en `train3d.py`.
  2. `subidas_para_cortar` **[Propio, `L380–386`]**: usado en `train3d.py` (`QSM_SUBIDAS = 2`,
     `motivo = "empeora"`), guarda `mejor_qsm` y lo devuelve al final (`L421`).
  3. Corte por `no_finito` **[Propio, `L392`]**: evita correr 100 iteraciones llenas de `NaN`.
- **Qué pasa fuera de simulación (*in vivo*, medido en el QSM Challenge 2016 y los 8 sujetos de Shi et
  al., 2022) y qué criterios sin GT se descartaron:**
  - *In vivo*, el ADMM-PnP **semiconverge** (el NRMSE contra COSMOS alcanza un mínimo intermedio y
    luego sube $2\text{–}69\text{ pp}$) y el par $(\alpha, \mu)$ óptimo de COSMOS simulado no se
    traslada ($118\text{–}146\,\%$ de NRMSE porque la relación $\mu/\alpha$ cambia $\sim 16\times$).
    Parar cuando `x_update < 1.5 %` (regla calibrada en el challenge 2016 y validada en los 8 sujetos
    de Shi) dejó las trayectorias a $\sim 1.1\text{ pp}$ de su mínimo.
  - **Criterios sin GT probados y descartados para elegir $\alpha$ o $\mu$:** escalar $\mu \propto
    1/\text{SNR}^2$ (en Sim2 con $\text{SNR}\times 10$ el $\mu$ óptimo no bajó $\times 100$ sino que
    quedó igual o subió: $\mu$ sigue al término de datos del sujeto, no al ruido térmico); principio
    de discrepancia; estacionariedad del update; estadísticas simples de $W^2$, fase o $\nabla\chi_0$;
    y el criterio $\zeta_{23}$ de Milovic (razón espectral fuera del cono, que con la red no es
    unimodal). Tampoco sirve cambiar `target_std` a mitad del ADMM (converge al punto fijo del segundo
    target subiendo el update).

### TÉRMINO DE DATOS NO LINEAL (FANSI)

**Origen: [FANSI]** (`nlTV.m:149–163` y `nlL1TV.m:231–261` traducidos a PyTorch en `L60–72`,
`L239–280`, `L326–340` y `L406–416`).

En susceptibilidades altas (venas, hemorragias, calcificaciones en Sim2 o *in vivo* a 7 T), la fase se
envuelve o viola la aproximación lineal, y el modelo físico correcto trabaja sobre el campo complejo
$e^{i z_2}$ en **radianes**:
- **Cambio de unidades y de escala de $W^2$ (`L312, L326–332`, crítico):** el término lineal trabaja
  directamente en ppm con `W2` normalizado a **media 1** dentro de la máscara (`prepara_datos`,
  `L126`). Los modelos `"nolineal"` y `"l1"` multiplican `phase` por `escala = fase_por_ppm`
  ($\gamma B_0 \text{TE}$: `FASE_POR_PPM_COSMOS` para $2.8936\text{ T}, 25\text{ ms}$;
  `FASE_POR_PPM_SIM2` para $7\text{ T}, 8\text{ ms}$) y renormalizan `weight = weight / weight.max()`
  para tener **máximo 1** como en FANSI (si se deja media 1, $W^2$ alcanza valores $\sim 10$ donde
  $W^2 \cos(z_2 - \varphi) + \mu_2$ cruza por cero y el paso de Newton diverge). Al salir (`L362,
  L372, L424`), $\chi$ se divide de vuelta por `escala` para devolver siempre ppm.
- **`datos_modelo = "nolineal"` (`_z2_nolineal`, `L239–251`):** minimiza $\frac{1}{2}\int W^2 |e^{i z_2}
  - e^{i\varphi}|^2 + \frac{\mu_2}{2}\|z_2 - (D\chi + s_2)\|_2^2$, cuya condición de optimalidad vóxel
  a vóxel es $W^2 \sin(z_2 - \varphi) + \mu_2 z_2 - \text{rhs} = 0$, resuelta con hasta
  `NEWTON_NOLINEAL = 10` pasos de Newton (`TOL_NEWTON = 1e-6`) desde $\text{rhs}/\mu_2$. En Sim2 gana
  $1.9\text{–}3.8\text{ pp}$ sobre el lineal; en COSMOS (simulado linealmente) empatan.
- **`datos_modelo = "l1"` (`_prox_l1_complejo` y `_z2_l1`, `L254–279, L412–416`):** agrega la variable
  compleja $z_3 = e^{i z_2} - e^{i\varphi}$ con umbral suave complejo (`W1 / mu3`, `MU3 = 1.0`) y
  hasta `NEWTON_L1 = 4` pasos de Newton con piso `PISO_NEWTON_L1 = 0.05` en el denominador y corte si
  `delta_new > delta`, fiel a `nlL1TV.m`.

### REPRODUCCIÓN

Verificado en `tests/test_qsm3d.py` con el checkpoint 2D color oficial (`k = 3`, `process_axis` de
`../tdv` y el mismo $\alpha = 4.8591$ a `target_std = 0.06` en COSMOS):
- **Sin máscaras (`cpu`, `float32`):** `26.8898 %` cortando en $t = 26$, contra `26.89 %` y $t = 26$
  del log original del autor (diferencia máxima de trayectoria: `0.0026 pp`).
- **Con máscaras (`cuda`, `bfloat16`):** `25.9393 %` en las 100 iteraciones (sin corte por `TOL`/`CORTE`),
  contra `25.94 %` de referencia. Contra el bucle del script transcripto en el test sobre volumen
  sintético, `admm_wtdv` coincide bit a bit (`test_admm_k3_es_el_script`).

### COSTO DEL 3D

- **GPU (`RTX 5070 Ti`, modo `rapido`):** `denoiser_3d` sobre los $160^3$ de COSMOS cuesta `3.41 s`
  por iteración de ADMM (+10 a +43 s la primera vez que Dynamo compila la forma $160^3$) y `5.19 GiB`
  de pico de VRAM. Como en `train3d.py` `evalua_qsm` usa techo `QSM_MAX_ITER = 100` con parada en 2
  subidas (`QSM_SUBIDAS = 2`), COSMOS suele cortar alrededor de $t \approx 40$ (~135–160 s para 3
  targets) y Sim2 alrededor de $t \approx 70\text{–}80$ (~340–365 s para 2 targets).
- **CPU (`float32`, 8 hilos):** ~470 s por iteración y `7.77 GB` de RSS (sólo para pruebas chicas).

### ESTABILIDAD

`punto_qsm3d` (`L446–466`) y `estabilidad` (`L484–523`), **100 % [Propio]**:
- **Qué mide:** un paso de `VNet` tiene jacobiano $(I - \frac{T}{S}\nabla^2 R(x)) / (1 + \frac{\lambda}{S})$.
  Es no expansivo si todos los autovalores $\mu$ de la Hessiana $\nabla^2 R(x)$ cumplen $-\frac{\lambda}{S}
  \le \frac{T}{S}\mu \le 2 + \frac{\lambda}{S}$ (`UMBRAL_ESTABILIDAD = 2.0`). `estabilidad` estima
  $\lambda_{\max} = \max |\mu|$ mediante `ITERS_ESTABILIDAD = 40` iteraciones de potencia sobre
  productos Hessiano-vector **exactos** (`torch.autograd.grad(g, x, grad_outputs=v)` sobre
  `type(R).grad`, evitando diferencias finitas y saltando la versión compilada en `bfloat16`), con
  TF32 y autocast apagados (`_sin_tf32`) y acumulando normas y cociente de Rayleigh en `float64`
  (verificado contra `eigvalsh` completo a $\sim 10^{-15}$ en volúmenes $6^3$,
  `test_estabilidad_es_el_autovalor_dominante_de_la_hessiana`).
- **`punto_qsm3d`:** obtiene el punto real de operación corriendo 1 iteración de `admm_wtdv` con un
  denoiser espía que captura su entrada $\alpha M \chi_0$ y recorta un cubo de `LADO_ESTABILIDAD = 96`
  centrado en $M$.
- **Por qué es diagnóstico y no criterio de selección:** separa a posteriori redes degradadas (en 2D
  el checkpoint oficial da `paso = 1.27` —expande levemente por curvatura negativa, y globalmente a
  escala unitaria opera a `4.8`— mientras priores malos dan `1.77–23.9`), pero tener `paso < 2` no
  garantiza que el ADMM converja.

---

## 6. Módulos de soporte (`ddr/seguimiento.py`, `evaluate.py`, `a_qsm_tdv.py`)

### `ddr/seguimiento.py` (`L1–346`) — W&B sin romper ni ensuciar la corrida [100 % Propio]

Tres problemas reales de `wandb` justifican este módulo:
1. **Evitar cuelgues interactivos sin red ni credencial (`L38–68`):** `wandb.init(mode="online")` sin
   API key abre un prompt interactivo que bloquea para siempre un servicio `systemd`. `_hay_credencial`
   revisa `WANDB_API_KEY`, `WANDB_IDENTITY_TOKEN_FILE` y `~/.netrc` (exigiendo password no vacío) sin
   siquiera importar `wandb`.
2. **Identidad al reanudar, bifurcar o descartar tramos (`_identidad`, `L110–132`):** W&B descarta
   silenciosamente cualquier `run.log(..., step=it)` si `it` es menor que el último paso ya subido.
   Por eso `<out>/seguimiento.json` guarda el último `paso` registrado:
   - Si se reanuda desde `desde >= paso` en el mismo `--out`: reabre el **mismo** `run.id`
     (`resume="allow"`).
   - Si se reanuda desde un estado **anterior** (`desde < paso`, p. ej. tras descartar un tramo): abre
     un `run.id` **nuevo** y mueve el viejo a `descartadas`, para no perder los puntos nuevos.
   - Si `padre` está en otro directorio (una rama): abre corrida nueva agrupada bajo el `grupo` del
     tronco y anota `padre` y `padre_id` en `config`.
3. **Cortafuegos `_protegido` (`L215–227`) y `uint8` en láminas (`L247–260`):** cualquier excepción de
   red o disco en `registra`, `registra_imagenes`, `resumen` o `cierra` marca `caido = True`, imprime
   un aviso y apaga W&B por el resto de la corrida sin tocar el entrenamiento. `registra_imagenes`
   exige `dtype == np.uint8` porque `wandb.Image` convierte floats con `astype(uint8)` dejando negras
   las imágenes en `[0, 1]`.

### `evaluate.py` (`L1–165`) — Inferencia y validación 2D/3D [100 % Propio]

- **`load_vnet` (`L27–34`):** inspecciona `ck["config"]["R"]["type"]` (`"tdv3d"` $\to$ `VNet3D`, si no
  `VNet2D`) y carga siempre con `strict=True`: es el canario que detecta cualquier renombre accidental
  en `ddr/`.
- **`evaluate_denoising` (2D, `L38–62`) vs `evaluate_denoising3d` (3D, `L66–127`):** en 2D aplica el
  reescalado heurístico del paper (`scale = sigma_ref / sigma`, aproximado porque la red no es
  equivariante); en 3D **no reescala** (`scale = 1`), aplica máscara cerebral + centrado por
  `valor_del_borde` (`L87–90`) y pasa tensores a `float64` (`L92`) antes de computar normas sobre
  $128^3 \approx 2.1\cdot 10^6$ vóxeles.

### `a_qsm_tdv.py` (`L1–124`) — Conversión de checkpoints al repositorio externo `QSM-TDV` [100 % Propio]

Traduce un `.pth` de `train3d.py` al par `checkpoint.pt` + `report.json` que espera `TDVEnergy3D` en
el repositorio externo `QSM-TDV` (que reconstruye QSM por descenso de gradiente directo sin ADMM):
- **Mapeo exacto de pesos (`clave_qsm` y `convierte`, `L36–81`):** renombra `K1` $\to$ `analysis`,
  `KN` $\to$ `energy_head`, separa `mb.{m}.mb.{s}.{0,1}` en `pre_blocks` / `post_blocks` /
  `coarsest_block`, y expande el buffer `blur` $5^3$ de `ConvScale3d` a `[32, 1, 5, 5, 5]` en
  `antialias.kernel`. Fija `use_amp: False` porque `QSM-TDV` usa `float16` (rango $\le 65\,504$) y
  nuestras redes se entrenaron en `bfloat16`/`float32`.
- **Por qué la equivalencia es exacta en el interior pero NO en el borde (`L8–15`):** `ddr/conv3d.py`
  desenfoca el **kernel** ($3^3 \to 7^3$) y luego espeja la entrada 3 vóxeles; `QSM-TDV` convoluciona
  primero el $3^3$ espejando 1 vóxel y después desenfoca el mapa de activaciones espejando 2 vóxeles.
  Conmutan lejos de las caras, pero en una franja pegada al borde del volumen $\nabla R$ difiere entre
  `1.2 %` y `3.6 %`, y ningún re-escalado de pesos puede corregir ambos a la vez. Además, `--tau-data`
  debe recalibrarse porque $\lambda/S$ de denoising T1 no tiene las unidades físicas del dipolo de QSM.
