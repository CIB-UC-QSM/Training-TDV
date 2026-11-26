"""
Entrenamiento de TDV 3D sobre volúmenes T1 de LDM_100k: la receta de `train.py` llevada a 3D.

Una iteración: lote de 32 parches de 48^3 en micro-lotes -> ruido (--sigma o, con --ciego, uno por
parche) -> S = 10 pasos desenrollados -> ||x_S - y||^2 -> backward -> disyuntor -> Adam ->
re-proyección. Cada 500 iteraciones valida el denoising en el cerebro y corre el ADMM de QSM en
COSMOS (que elige `best_qsm.pth` y decide la meseta del lr) y en Sim2.

Se lee desde `main`, al final: arma `piezas` (lo fijo) y `corrida` (lo que cambia y viaja en
`estado-<it>.pth`), y llama a `entrena` y a `cierra`. Cada función va antes de quien la llama. El
porqué de cada número, en docs/porque-del-codigo.md, «## train3d.py».

    uv run train3d.py --out runs/ciego --iterations 30000 --ciego --fraccion-borde \\
        --features 48 --lote 48 --eval-every 498 --guardar-cada 498 --meseta-desde 9960
    uv run train3d.py --out runs/ciego --iterations 30000 --ciego --fraccion-borde \\
        --features 48 --lote 48 --eval-every 498 --guardar-cada 498 --meseta-desde 9960 \\
        --reanudar runs/ciego/estado-009960.pth          # sigue tras un corte: las mismas banderas
    uv run train3d.py --out runs/ciego-g5 --iterations 30000 --ciego --aug-ganancia 5 \\
        --pesos runs/ciego/estado-014880.pth --meseta-desde 1000   # re-entrenar
    uv run train3d.py --out runs/sonda --sonda-vram     # una vez por tarjeta: el pico de memoria

Visibles van las banderas de experimento y las de la receta (lr, betas, T y λ iniciales, S, la
meseta), con la receta por defecto; lo fijo, en `completa_receta`. Las ocultas son de
los tests en CPU y de los modos de diagnóstico, --sonda-vram y --sobreajuste.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import get_total_norm
from torch.utils.data import DataLoader, Subset

from ddr import seguimiento
from ddr.data3d import (EROSION_BORDE, EVAL_RECORTE, PatchDataset3D, VolumeDataset3D, add_noise,
                        add_noise_ciego)
from ddr.model import VNet3D
from ddr.qsm3d import (FASE_POR_PPM_COSMOS, FASE_POR_PPM_SIM2, ORIENTACION_T1, SIM2_ARCHIVO,
                       TARGET_STD, admm_wtdv, carga_cosmos, carga_sim2, denoiser_3d,
                       lamina_denoising, lamina_qsm, metricas_chi,
                       residuo_dato_pct)
from evaluate import evaluate_denoising3d
from train import (BETAS, DATA_RANGE, DELTA_ADAM, FEATURES, GUARD_LIMPIAS,
                   GUARD_SEGUIDOS, GUARD_VENTANA, LAMBDA_INIT, LR,
                   MACRO_BLOCKS, MODES, NOISE_SCALE, SCALES, SIGMA, STEPS, T_INIT,
                   prepara_backend, rebobina, rechaza_lote, respalda, vnet_config)

# --- RECETA 3D -------------------------------------------------------------------------------
# Lo del paper viene de `train.py`, también lo que acá no se usa (SCALES, MACRO_BLOCKS,
# DELTA_ADAM): los tests verifican la receta a través de este módulo (RECETA 3D).
PATCH_SIZE = 48              # el menor costo por vóxel medido
LOTE = 32                    # los parches del paper (sec. 5.1)
MICRO_LOTE = "auto"          # hardware, no receta (MEMORIA)
ITERACIONES_TANDA = 40_000
# Con la lista de 8 000 y lote 32, una época son 250 iteraciones: se valida y guarda cada 2.
EVAL_CADA = 500
GUARDAR_CADA = 500
LOG_CADA = 25

# --- MEMORIA ---------------------------------------------------------------------------------
# Pico de entrenamiento en GiB = FIJA + micro-lote · P^3 · POR_VOXEL, ajustado en la 5070 Ti; en
# otra tarjeta lo que entra lo mide `--sonda-vram` (porque-del-codigo, MEMORIA).
VRAM_GB = 96.0               # la tarjeta de destino, en GiB
FIJA = 0.61
POR_VOXEL = {                # GiB por vóxel del micro-lote, por (modo, checkpointing)
    ("rapido", False): 3.19e-5,
    ("intermedio", False): 7.0e-5,
    ("referencia", False): 7.0e-5,
    ("rapido", True): 3.4e-6,
    ("intermedio", True): 5.6e-6,      # sin medir: el de `referencia`
    ("referencia", True): 5.6e-6,
}
MARGEN = 0.10                # supuesto: evaluación, fragmentación y cuDNN de otra tarjeta
# La primera iteración de la sonda compila y no se cronometra.
SONDA_ITERACIONES = 4
SONDA_DESCARTADAS = 1

# --- DISYUNTOR EN 3D -------------------------------------------------------------------------
# Razón 10, sin cota absoluta, respaldo cada 50 sanas con el relativo armado (DISYUNTOR EN 3D).
GUARD_3D = 10.0
GUARD_RESPALDO_3D = 50
CAIDA_PSNR = 3.0             # alerta si el PSNR de validación cae esto bajo el mejor
# Validación sana: PSNR a esto o menos del mejor. Adonde vuelve una corrida TRABADA, y lo que
# deja subir la rampa de --pesos.
TOLERANCIA_PSNR = 0.3
SONDEO = 20                  # lotes sin paso que rearman la ventana tras TRABADA (CORRIDA TRABADA)

# --- RE-ENTRENAR -----------------------------------------------------------------------------
# --pesos: lr en rampa desde LR · RAMPA_INICIO, ×2 tras cada validación sana hasta LR; tras
# RAMPA_VALIDACIONES queda donde esté (porque-del-codigo, RE-ENTRENAR).
RAMPA_INICIO = 0.1
RAMPA_PASOS = 5
RAMPA_RECHAZOS = 0.05
RAMPA_VALIDACIONES = 10

# --- CONTROL EN CALIENTE ---------------------------------------------------------------------
# `<out>/control.json`, releído cuando cambia su mtime (README, «control.json»).
CONTROL = "control.json"
CLAVES_CONTROL = ("lr_factor", "lr_mitad", "disyuntor", "guard", "gracia_hasta")

# --- DATOS -----------------------------------------------------------------------------------
FRACCION_BORDE = 0.3         # --fraccion-borde sin valor
DATA_ROOT = "datasets/ldm100k3d"
TRAIN_SPLIT, EVAL_SPLIT = "train", "val"
TRAIN_LIST = "datasets/ldm100k3d/lista_train_8000.txt"   # del disco (ddr/data3d.py, DEL DISCO)
EVAL_LIST = "datasets/ldm100k3d/lista_eval.txt"          # 12, uno por centroide de un k-means
CHANNELS = 1                 # T1 en gris
# --ciego: σ log-uniforme por parche, en escala 0-255 (porque-del-codigo, RUIDO CIEGO Y AUMENTOS).
CIEGO_MIN, CIEGO_MAX = 0.81, 42.0
WORKERS = 2                  # un parche cuesta < 1 ms de CPU contra ~8 s de GPU por iteración

# --- EVALUACIÓN QSM --------------------------------------------------------------------------
# El ADMM de `ddr/qsm3d.py` con un techo de iteraciones, sin el corte por umbral, y parando tras
# QSM_SUBIDAS subidas del NRMSE con la mejor reconstrucción vista (EVALUACIÓN QSM).
QSM_MAX_ITER = 100
QSM_SUBIDAS = 2
QSM_DATOS = "datasets/qsm_cosmos"
QSM_ARCHIVOS = ("params.mat", "chi_cosmos.mat", "msk.mat")   # msk.mat: la del challenge 2016
QSM_ORIGEN = "../tdv/data_mat"                    # de dónde se copian los dos primeros
QSM_MSK_ORIGEN = "data_challenge/msk.mat de FANSI-toolbox"
# μ y targets por sujeto (EVALUACIÓN QSM). Los lineales, los mejores de la 14 880 con esta
# evaluación (50 iteraciones); los no lineales (--qsm-datos-modelo), los de «lineal contra no
# lineal». Los de Sim2 son del Sim2 rehecho desde los ecos.
QSM_MU_COSMOS = 0.008
QSM_MU_SIM2 = 0.0232
QSM_TARGETS_COSMOS = (0.0175, 0.042, 0.11)
QSM_TARGETS_SIM2 = (0.058, 0.092)
QSM_DATOS_MODELOS = ("lineal", "nolineal")
QSM_MU_NOLINEAL_COSMOS = 4.342e-4 * 1.318
QSM_MU_NOLINEAL_SIM2 = 0.001309
QSM_MASCARA_COSMOS = "desafio"
# Lo arma `datasets/arma_sim2_me.py` desde los ecos oficiales de QSM Challenge 2.0.
QSM_SIM2 = "datasets/qsm_sim2_me"
VAL_SNR = [25.0, 50.0, 100.0]                     # validación a otros SNR (pico/σ); no elige
# Lo de `best_qsm.pth` que va a `estado.json`.
RESUMEN_BEST_QSM = ("iteration", "target_std", "nrmse_min_pct", "nrmse_final_pct",
                    "iteraciones", "motivo")

# --- VALIDACIÓN ------------------------------------------------------------------------------
SEMILLA_VAL = 1234           # el mismo ruido en cada validación

# --- MESETA ----------------------------------------------------------------------------------
# MESETA evaluaciones QSM seguidas sin récord bajan el lr (×LR_BAJADA); agotadas las mitades,
# corta (MESETA). LR_BAJADA vale también para --hitos, TRABADA y `lr_mitad`.
MESETA = 2
MESETA_MITADES = 5
LR_BAJADA = 0.5

# --- REANUDACIÓN -----------------------------------------------------------------------------
# Al reanudar pueden cambiar las LIBRES y, en una rama (otro --out), también el CALENDARIO
# (porque-del-codigo, REANUDACIÓN).
LIBRES = frozenset({"out", "reanudar", "pesos", "iterations", "log_every", "eval_every", "guardar_cada",
                    "workers", "micro_lote", "vram_gb", "sonda_vram", "seguimiento",
                    "wandb_proyecto", "qsm_datos", "eval_qsm_cada", "qsm_max_iter",
                    "qsm_target_std", "qsm_target_std_sim2", "qsm_sim2", "val_snr",
                    "qsm_mu_cosmos", "qsm_mu_sim2", "qsm_mascara_cosmos", "qsm_datos_modelo",
                    "guard", "guard_abs", "guard_respaldo", "trabada", "pesos_adam", "rampa"})
# La evaluación QSM de un estado que no trae sus claves, para avisar si cambia al reanudar.
EVALUACION_ANTES = {"qsm_mu_cosmos": 0.008, "qsm_mu_sim2": 0.008, "qsm_mascara_cosmos": "autor",
                    "qsm_datos_modelo": "lineal"}
RETIRADAS = frozenset({"estabilidad_lado"})   # banderas retiradas que traen estados viejos
# Lo que valía una bandera antes de existir, en un estado que no la trae, si hoy el default es otro.
ANTES_DE_LA_BANDERA = {"epocas": False, "meseta": 0, "meseta_psnr": False, "sigma_log": False,
                       "lr": LR, "betas": list(BETAS), "lambda_init": LAMBDA_INIT, "pasos": STEPS,
                       "lr_bajada": LR_BAJADA}
CALENDARIO = frozenset({"hitos", "meseta", "meseta_mitades", "meseta_desde", "meseta_psnr",
                        "lr_bajada"})

# --- TRAZA -----------------------------------------------------------------------------------
# Una fila por iteración en `traza.npy` (nombres en `seguimiento.COLUMNAS_TRAZA`):
#   0 pérdida | 1 T | 2 ∂L/∂T | 3 λ | 4 ∂L/∂λ | 5 |g| | 6 mediana del disyuntor | 7 amplificación
#   adjunta | 8 rechazado | 9 rebobinado | 10 |g| del primer micro-lote | 11 lr | 12 iteración
#   efectiva | 13 sigma medio. Se leen por posición: una columna nueva va al final.
COLUMNAS = 14


# --- MODELO Y DISYUNTOR ----------------------------------------------------------------------

def vnet_config3d(t_init: float, features: int = FEATURES, lambda_init: float = LAMBDA_INIT,
                  pasos: int = STEPS) -> dict:
    """La config de `train.vnet_config` en gris y con el regularizador 3D."""
    config = vnet_config(t_init, CHANNELS)
    config["R"]["type"] = "tdv3d"
    config["R"]["config"]["num_features"] = features
    config["lambda"]["init"] = lambda_init
    config["S"] = pasos
    return config


# --- MEMORIA Y MICRO-LOTES -------------------------------------------------------------------

def vram_predicha(micro: int, patch: int, modo: str, checkpointing: bool,
                  entrada_con_grad: bool = False, features: int = FEATURES,
                  pasos: int = STEPS) -> float:
    """El pico de entrenamiento en GiB que predice el modelo de MEMORIA para un micro-lote.
    `entrada_con_grad` es --guard-amp finito. Con otro --pasos, sin checkpointing escala con S
    (supuesto: cada paso guarda sus activaciones); con checkpointing, no cambia."""
    por_voxel = POR_VOXEL[modo, checkpointing] * (1 if checkpointing else pasos / STEPS)
    # Sin gradiente en x_0, el paso 1 no se checkpointea y guarda ~1/S de las activaciones.
    if checkpointing and not entrada_con_grad:
        por_voxel += POR_VOXEL[modo, False] / STEPS
    return FIJA + micro * patch ** 3 * por_voxel * (features / FEATURES)


def particion(lote: int, micro: int) -> list[int]:
    """Los micro-lotes de un lote: ceil(lote / micro) trozos que difieren a lo sumo en uno, los
    mayores primero (32 con 12 da 11 + 11 + 10)."""
    trozos = -(-lote // micro)
    base, resto = divmod(lote, trozos)
    return [base + 1] * resto + [base] * (trozos - resto)


def tamanos_utiles(lote: int) -> list[int]:
    """El mayor trozo de cada partición posible, de menor a mayor (para 32: 1 a 8, 11, 16, 32)."""
    return sorted({particion(lote, m)[0] for m in range(1, lote + 1)})


def micro_lote_auto(lote: int, patch: int, modo: str, checkpointing: bool, presupuesto: float,
                    entrada_con_grad: bool = False, features: int = FEATURES,
                    pasos: int = STEPS) -> int:
    """El mayor de `tamanos_utiles` cuyo pico predicho entra en `presupuesto · (1 − MARGEN)` GiB;
    `ValueError` si no entra ni un parche."""
    util = presupuesto * (1 - MARGEN)
    entran = [n for n in tamanos_utiles(lote)
              if vram_predicha(n, patch, modo, checkpointing, entrada_con_grad, features,
                               pasos) <= util]
    if not entran:
        raise ValueError(
            f"ni un parche de {patch}^3 entra en {presupuesto:.2f} GiB: en `{modo}` predice "
            f"{vram_predicha(1, patch, modo, checkpointing, entrada_con_grad, features, pasos):.2f} "
            "GiB contra "
            f"{util:.2f} útiles. Probar --checkpointing, un --patch menor o un --micro-lote "
            "explícito")
    return entran[-1]


def entero_o_auto(texto: str) -> int | str:
    """El tipo de `--micro-lote`: `auto` o un entero >= 1."""
    if texto == "auto":
        return texto
    try:
        n = int(texto)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{texto!r}: un entero o `auto`") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"{n}: tiene que ser al menos 1")
    return n


# --- CALENDARIO DEL LR Y MESETA --------------------------------------------------------------

def lr_en(it: int, hitos, lr: float = LR, bajada: float = LR_BAJADA) -> float:
    """El lr que usa la iteración `it` (1-indexada): `lr` por `bajada` por cada hito <= it - 1, como
    `MultiStepLR` en `train.py` (CALENDARIO DEL LR)."""
    return lr * bajada ** sum(h <= it - 1 for h in hitos)


def meseta_nueva() -> dict:
    """El estado de la meseta al arrancar."""
    return {"hitos": [], "sin_mejora": 0, "mejor": None, "it_mejor": None}


def paso_meseta(meseta: dict, nrmse: float, it: int, paciencia: int, mitades: int,
                psnr: float | None = None, gracia: bool = False) -> str:
    """Anota el NRMSE QSM de la evaluación `it` y devuelve "mejora", "espera", "mitad" (lr/2 desde
    `it + 1`), "corte", "nula" (no finito) o, con `gracia`, "gracia". Con `psnr`, la mitad pide
    además `paciencia` evaluaciones sin récord del PSNR (porque-del-codigo, MESETA)."""
    if not math.isfinite(nrmse) or (psnr is not None and not math.isfinite(psnr)):
        return "nula"
    mejora = meseta["mejor"] is None or nrmse < meseta["mejor"]
    if mejora:
        meseta.update(mejor=nrmse, it_mejor=it, sin_mejora=0)
    elif not gracia:
        meseta["sin_mejora"] += 1
    if psnr is not None:
        if meseta.get("mejor_psnr") is None or psnr > meseta["mejor_psnr"]:
            meseta.update(mejor_psnr=psnr, it_mejor_psnr=it, sin_mejora_psnr=0)
            mejora = True
        elif not gracia:
            meseta["sin_mejora_psnr"] = meseta.get("sin_mejora_psnr", 0) + 1
    if gracia:
        return "mejora" if mejora else "gracia"
    if meseta["sin_mejora"] < paciencia or (psnr is not None
                                            and meseta["sin_mejora_psnr"] < paciencia):
        return "mejora" if mejora else "espera"
    meseta["sin_mejora"] = 0
    if psnr is not None:
        meseta["sin_mejora_psnr"] = 0
    if len(meseta["hitos"]) < mitades:
        meseta["hitos"].append(it)
        return "mitad"
    return "corte"


def rampa_nueva(activa: bool) -> dict:
    """La rampa del lr de --pesos al arrancar; `desde` son los contadores al abrir la ventana que
    juzga la validación siguiente."""
    return {"activa": activa, "factor": RAMPA_INICIO if activa else 1.0, "pasos": 0,
            "validaciones": 0, "desde": {"it": 0, "rechazos": 0, "rebobinados": 0}}


def paso_rampa(rampa: dict, it: int, rechazos: int, rebobinados: int, psnr: float,
               mejor_psnr: float) -> str:
    """Anota la validación `it` y devuelve "sube" (lr ×2), "espera", "fin", "agotada" o, apagada,
    "nada". Sana: sin rebobinados, rechazos ≤ RAMPA_RECHAZOS y PSNR a TOLERANCIA_PSNR del mejor."""
    if not rampa["activa"]:
        return "nada"
    d = rampa["desde"]
    n = it - d["it"]
    sana = (n > 0 and rebobinados == d["rebobinados"]
            and rechazos - d["rechazos"] <= RAMPA_RECHAZOS * n
            and psnr >= mejor_psnr - TOLERANCIA_PSNR)
    rampa["validaciones"] += 1
    rampa["desde"] = {"it": it, "rechazos": rechazos, "rebobinados": rebobinados}
    if sana:
        rampa["factor"] = min(1.0, 2 * rampa["factor"])
        rampa["pasos"] += 1
    if rampa["factor"] >= 1.0 or rampa["pasos"] >= RAMPA_PASOS:
        rampa["activa"] = False
        return "fin"
    if rampa["validaciones"] >= RAMPA_VALIDACIONES:
        rampa["activa"] = False
        return "agotada"
    return "sube" if sana else "espera"


# --- CONTROL EN CALIENTE ---------------------------------------------------------------------

def control_nuevo() -> dict:
    """Lo que control.json puede cambiar, en los valores de la receta (`guard` None: --guard)."""
    return {"lr_factor": 1.0, "disyuntor": True, "guard": None, "gracia_hasta": 0}


def guard_vigente(args: argparse.Namespace, control: dict) -> float:
    """La razón del relativo: la de control.json o la de --guard; inf con el disyuntor apagado."""
    if not control["disyuntor"]:
        return math.inf
    return args.guard if control["guard"] is None else control["guard"]


def _numero(valor) -> bool:
    """Un número de JSON finito que no es booleano."""
    if not isinstance(valor, (int, float)) or isinstance(valor, bool):
        return False
    try:
        return math.isfinite(float(valor))
    except OverflowError:   # un entero de JSON no tiene tope
        return False


def aplica_control(control: dict, hitos: list, pedido: dict, it: int) -> tuple[dict, list[str]]:
    """Aplica a `control` (y `lr_mitad`, a los `hitos` de la meseta) lo pedido en control.json antes
    de la iteración `it`. Devuelve ({clave: (antes, después)}, avisos); las claves, en el README,
    «control.json»."""
    cambios, avisos = {}, []

    def pon(clave, valor):
        if control[clave] != valor:
            cambios[clave] = (control[clave], valor)
            control[clave] = valor

    for clave, valor in pedido.items():
        if clave == "lr_factor" and _numero(valor) and valor > 0:
            pon(clave, float(valor))
        elif clave == "lr_mitad" and isinstance(valor, bool):
            if valor:
                hitos.append(it - 1)
                cambios[clave] = (len(hitos) - 1, len(hitos))
        elif clave == "disyuntor" and isinstance(valor, bool):
            pon(clave, valor)
        elif clave == "guard" and (valor is None or (_numero(valor) and valor > 1)):
            pon(clave, None if valor is None else float(valor))
        elif clave == "gracia_hasta" and _numero(valor) and valor == int(valor) and valor >= 0:
            pon(clave, int(valor))
        elif clave in CLAVES_CONTROL:
            avisos.append(f"{clave} = {valor!r} no vale; se ignora")
        else:
            avisos.append(f"clave desconocida {clave!r}; se ignora (valen {', '.join(CLAVES_CONTROL)})")
    return cambios, avisos


# --- ARCHIVOS --------------------------------------------------------------------------------

def lee_lista(path) -> list[str]:
    """Las líneas no vacías de una lista de sujetos."""
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]


def guarda_traza(destino: Path, filas: np.ndarray) -> None:
    """Escribe por un temporal: quien la lea en vuelo o tras un corte ve una entera."""
    temporal = destino.with_name(destino.stem + ".tmp.npy")
    np.save(temporal, filas)
    temporal.replace(destino)


def guarda_pth(objeto, destino: Path) -> None:
    """`torch.save` por un temporal: un corte no deja un archivo roto con el nombre bueno."""
    temporal = destino.with_suffix(".tmp")
    torch.save(objeto, temporal)
    temporal.replace(destino)


def aparta(path: Path, vigente: dict | None) -> None:
    """Renombra `path` a `<nombre>-descartada-<it>.pth` (o `-ilegible`) si no es el checkpoint
    `vigente` (misma iteración y PSNR), sin pisar otro apartado."""
    if not path.exists():
        return
    try:
        viejo = torch.load(path, map_location="cpu", weights_only=False)
        marca, etiqueta = [viejo["iteration"], viejo["psnr"]], f"{viejo['iteration']:06d}"
    except Exception:
        marca, etiqueta = None, "ilegible"
    # `equal_nan`: con `!=`, un PSNR NaN apartaría el checkpoint vigente.
    if marca is not None and vigente is not None and np.array_equal(
            marca, [vigente["iteration"], vigente["psnr"]], equal_nan=True):
        return
    destino, n = path.with_name(f"{path.stem}-descartada-{etiqueta}.pth"), 1
    while destino.exists():
        n += 1
        destino = path.with_name(f"{path.stem}-descartada-{etiqueta}-{n}.pth")
    path.rename(destino)


def anota_jsonl(destino: Path, fila: dict) -> None:
    """Agrega `fila` como una línea de JSON; un error se avisa y la corrida sigue."""
    try:
        with destino.open("a") as f:
            f.write(json.dumps(fila) + "\n")
    except Exception as e:
        print(f"AVISO: no se pudo escribir {destino} ({type(e).__name__}: {e})", flush=True)


def commit_git() -> str | None:
    """El commit de este archivo, con `+cambios` si hay cambios sin commitear; None sin git. En una
    copia sin `.git` dentro de otro repositorio da el HEAD de ese."""
    raiz = Path(__file__).resolve().parent
    try:
        commit, cambios = (subprocess.run(["git", "-C", str(raiz), *orden], capture_output=True,
                                          text=True, timeout=10, check=True).stdout.strip()
                           for orden in (["rev-parse", "HEAD"],
                                         ["status", "--porcelain", "--untracked-files=no"]))
        return commit + ("+cambios" if cambios else "")
    except Exception:
        return None


# --- EVALUACIÓN QSM Y LÁMINAS ----------------------------------------------------------------

def carga_qsm(carpeta: str, mascara: str = QSM_MASCARA_COSMOS) -> dict | None:
    """COSMOS en numpy y en CPU, con la máscara `mascara` en el ADMM; None (con un AVISO si
    `carpeta` no está vacía) si falta o no se puede leer."""
    if not carpeta:
        return None
    faltan = [a for a in QSM_ARCHIVOS if not (Path(carpeta) / a).is_file()]
    if faltan:
        print(f"AVISO: evaluación QSM apagada: falta{'n' if len(faltan) > 1 else ''} "
              f"{' y '.join(faltan)} en {carpeta}. Se copian "
              f"{' y '.join(QSM_ARCHIVOS[:2])} de {QSM_ORIGEN} (el data_mat/ del pipeline QSM) y "
              f"msk.mat de {QSM_MSK_ORIGEN} a esa carpeta, o se pasa otra con --qsm-datos; el "
              "entrenamiento sigue sin ella", flush=True)
        return None
    try:
        return carga_cosmos(carpeta, mascara=mascara)
    except Exception as e:
        print(f"AVISO: evaluación QSM apagada: {carpeta} no se pudo leer ({type(e).__name__}: "
              f"{e}); el entrenamiento sigue sin ella", flush=True)
        return None


def carga_sim2_o_aviso(carpeta: str) -> dict | None:
    """Sim2 en numpy y en CPU; None (con un AVISO si `carpeta` no está vacía) si no se lee."""
    if not carpeta:
        return None
    try:
        return carga_sim2(carpeta)
    except Exception as e:
        print(f"AVISO: evaluación en Sim2 apagada: {Path(carpeta) / SIM2_ARCHIVO} no se pudo leer "
              f"({type(e).__name__}: {e}); se arma con datasets/arma_sim2_me.py", flush=True)
        return None


def metricas_qsm(r: dict, datos: dict) -> dict:
    """Las métricas del panel de la reconstrucción y de χ₀ (`chi0_*`), y el residuo de χ_GT con el
    dato; {} con un aviso si fallan."""
    try:
        m = {k: v for k, v in metricas_chi(r["chi"], datos).items() if k != "nrmse_pct"}
        if r.get("chi0") is not None:
            m |= {f"chi0_{k}": v for k, v in metricas_chi(r["chi0"], datos).items()
                  if k != "factor_cono"}
        m["gt_residuo_dato_pct"] = residuo_dato_pct(datos["chi"], datos)
        return m
    except Exception as e:
        print(f"    métricas QSM FALLARON ({type(e).__name__}: {e}); el entrenamiento sigue",
              flush=True)
        return {}


def linea_metricas(m: dict) -> str:
    """El sufijo del log con `metricas_qsm`; '' sin ellas."""
    if not m:
        return ""
    return (f" | HFEN {m['hfen_pct']:.2f} %, XSIM {m['xsim']:.4f}, residuo {m['residuo_dato_pct']:.2f}"
            f" % (GT {m['gt_residuo_dato_pct']:.2f}), cono ×{m['factor_cono']:.2f} | χ₀ sin red: "
            f"NRMSE {m['chi0_nrmse_pct']:.2f} %, XSIM {m['chi0_xsim']:.4f}")


def evalua_qsm(model, cosmos: dict, device, amp, max_iter: int,
               target_std: float = TARGET_STD, mu: float = QSM_MU_COSMOS,
               datos_modelo: str = "lineal", fase_por_ppm: float | None = None) -> dict:
    """El ADMM de `ddr/qsm3d.py` con la red como denoiser (EVALUACIÓN QSM). Devuelve las claves de
    `qsm/*`, las trayectorias y `chi`, o `{"fallo": ...}`: no levanta nunca, ni con un OOM."""
    fallo = None
    model.eval()
    try:
        with torch.no_grad():
            r = admm_wtdv([denoiser_3d(model, autocast_dtype=amp)], cosmos, device=device,
                          mu=mu, target_std=target_std, max_iter=max_iter, tol=-math.inf,
                          subidas_para_cortar=QSM_SUBIDAS,
                          **({} if datos_modelo == "lineal" else
                             {"datos_modelo": datos_modelo, "fase_por_ppm": fase_por_ppm}))
        return {"nrmse_final_pct": r["nrmse_final"], "nrmse_min_pct": r["nrmse_min"],
                "iter_min": r["it_min"], "iteraciones": r["iteraciones"], "alpha": r["alpha"],
                "segundos": r["segundos"], "motivo": r["motivo"],
                "nrmse_trayectoria_pct": r["nrmse"], "update_trayectoria": r["x_update"],
                "chi": r["chi"], "chi0": r.get("chi0")}
    except Exception as e:
        fallo = f"{type(e).__name__}: {e}"
    finally:
        model.train()
    # Fuera del `except`, cuya traza retiene los tensores del ADMM.
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return {"fallo": fallo}


def evalua_targets(piezas, datos: dict, mu: float,
                   targets: list[float] | None = None,
                   fase_por_ppm: float | None = None) -> tuple[dict, float]:
    """`evalua_qsm` a cada target (por defecto, --qsm-target-std): {target: (resultado,
    métricas)} y el de menor NRMSE mínimo (el primero si empatan o fallan todos)."""
    args = piezas.args
    targets = args.qsm_target_std if targets is None else targets
    modelo = getattr(args, "qsm_datos_modelo", "lineal")
    res = {}
    for ts in targets:
        r = evalua_qsm(piezas.model, datos, piezas.device, piezas.mode["amp"],
                       args.qsm_max_iter, ts, mu, modelo, fase_por_ppm)
        res[ts] = (r, metricas_qsm(r, datos) if "fallo" not in r else {})
    buenos = [ts for ts, (r, _) in res.items()
              if "fallo" not in r and math.isfinite(r["nrmse_min_pct"])]
    return res, min(buenos, key=lambda ts: res[ts][0]["nrmse_min_pct"], default=targets[0])


def clave_target(base: str, ts: float) -> str:
    """El prefijo de W&B de un target: `qsm_t025` para 0.25."""
    return f"{base}_t" + f"{ts:g}".replace(".", "")


def fila_y_registro(res: dict, mejor: float, base: str) -> tuple[dict, dict]:
    """La fila del jsonl (el mejor target arriba y, con varios, cada uno en `por_target`) y lo que
    va a W&B (`<base>/*` del mejor y, con varios, `<base>_t<target>/*`)."""
    def sin_volumenes(r: dict) -> dict:
        return {k: v for k, v in r.items() if k not in ("chi", "chi0")}

    r, met = res[mejor]
    fila = {"target_std": mejor, **sin_volumenes(r), **met}
    if len(res) > 1:
        fila["por_target"] = {f"{ts:g}": {**sin_volumenes(rt), **mt}
                              for ts, (rt, mt) in res.items()}
    registro = {}
    prefijos = [(base, res[mejor])] + ([(clave_target(base, ts), v) for ts, v in res.items()]
                                       if len(res) > 1 else [])
    for prefijo, (rt, mt) in prefijos:
        if "fallo" in rt:
            registro[f"{prefijo}/fallo"] = 1
            continue
        registro |= {f"{prefijo}/fallo": 0,
                     **{f"{prefijo}/{k}": rt[k] for k in ("nrmse_final_pct", "nrmse_min_pct",
                                                          "iter_min", "iteraciones", "alpha",
                                                          "segundos")},
                     f"{prefijo}/update_final": rt["update_trayectoria"][-1],
                     **{f"{prefijo}/{k}": v for k, v in mt.items()}}
    if "fallo" not in r:
        registro[f"{base}/mejor_target"] = mejor
    return fila, registro


def imprime_targets(nombre: str, res: dict, mejor: float, detalle: bool) -> None:
    """Una línea de log por target y, con varios, cuál ganó."""
    varios = len(res) > 1
    for ts, (r, met) in res.items():
        quien = f"{nombre} {ts:g}" if varios else nombre
        if "fallo" in r:
            print(f"    {quien} FALLÓ ({r['fallo']}); el entrenamiento sigue", flush=True)
        else:
            print(f"    {quien} NRMSE={r['nrmse_final_pct']:.2f} % (mínimo "
                  f"{r['nrmse_min_pct']:.2f} % en la iteración {r['iter_min']}"
                  + (f" del ADMM) | {r['iteraciones']} iteraciones, motivo {r['motivo']}"
                     if detalle else ")")
                  + f" | alpha={r['alpha']:.4f} | {r['segundos']:.1f} s" + linea_metricas(met),
                  flush=True)
    if varios and "fallo" not in res[mejor][0]:
        print(f"    {nombre}: mejor target {mejor:g} "
              f"({res[mejor][0]['nrmse_min_pct']:.2f} %)", flush=True)


def resumen_qsm(registros: list[dict]) -> dict:
    """Para `estado.json` y W&B: la última evaluación QSM, la de menor NRMSE final y los fallos."""
    buenas = [r for r in registros if "fallo" not in r]
    finitas = [r for r in buenas if math.isfinite(r["nrmse_final_pct"])]
    ultima = buenas[-1] if buenas else {}
    mejor = min(finitas, key=lambda r: r["nrmse_final_pct"], default={})
    return {"qsm_evaluaciones": len(registros), "qsm_fallos": len(registros) - len(buenas),
            "qsm_nrmse_ultimo_pct": ultima.get("nrmse_final_pct"),
            "qsm_iteracion_ultima": ultima.get("iteration"),
            "qsm_motivo_ultimo": ultima.get("motivo"),
            "qsm_nrmse_mejor_pct": mejor.get("nrmse_final_pct"),
            "qsm_iteracion_mejor": mejor.get("iteration")}


def registra_lamina(run, clave: str, hacer, it: int, leyenda: str) -> None:
    """La imagen de `hacer()` en W&B; si falla se pierde la imagen, no la corrida."""
    if run is None:
        return
    try:
        imagen = hacer()
    except Exception as e:
        print(f"seguimiento: la lámina {clave} falló ({type(e).__name__}: {e})", flush=True)
        return
    seguimiento.registra_imagenes(run, {clave: imagen}, it, leyendas={clave: leyenda})


# --- SONDA DE MEMORIA ------------------------------------------------------------------------

def sonda_vram(model, args, mode: dict, presupuesto: float, out: Path) -> None:
    """Mide el pico de memoria y los s/parche de cada micro-lote de `tamanos_utiles(--lote)`, de
    menor a mayor, hasta el primero que no entra; deja sólo `sonda-vram.json` en `--out`."""
    util = presupuesto * (1 - MARGEN)
    candidatos = tamanos_utiles(args.lote)
    con_grad = math.isfinite(args.guard_amp)
    # Dos entradas de dynamo por micro-lote; pasado `recompile_limit` seguiría en eager y
    # mediría otra memoria.
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit,
                                               2 * len(candidatos) + 2)
    print(f"sonda: lote {args.lote} de {args.patch}^3 en `{args.mode}`"
          + (" con checkpointing" if args.checkpointing else "")
          + f"; entra si el pico medido no pasa de {util:.2f} GiB", flush=True)
    cabecera = (f"{'micro-lote':>10} | {'predicho GiB':>12} | {'medido GiB':>10} | "
                f"{'s/parche':>8} | entra")
    print(cabecera + "\n" + "-" * len(cabecera), flush=True)
    filas = []
    for n in candidatos:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            for i in range(SONDA_ITERACIONES):
                if i == SONDA_DESCARTADAS:
                    torch.cuda.synchronize()
                    inicio = time.perf_counter()
                model.zero_grad(set_to_none=True)
                clean = torch.rand(n, CHANNELS, *(3 * [args.patch]), device="cuda")
                noisy = clean + args.sigma / NOISE_SCALE * torch.randn_like(clean)
                noisy.requires_grad_(con_grad)
                with torch.autocast("cuda", dtype=mode["amp"], enabled=mode["amp"] is not None):
                    states = model(noisy, noisy)
                    loss = (states[-1].float() - clean.float()).pow(2).flatten(1).sum(1).mean()
                loss.backward()
            torch.cuda.synchronize()
            por_parche = (time.perf_counter() - inicio) / (
                (SONDA_ITERACIONES - SONDA_DESCARTADAS) * n)
            medido = torch.cuda.max_memory_allocated() / 2 ** 30
        except torch.OutOfMemoryError:
            medido = por_parche = None
        clean = noisy = states = loss = None
        model.zero_grad(set_to_none=True)
        predicho = vram_predicha(n, args.patch, args.mode, args.checkpointing, con_grad,
                                 args.features, args.pasos)
        entra = medido is not None and medido <= util
        filas.append({"micro_lote": n, "predicho_gib": round(predicho, 2),
                      "medido_gib": None if medido is None else round(medido, 2),
                      "s_por_parche": None if por_parche is None else round(por_parche, 4),
                      "entra": entra})
        print(f"{n:>10} | {predicho:>12.2f} | "
              f"{'OOM' if medido is None else format(medido, '.2f'):>10} | "
              f"{'-' if por_parche is None else format(por_parche, '.4f'):>8} | "
              + ("sí" if entra else "no"), flush=True)
        if not entra:
            break

    mayor = max((f["micro_lote"] for f in filas if f["entra"]), default=None)
    veloz = min((f for f in filas if f["entra"]), key=lambda f: f["s_por_parche"], default=None)
    try:
        auto = micro_lote_auto(args.lote, args.patch, args.mode, args.checkpointing, presupuesto,
                               con_grad, args.features, args.pasos)
    except ValueError:
        auto = None
    out.mkdir(parents=True, exist_ok=True)
    (out / "sonda-vram.json").write_text(json.dumps({
        "fecha": time.strftime("%Y-%m-%d %H:%M"), "dispositivo": torch.cuda.get_device_name(),
        "memoria_total_gib": round(torch.cuda.get_device_properties().total_memory / 2 ** 30, 2),
        "presupuesto_gib": round(presupuesto, 2), "util_gib": round(util, 2), "margen": MARGEN,
        "torch": torch.__version__, "modo": args.mode, "parche": args.patch, "lote": args.lote,
        "checkpointing": args.checkpointing, "entrada_con_grad": con_grad,
        "compilado": not args.sin_compilar,
        "iteraciones": SONDA_ITERACIONES, "descartadas": SONDA_DESCARTADAS,
        "filas": filas, "mayor_que_entra_medido": mayor, "auto_predicho": auto,
        "mas_rapido_por_parche": None if veloz is None else veloz["micro_lote"]}, indent=2))
    print(f"\nmedido, entra hasta micro-lote {mayor}; `--micro-lote auto` elige {auto}"
          + ("" if mayor == auto else ": para usar el medido, pasarlo explícito")
          + ("" if veloz is None else f" | el más rápido por parche, {veloz['micro_lote']} "
             f"({veloz['s_por_parche']:.4f} s)")
          + f" | {out / 'sonda-vram.json'}", flush=True)


# --- BANDERAS --------------------------------------------------------------------------------
OCULTA = argparse.SUPPRESS   # no sale en --help


def opciones() -> argparse.ArgumentParser:
    """Las banderas: visibles, las de experimento; ocultas, las de los tests en CPU y los modos de
    diagnóstico."""
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    p.add_argument("--out", required=True, help="directorio de salida")
    p.add_argument("--reanudar", default=None,
                   help="estado-<it>.pth del que seguir, con las mismas banderas; con otro --out "
                        "es una rama")
    p.add_argument("--pesos", default=None,
                   help="re-entrenar desde la red (y, si coincide, el Adam) de un .pth: iteración "
                        "0, ruido y meseta nuevos, lr en rampa desde LR/10. No va con --reanudar")
    p.add_argument("--iterations", type=int, default=ITERACIONES_TANDA)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=None,
                   help="lr inicial de Adam (por defecto 4e-4·√κ, κ = --lote/32: la regla de raíz "
                        "cuadrada de Adam)")
    p.add_argument("--betas", type=float, nargs=2, default=None, metavar=("B1", "B2"),
                   help="betas de Adam (por defecto 1 − κ·(1 − β) de 0.9 y 0.999)")
    p.add_argument("--t-inicial", dest="t_init", type=float, default=None,
                   help="T inicial (por defecto 8·δ, δ = lr/√(1−β₂): 0.101 con la receta)")
    p.add_argument("--lambda-inicial", dest="lambda_init", type=float, default=None,
                   help="λ inicial (por defecto 0.1·δ/δ_receta: 0.1 con la receta)")
    p.add_argument("--pasos", type=int, default=STEPS, help="S, pasos desenrollados del esquema")
    p.add_argument("--sigma", type=float, default=SIGMA,
                   help="sigma del ruido de entrenamiento (escala 0-255; 5.1 es SNR 50 por el pico) "
                        "y, siempre, el de la validación")
    p.add_argument("--ciego", action="store_true",
                   help=f"ruido ciego: sigma log-uniforme por parche en [{CIEGO_MIN:g}, "
                        f"{CIEGO_MAX:g}]; la validación sigue a --sigma")
    p.add_argument("--fraccion-borde", type=float, nargs="?", default=0.0,
                   const=FRACCION_BORDE, metavar="F",
                   help="fracción de cubos que cruzan el borde del cerebro (sola, "
                        f"{FRACCION_BORDE:g}), con la máscara erosionada al azar "
                        f"0–{EROSION_BORDE} vóxeles y la pérdida sólo adentro")
    p.add_argument("--meseta-desde", type=int, default=0,
                   help="la meseta mira sólo las evaluaciones QSM desde esta iteración")
    p.add_argument("--meseta", type=int, default=MESETA,
                   help="evaluaciones QSM seguidas sin récord que bajan el lr (0, sin meseta)")
    p.add_argument("--meseta-mitades", type=int, default=MESETA_MITADES,
                   help="cuántas veces puede bajar el lr la meseta antes de cortar la corrida")
    p.add_argument("--lr-bajada", type=float, default=LR_BAJADA,
                   help="lo que multiplica al lr cada bajada (meseta, --hitos y TRABADA)")
    p.add_argument("--qsm-target-std", type=float, nargs="+", default=list(QSM_TARGETS_COSMOS),
                   help="desviación de α·χ₀ en la máscara en la evaluación QSM de COSMOS; con "
                        "varios, cuenta el de menor NRMSE mínimo")
    p.add_argument("--qsm-target-std-sim2", type=float, nargs="+",
                   default=list(QSM_TARGETS_SIM2), help="los de Sim2")
    p.add_argument("--sonda-vram", action="store_true", help=OCULTA)
    p.add_argument("--vram-gb", type=float, default=VRAM_GB, help=OCULTA)
    p.add_argument("--sobreajuste", action="store_true", help=OCULTA)
    p.add_argument("--lote", type=int, default=LOTE, help=OCULTA)
    p.add_argument("--micro-lote", type=entero_o_auto, default=MICRO_LOTE, help=OCULTA)
    p.add_argument("--workers", type=int, default=WORKERS, help=OCULTA)
    p.add_argument("--mode", choices=MODES, default="rapido", help=OCULTA)
    p.add_argument("--sin-compilar", action="store_true", help=OCULTA)
    p.add_argument("--features", type=int, default=FEATURES, help=OCULTA)
    p.add_argument("--patch", type=int, default=PATCH_SIZE, help=OCULTA)
    p.add_argument("--eval-recorte", type=int, default=EVAL_RECORTE, help=OCULTA)
    p.add_argument("--data-root", default=DATA_ROOT, help=OCULTA)
    p.add_argument("--train-list", default=TRAIN_LIST, help=OCULTA)
    p.add_argument("--eval-list", default=EVAL_LIST, help=OCULTA)
    p.add_argument("--epocas", action=argparse.BooleanOptionalAction, default=True, help=OCULTA)
    p.add_argument("--log-every", type=int, default=LOG_CADA, help=OCULTA)
    p.add_argument("--eval-every", type=int, default=EVAL_CADA, help=OCULTA)
    p.add_argument("--guardar-cada", type=int, default=GUARDAR_CADA, help=OCULTA)
    p.add_argument("--seguimiento", choices=seguimiento.MODOS, default="online", help=OCULTA)
    p.add_argument("--wandb-proyecto", default=seguimiento.PROYECTO, help=OCULTA)
    p.add_argument("--qsm-datos", default=QSM_DATOS, help=OCULTA)
    p.add_argument("--qsm-sim2", default=QSM_SIM2, help=OCULTA)
    p.add_argument("--qsm-max-iter", type=int, default=QSM_MAX_ITER, help=OCULTA)
    p.add_argument("--qsm-datos-modelo", choices=QSM_DATOS_MODELOS, default="lineal", help=OCULTA)
    p.add_argument("--eval-qsm-cada", type=int, default=0, help=OCULTA)
    p.add_argument("--val-snr", type=float, nargs="*", default=VAL_SNR, help=OCULTA)
    p.add_argument("--hitos", type=int, nargs="*", default=[], help=OCULTA)
    p.add_argument("--meseta-psnr", action=argparse.BooleanOptionalAction, default=True,
                   help=OCULTA)
    p.add_argument("--fraccion-limpias", type=float, default=0.0, help=OCULTA)
    p.add_argument("--aug-signo", action="store_true", help=OCULTA)
    p.add_argument("--aug-ganancia", type=float, default=1.0, metavar="G",
                   help="ganancia relativa (sólo con --ciego): limpia y ruidosa por un g "
                        "log-uniforme en [1/G, G] y la pérdida por 1/g²; valida también a 1/G y G")
    p.add_argument("--guard", type=float, default=GUARD_3D, help=OCULTA)
    p.add_argument("--guard-ventana", type=int, default=GUARD_VENTANA, help=OCULTA)
    p.add_argument("--guard-seguidos", type=int, default=GUARD_SEGUIDOS, help=OCULTA)
    p.add_argument("--guard-respaldo", type=int, default=GUARD_RESPALDO_3D, help=OCULTA)
    p.add_argument("--guard-limpias", type=int, default=GUARD_LIMPIAS, help=OCULTA)
    p.add_argument("--guard-amp", type=float, default=float("inf"), help=OCULTA)
    p.add_argument("--trabada", choices=("responde", "avisa"), default="responde", help=OCULTA)
    p.add_argument("--pesos-adam", action=argparse.BooleanOptionalAction, default=True,
                   help=OCULTA)
    p.add_argument("--rampa", action=argparse.BooleanOptionalAction, default=True, help=OCULTA)
    p.add_argument("--checkpointing", action="store_true", help=OCULTA)
    return p


# --- LO QUE ARMA `main` Y LO QUE CAMBIA EN EL BUCLE ------------------------------------------

def corrida_nueva(iteraciones: int) -> SimpleNamespace:
    """Las cuentas de una corrida que empieza. Viajan en `estado-<it>.pth` (`guarda_estado` y
    `corrida_desde_estado`); `corte` no viaja."""
    return SimpleNamespace(
        traza=np.zeros((iteraciones, COLUMNAS), dtype=np.float64),
        history=[],                     # una entrada por validación
        best_psnr=0.0,
        mejor=None,                     # `best.pth`, para reponerlo al reanudar
        max_grad=0.0,                   # el mayor |g| desde el último log
        horas_previas=0.0,
        # El disyuntor (`rechaza_lote`, `respalda` y `rebobina` de train.py).
        escala=[],                      # los |g| aceptados que dan la mediana
        rechazos=0,
        seguidos=0,
        max_seguidos=0,
        respaldo=None,
        it_respaldo=0,
        rebobinados=0,
        limpias=0,                      # aceptadas seguidas
        descartadas=0,                  # iteraciones perdidas por rebobinar
        it_rebobinado=0,
        # Corrida TRABADA: la última validación sana y el sondeo.
        validado=None,
        it_validado=0,
        efectiva_validado=0,
        trabadas=0,
        sondeo=0,                       # lotes que le faltan al sondeo
        normas_sondeo=[],
        rampa=rampa_nueva(False),
        control=control_nuevo(),
        eventos=[],                     # para la entrada siguiente de `history`
        qsm_hist=[],                    # las filas de `qsm.jsonl`
        mejor_qsm=None,                 # `best_qsm.pth`
        meseta=meseta_nueva(),
        corte=None,                     # la iteración en que cortó la meseta
    )


# Las cuentas que viajan en el estado con su mismo nombre; las nuevas, un estado viejo puede no
# traerlas y quedan las de `corrida_nueva`.
CUENTAS = ("history", "best_psnr", "mejor", "max_grad", "escala", "rechazos", "seguidos",
           "max_seguidos", "limpias", "respaldo", "it_respaldo", "rebobinados", "descartadas",
           "it_rebobinado")
NUEVAS_DE_LA_CORRIDA = ("validado", "it_validado", "efectiva_validado", "trabadas", "sondeo",
                        "normas_sondeo", "rampa", "control", "eventos")


def corrida_desde_estado(estado: dict, iteraciones: int) -> SimpleNamespace:
    """La corrida tal como quedó en un `estado-<it>.pth`."""
    corrida = corrida_nueva(iteraciones)
    for clave in NUEVAS_DE_LA_CORRIDA:
        if clave in estado:
            setattr(corrida, clave, estado[clave])
    for clave in CUENTAS:
        setattr(corrida, clave, estado[clave])
    corrida.horas_previas = estado["horas"]
    corrida.traza[:estado["iteration"]] = estado["traza"]
    corrida.qsm_hist = estado.get("qsm", [])
    corrida.mejor_qsm = estado.get("mejor_qsm")
    corrida.meseta = estado.get("meseta") or meseta_nueva()
    return corrida


# --- PREPARACIÓN: LOS PASOS DE `main` --------------------------------------------------------

def completa_receta(args: argparse.Namespace) -> None:
    """Pone en `args` lo fijo de la receta, para que `config.json` y el estado lo digan y
    `--reanudar` rechace un estado entrenado con otro valor."""
    args.mascara_cerebro = True
    args.qsm_mu_cosmos, args.qsm_mu_sim2 = ((QSM_MU_COSMOS, QSM_MU_SIM2)
                                            if args.qsm_datos_modelo == "lineal" else
                                            (QSM_MU_NOLINEAL_COSMOS, QSM_MU_NOLINEAL_SIM2))
    args.qsm_mascara_cosmos = QSM_MASCARA_COSMOS
    # Sólo con ganancia: un estado con ganancia y sin la clave (la absoluta) se rechaza al reanudar.
    if args.aug_ganancia > 1:
        args.ganancia_relativa = True
    # Con otro --lote, la regla de raíz cuadrada de Adam (RECETA 3D); con LOTE, la receta exacta.
    k = args.lote / LOTE if args.lote >= 1 else 1.0   # un --lote < 1 lo rechaza revisa_banderas
    if args.lr is None:
        args.lr = LR * math.sqrt(k)
    if args.betas is None:
        args.betas = [1 - k * (1 - b) for b in BETAS]
    # T y λ iniciales, atados al paso de Adam ante un pico (CONTROLES APRENDIDOS); la regla no lo
    # mueve, así que con ella quedan los de la receta.
    delta = args.lr / math.sqrt(1 - args.betas[1])
    if args.t_init is None:
        args.t_init = 8 * delta
    if args.lambda_init is None:
        args.lambda_init = LAMBDA_INIT * (delta / DELTA_ADAM)
    args.clip, args.guard_abs = math.inf, math.inf
    ciego = args.__dict__.pop("ciego")
    args.sigma_min, args.sigma_max = (CIEGO_MIN, CIEGO_MAX) if ciego else (0.0, 0.0)
    args.sigma_log = ciego


def revisa_banderas(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Completa lo que depende de otras banderas y rechaza lo imposible antes de tocar nada."""
    # Con el mismo lote, un rechazo se repetiría siempre: sin cotas del disyuntor, épocas ni
    # meseta (porque-del-codigo, SOBREAJUSTE).
    if args.sobreajuste:
        args.guard = args.guard_abs = math.inf
        args.epocas, args.meseta, args.meseta_psnr = False, 0, False
    if args.lote < 1:
        parser.error(f"--lote {args.lote}: tiene que ser al menos 1")
    if args.pesos and args.reanudar:
        parser.error("--pesos y --reanudar: --reanudar sigue un estado entero (pesos, Adam, ruido, "
                     "meseta); --pesos parte de cero con los pesos de otro. Una de las dos")
    if args.pesos and not Path(args.pesos).is_file():
        parser.error(f"--pesos {args.pesos}: no existe")
    if not 0 <= args.fraccion_borde <= 1:
        parser.error(f"--fraccion-borde {args.fraccion_borde:g}: tiene que estar en [0, 1]")
    if not 0 <= args.fraccion_limpias < 1:
        parser.error(f"--fraccion-limpias {args.fraccion_limpias:g}: tiene que estar en [0, 1)")
    if not args.aug_ganancia >= 1:
        parser.error(f"--aug-ganancia {args.aug_ganancia:g}: g se sortea en [1/G, G], con G ≥ 1")
    if args.aug_ganancia > 1 and not args.sigma_log:
        parser.error("--aug-ganancia va con --ciego: con σ fijo, la ganancia relativa le quita a α "
                     "lo único que hace con esa red, mover el σ que ve")
    if not (args.lr > 0 and all(0 <= b < 1 for b in args.betas) and args.t_init > 0
            and args.lambda_init >= 0 and args.pasos >= 1 and 0 < args.lr_bajada < 1):
        parser.error("--lr y --t-inicial positivos, --betas en [0, 1), --lambda-inicial no "
                     "negativo, --pasos al menos 1 y --lr-bajada en (0, 1); con un --lote de más "
                     "de 10 veces 32, la regla de las betas deja β₁ fuera: pasar --betas")
    if args.meseta < 0 or args.meseta_mitades < 0 or args.meseta_desde < 0:
        parser.error("--meseta, --meseta-mitades y --meseta-desde no pueden ser negativos")
    if not args.meseta:
        args.meseta_psnr = False
    if args.meseta_desde and not args.meseta:
        parser.error("--meseta-desde ajusta la meseta: necesita --meseta N")
    if args.qsm_max_iter < 1:
        parser.error(f"--qsm-max-iter {args.qsm_max_iter}: tiene que ser al menos 1")
    if any(not (math.isfinite(s) and s > 0) for s in args.val_snr):
        parser.error(f"--val-snr {args.val_snr}: cada SNR tiene que ser positivo y finito")
    for bandera, lista in (("--qsm-target-std", args.qsm_target_std),
                           ("--qsm-target-std-sim2", args.qsm_target_std_sim2 or [])):
        for ts in lista:
            if not (math.isfinite(ts) and ts > 0):
                parser.error(f"{bandera} {ts}: tiene que ser positivo y finito")
        if len(set(lista)) < len(lista):
            parser.error(f"{bandera} {lista}: hay targets repetidos")
    if args.meseta and not (args.qsm_datos and all((Path(args.qsm_datos) / a).is_file()
                                                   for a in QSM_ARCHIVOS)):
        parser.error(f"--meseta {args.meseta} decide con el NRMSE QSM, y la evaluación QSM no "
                     f"tiene datos: faltan {' o '.join(QSM_ARCHIVOS)} en --qsm-datos "
                     f"{args.qsm_datos!r}")
    if args.seguimiento == "online" and (falta := seguimiento.falta_para_online()):
        parser.error(f"--seguimiento online: {falta}. Con --seguimiento auto la corrida sigue "
                     "offline")


def elige_micro_lote(parser: argparse.ArgumentParser, args: argparse.Namespace,
                     device: torch.device, mide_amp: bool) -> tuple[float, list[int], float]:
    """Deja en `args.micro_lote` el efectivo y devuelve (presupuesto en GiB, los micro-lotes, el
    pico predicho)."""
    # En CPU el presupuesto es --vram-gb: los tests no dependen de la máquina.
    total = (torch.cuda.get_device_properties(device).total_memory / 2 ** 30
             if device.type == "cuda" else None)
    presupuesto = args.vram_gb if total is None else min(args.vram_gb, total)
    if total is not None and presupuesto < total:
        # En una tarjeta compartida, mejor un OOM propio que pisar a otro proceso.
        torch.cuda.set_per_process_memory_fraction(presupuesto / total)
    pedido = args.micro_lote
    if pedido == "auto":
        try:
            args.micro_lote = micro_lote_auto(args.lote, args.patch, args.mode,
                                              args.checkpointing, presupuesto, mide_amp,
                                              args.features, args.pasos)
        except ValueError as e:
            parser.error(f"--micro-lote auto: {e}")
    elif args.micro_lote > args.lote:
        parser.error(f"--micro-lote {args.micro_lote} es mayor que --lote {args.lote}")
    tamanos = particion(args.lote, args.micro_lote)
    args.micro_lote = tamanos[0]   # el mayor trozo, que es lo que ocupa memoria
    predicha = vram_predicha(args.micro_lote, args.patch, args.mode, args.checkpointing, mide_amp,
                             args.features, args.pasos)
    print("dispositivo: " + (f"{torch.cuda.get_device_name(device)}, {total:.2f} GiB"
                             if total is not None else "cpu, sin memoria que medir")
          + f" | presupuesto {presupuesto:.2f} GiB, {presupuesto * (1 - MARGEN):.2f} útiles"
          + f" | micro-lote {args.micro_lote}" + (" (auto)" if pedido == "auto" else
                                                   f" (pedido {pedido})"
                                                   if pedido != args.micro_lote else "")
          + f", pico predicho {predicha:.2f} GiB", flush=True)
    return presupuesto, tamanos, predicha


def lee_estado(parser: argparse.ArgumentParser, args: argparse.Namespace,
               out: Path) -> tuple[dict | None, int]:
    """Con --reanudar, el estado y su iteración (si no, (None, 0)). Rechaza cambiar la receta, y el
    calendario fuera de una rama; otro micro-lote pasa con un AVISO."""
    if not args.reanudar:
        return None, 0
    estado = torch.load(args.reanudar, weights_only=False,
                        map_location=None if torch.cuda.is_available() else "cpu")
    rama = Path(args.reanudar).resolve().parent != out.resolve()
    libres = LIBRES | RETIRADAS | (CALENDARIO if rama else set())
    ahora = vars(args)
    # Una bandera que el estado no trae vale su default, o el de ANTES_DE_LA_BANDERA; lo fijo de
    # `completa_receta` no tiene default, así que un estado sin `mascara_cerebro` se rechaza.
    distintas = sorted(k for k in estado["args"].keys() | ahora.keys()
                       if k not in libres
                       and estado["args"].get(k, ANTES_DE_LA_BANDERA.get(
                           k, parser.get_default(k))) != ahora.get(k))
    if distintas:
        parser.error(f"--reanudar: cambian {distintas}; "
                     + ("una rama sólo puede cambiar el calendario: --hitos, --meseta, "
                        "--meseta-mitades, --meseta-desde, --meseta-psnr y --lr-bajada" if rama else
                        "seguir en el mismo --out no puede cambiar la receta (otro --micro-lote "
                        "sí, con un AVISO)"))
    it0 = estado["iteration"]
    if args.iterations < it0:
        parser.error(f"--iterations {args.iterations} es menor que la del estado, {it0}")
    cambia_qsm = [f"{k} {estado['args'].get(k, v)} → {ahora[k]}"
                  for k, v in EVALUACION_ANTES.items() if estado["args"].get(k, v) != ahora[k]]
    if cambia_qsm:
        print("AVISO: la evaluación QSM cambia respecto del estado (" + ", ".join(cambia_qsm)
              + "): los NRMSE de antes y de después no se comparan, y la meseta y best_qsm.pth "
              "comparan los de los dos lados", flush=True)
    if estado["args"]["micro_lote"] != args.micro_lote:
        cambia = ["el orden de suma del gradiente"]
        if args.sigma_max > 0 or args.fraccion_limpias > 0 or args.patch ** 3 % 16:
            cambia.append("el ruido de cada parche")
        if math.isfinite(args.guard_amp):
            cambia.append("la amplificación adjunta que mira --guard-amp")
        print(f"AVISO: el micro-lote pasa de {estado['args']['micro_lote']} a "
              f"{args.micro_lote}. Cambia " + ", ".join(cambia[:-1])
              + (" y " if len(cambia) > 1 else "") + cambia[-1] + ": desde acá la corrida "
              "no es bit a bit la que hubiera seguido, y la columna 10 de la traza mide "
              f"micro-lotes de {args.micro_lote}", flush=True)
    return estado, it0


def arma_modelo(parser: argparse.ArgumentParser, args: argparse.Namespace, config: dict,
                device: torch.device, estado: dict | None) -> VNet3D:
    """La VNet3D con los pesos del estado o de --pesos, y `R.grad` compilado."""
    model = VNet3D(config, efficient=args.checkpointing).to(device)
    if estado is not None:
        model.load_state_dict(estado["model"])
    elif args.pesos:
        model.load_state_dict(torch.load(args.pesos, map_location=device,
                                         weights_only=False)["model"], strict=True)
        print(f"pesos de {args.pesos} (iteración 0)", flush=True)
    if not args.sin_compilar:
        if device.type != "cuda":
            parser.error("torch no ve ninguna GPU (torch.cuda.is_available() es False): revisar "
                         "el driver con nvidia-smi (CUDA 13 pide 580 o más). En CPU, sólo para "
                         "probar, --sin-compilar")
        # El método y no el módulo, como en `train.py`: el state_dict queda sin `_orig_mod.`.
        model.R.grad = torch.compile(model.R.grad, dynamic=False)
        # Trozos desiguales son dos formas más en la caché de dynamo.
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 16)
    return model


def carga_adam(opt: torch.optim.Optimizer, ruta: str, device: torch.device) -> str:
    """Carga en `opt` el Adam de `ruta` si es de los mismos parámetros (si no, queda nuevo) y
    devuelve qué pasó, para el log."""
    # En CPU: `load_state_dict` lleva los momentos al dispositivo de cada parámetro.
    fuente = torch.load(ruta, map_location="cpu", weights_only=False).get("optimizer")
    if fuente is None:
        return "Adam nuevo: el archivo no trae `optimizer` (best_qsm.pth no lo lleva)"
    grupos = fuente.get("param_groups", [])
    if [len(g["params"]) for g in grupos] != [len(g["params"]) for g in opt.param_groups]:
        return "Adam nuevo: el `optimizer` del archivo es de otros parámetros"
    propios = [p for g in opt.param_groups for p in g["params"]]
    for i, (indice, p) in enumerate(zip((j for g in grupos for j in g["params"]), propios)):
        momentos = fuente["state"].get(indice)
        if momentos is None or momentos["exp_avg"].shape != p.shape:
            return f"Adam nuevo: el parámetro {i} del `optimizer` del archivo no es el del modelo"
    betas = [g["betas"] for g in opt.param_groups]
    opt.load_state_dict(fuente)
    # Las betas, las de la corrida (`load_state_dict` adopta las del archivo).
    for grupo, b in zip(opt.param_groups, betas):
        grupo["betas"] = b
    paso = fuente["state"][grupos[0]["params"][0]]["step"]
    return f"Adam del archivo (paso {int(paso)})"


def lotes_por_epoca(train_set: PatchDataset3D, lote: int, workers: int, device):
    """Rinde lotes con un DataLoader por época, rehecho al agotarse; al reanudar empieza por lo que
    le falta a la época en curso."""
    P = train_set.parches_por_epoca
    epoca = train_set.offset // P
    while True:
        desde = max(epoca * P - train_set.offset, 0)
        hasta = min((epoca + 1) * P - train_set.offset, len(train_set))
        if desde >= hasta:
            return
        # Un generador propio: el global lo restaura la reanudación.
        yield from DataLoader(Subset(train_set, range(desde, hasta)), batch_size=lote,
                              shuffle=False, drop_last=True, num_workers=workers,
                              pin_memory=(device.type == "cuda"),
                              generator=torch.Generator().manual_seed(epoca))
        epoca += 1


def arma_entrenamiento(parser: argparse.ArgumentParser, args: argparse.Namespace, it0: int,
                       device: torch.device):
    """El dataset de parches y cómo se piden. Devuelve (dataset, loader, lote fijo de
    --sobreajuste), None donde no va. El parche `i` depende sólo de `(seed, offset + i)`."""
    archivos = [Path(args.data_root) / "images" / TRAIN_SPLIT / f"{Path(n).stem}.npy"
                for n in lee_lista(args.train_list)]
    if args.sobreajuste:
        archivos = archivos[:args.lote]
    rutas = [Path(args.data_root) / "mascaras" / TRAIN_SPLIT / f.name for f in archivos]
    faltan = [r.stem for r in rutas if not r.exists()]
    if faltan:
        herramienta = "datasets/mascaras_ldm100k3d.py"
        lista = f"--lista {args.train_list} --salida {args.data_root}"
        parser.error(f"faltan {len(faltan)} de {len(rutas)} máscaras de cerebro "
                     f"en {rutas[0].parent} (la primera, {faltan[0]}). Se generan en tres "
                     f"pasos, cada herramienta en su entorno (cómo armarlos, en el docstring "
                     f"de {herramienta}):\n"
                     f"  $H/deepbet/bin/python -I {herramienta} deepbet {lista}\n"
                     f"  $H/hdbet/bin/python -I {herramienta} hdbet {lista} "
                     f"--herramientas $H\n"
                     f"  .venv/bin/python {herramienta} combina {lista} "
                     f"--split {TRAIN_SPLIT}")
    # De a una: las 8 000 juntas serían ~39 GB, y el dataset guarda sólo las esquinas válidas.
    mascaras = (np.load(r) for r in rutas)
    train_set = PatchDataset3D(
        archivos, patch_size=args.patch,
        length=args.lote if args.sobreajuste else (args.iterations - it0) * args.lote,
        seed=args.seed * 100, offset=0 if args.sobreajuste else it0 * args.lote,
        signo=args.aug_signo, mascaras=mascaras,
        lote_epoca=args.lote if args.epocas else None,
        fraccion_borde=args.fraccion_borde,
    )
    esquinas = [e.size for e in train_set.esquinas]
    print(f"máscara de cerebro: {sum(e > 0 for e in esquinas)} de {len(esquinas)} volúmenes "
          f"con cubos de {args.patch}^3 a {train_set.margen_cerebro} vóxel o más del "
          f"borde; mediana {np.median(esquinas):.0f} esquinas por volumen", flush=True)
    if args.fraccion_borde > 0:
        bordes = [b.size for b in train_set.bordes]
        print(f"cubos de borde: el {100 * args.fraccion_borde:g} % de los parches, de "
              f"{sum(b > 0 for b in bordes)} volúmenes (mediana {np.median(bordes):.0f} "
              f"esquinas guardadas); {len(train_set.con_esquinas)} volúmenes en el sorteo",
              flush=True)
    if args.sobreajuste:
        return train_set, None, torch.stack([train_set[i] for i in range(args.lote)])
    if args.epocas:
        por_epoca = train_set.parches_por_epoca // args.lote
        print(f"épocas: {por_epoca} iteraciones por época ({train_set.parches_por_epoca} "
              f"volúmenes, un parche de cada uno); {args.iterations / por_epoca:.2f} épocas en "
              f"{args.iterations} iteraciones", flush=True)
        return train_set, lotes_por_epoca(train_set, args.lote, args.workers, device), None
    persistentes = ({"persistent_workers": True, "prefetch_factor": 2} if args.workers else {})
    loader = DataLoader(train_set, batch_size=args.lote, shuffle=False, drop_last=True,
                        num_workers=args.workers, pin_memory=(device.type == "cuda"),
                        **persistentes)
    return train_set, loader, None


def arma_validacion(parser: argparse.ArgumentParser, args: argparse.Namespace):
    """Los volúmenes de validación con sus máscaras de cerebro; si falta una, error antes de tocar
    --out."""
    mascaras_eval = Path(args.data_root) / "mascaras" / EVAL_SPLIT
    sujetos_eval = [Path(n).stem for n in lee_lista(args.eval_list)]
    faltan_eval = [s for s in sujetos_eval if not (mascaras_eval / f"{s}.npy").is_file()]
    if faltan_eval:
        parser.error(f"faltan {len(faltan_eval)} de {len(sujetos_eval)} máscaras de validación "
                     f"en {mascaras_eval} (la primera, {faltan_eval[0]}): la red sólo ve cerebro "
                     "y `best.pth` se elige con el PSNR ahí. Se generan como las de "
                     f"entrenamiento, con --lista {args.eval_list} y --split {EVAL_SPLIT} "
                     "(docstring de datasets/mascaras_ldm100k3d.py)")
    return VolumeDataset3D.from_root(args.data_root, EVAL_SPLIT, recorte=args.eval_recorte,
                                     names=sujetos_eval, mascaras=mascaras_eval)


def prepara_salida(piezas, corrida) -> str | None:
    """Deja `--out` como lo describe el estado del que se sigue (o vacío): un checkpoint ajeno se
    aparta, no se borra; `estado.json` se borra. Devuelve el commit del código."""
    out, args = piezas.out, piezas.args
    out.mkdir(parents=True, exist_ok=True)
    (out / "estado.json").unlink(missing_ok=True)
    commit = commit_git()
    (out / "config.json").write_text(json.dumps({**vars(args), "commit": commit}, indent=2))
    (out / "history.json").write_text(json.dumps(corrida.history, indent=2))
    (out / "qsm.jsonl").unlink(missing_ok=True)
    if corrida.qsm_hist:
        (out / "qsm.jsonl").write_text("".join(json.dumps(fila) + "\n"
                                               for fila in corrida.qsm_hist))
    guarda_traza(out / "traza.npy", corrida.traza[:piezas.it0])
    aparta(out / "last.pth", corrida.history[-1] if corrida.history else None)
    for nombre, vigente in (("best.pth", corrida.mejor), ("best_qsm.pth", corrida.mejor_qsm)):
        aparta(out / nombre, vigente)
        if vigente is not None and not (out / nombre).exists():
            guarda_pth(vigente, out / nombre)
    return commit


def imprime_arranque(piezas, corrida) -> None:
    """Las líneas del log que dicen qué va a correr."""
    args = piezas.args
    ruido = ((f"sigma~logU({args.sigma_min:g}, {args.sigma_max:g})" if args.sigma_log
              else f"sigma~U({args.sigma_min:g}, {args.sigma_max:g})") if args.sigma_max > 0
             else f"sigma={args.sigma:g}")
    if args.fraccion_limpias > 0:
        ruido += f", {100 * args.fraccion_limpias:g} % de parches limpios"
    trozos = (f"{len(piezas.tamanos)}x{args.micro_lote}" if len(set(piezas.tamanos)) == 1
              else "+".join(map(str, piezas.tamanos)))
    print(f"parámetros: {sum(q.numel() for q in piezas.model.parameters()):,} | "
          f"lote {args.lote} = {trozos} de {args.patch}^3 | "
          f"modo {args.mode} | datos {args.data_root} ({len(piezas.train_set.volumes)} vols, "
          f"{len(piezas.eval_set)} de eval a {args.eval_recorte}^3) | hitos lr {piezas.hitos}"
          + (f" y de meseta {corrida.meseta['hitos']}" if corrida.meseta["hitos"] else "") + " | "
          f"lr={args.lr:g} | betas={args.betas[0]:g}, {args.betas[1]:g} | S={args.pasos} | "
          f"T_init={args.t_init:g} | lambda_init={args.lambda_init:g} | {ruido} | "
          f"cubos de borde {100 * args.fraccion_borde:g} % | "
          f"signo={args.aug_signo} | ganancia relativa en [1/{args.aug_ganancia:g}, "
          f"{args.aug_ganancia:g}] | "
          f"clip={args.clip:g} | "
          f"guard={args.guard:g}x mediana({args.guard_ventana}) | abs={args.guard_abs:g} | "
          f"rebobina a los {args.guard_seguidos} seguidos | respaldo tras "
          f"{args.guard_limpias} limpias, cada {args.guard_respaldo} con el relativo armado | "
          f"guard_amp={args.guard_amp:g}"
          + ("  [checkpointing]" if args.checkpointing else "")
          + (f"  [reanuda {args.reanudar}]" if args.reanudar else ""), flush=True)
    qsm_cuando = ("en cada validación" if args.eval_qsm_cada <= 0 else
                  f"en las validaciones múltiplo de {args.eval_qsm_cada} y en la última")
    print(f"validación: cada {args.eval_every} iteraciones y en la última, en el cerebro"
          + " | QSM " + (f"{qsm_cuando}, COSMOS "
                         f"{'x'.join(map(str, piezas.cosmos['chi'].shape))} de "
                         f"{args.qsm_datos} (término {args.qsm_datos_modelo}, máscara "
                         f"{args.qsm_mascara_cosmos}, μ "
                         f"{args.qsm_mu_cosmos:g}), hasta {args.qsm_max_iter} iteraciones de ADMM "
                         f"con target_std {', '.join(map('{:g}'.format, args.qsm_target_std))}"
                         if piezas.cosmos is not None else "apagada")
          + (f" | Sim2 con μ {args.qsm_mu_sim2:g} y target_std "
             + ", ".join(map("{:g}".format, args.qsm_target_std_sim2 or args.qsm_target_std))
             if piezas.sim2 is not None else ""),
          flush=True)
    print(f"disyuntor ante una corrida TRABADA: "
          + ("vuelve a la última validación sana (PSNR a ≤ "
             f"{TOLERANCIA_PSNR:g} dB del mejor), lr/{1 / args.lr_bajada:g} (cuenta como mitad de la meseta) y "
             f"sondea {SONDEO} lotes sin paso para rearmar la ventana"
             if args.trabada == "responde" else "sólo avisa")
          + f" | control en caliente: {piezas.out / CONTROL}", flush=True)
    if corrida.rampa["activa"]:
        print(f"re-entrenar: lr en rampa desde lr·{corrida.rampa['factor']:g} = "
              f"{args.lr * corrida.rampa['factor']:.2e}, ×2 tras cada validación sana (sin "
              f"rebobinados, rechazos ≤ {100 * RAMPA_RECHAZOS:g} %, PSNR a ≤ "
              f"{TOLERANCIA_PSNR:g} dB del mejor) hasta {args.lr:.2e}; mientras sube, la meseta no "
              "cuenta las evaluaciones sin récord", flush=True)
    c = corrida.control
    if c != control_nuevo():
        print(f"control heredado del estado: {c}", flush=True)
    print("best_qsm.pth: " + ("el de menor NRMSE QSM mínimo del ADMM, el de su mejor iteración"
                              if piezas.cosmos is not None else "no se busca (sin COSMOS)")
          + (f" | hereda el del estado, de la {corrida.mejor_qsm['iteration']}"
             if corrida.mejor_qsm else ""), flush=True)
    if args.meseta:
        m = corrida.meseta
        print(f"meseta: lr/{1 / args.lr_bajada:g} si el NRMSE QSM mínimo del ADMM no baja del mejor"
              + (" ni el PSNR de la validación sube del suyo" if args.meseta_psnr else "")
              + f" en {args.meseta} evaluaciones QSM seguidas, hasta {args.meseta_mitades} veces; "
              "la meseta siguiente corta"
              + (f"; mira desde la {args.meseta_desde}" if args.meseta_desde else "")
              + (f" | hereda {len(m['hitos'])} mitades y el mejor, {m['mejor']:.2f} % "
                 f"de la {m['it_mejor']}" if m["mejor"] is not None else ""), flush=True)
    if args.sobreajuste:
        print(f"sobreajuste: el mismo lote de {args.lote} parches, de "
              f"{len(piezas.train_set.volumes)} volúmenes, con el mismo ruido en cada iteración, "
              "y sin las cotas del disyuntor: un rechazo se repetiría igual en cada iteración",
              flush=True)


def abre_seguimiento(parser: argparse.ArgumentParser, piezas, commit: str | None):
    """La corrida de W&B, o None. Va después de `iter(loader)`, para no forkear los workers con
    los hilos de wandb vivos."""
    args = piezas.args
    run = seguimiento.abre(piezas.out, {**vars(args), "commit": commit}, modo=args.seguimiento,
                           proyecto=args.wandb_proyecto, nombre=piezas.out.resolve().name,
                           padre=args.reanudar, desde=piezas.it0)
    if args.seguimiento == "no":
        print("seguimiento: sin W&B (--seguimiento no)", flush=True)
    elif args.seguimiento == "online" and run is None:
        parser.error("--seguimiento online: W&B no abrió (el motivo, en la línea «seguimiento:» "
                     "de arriba). Con --seguimiento auto la corrida sigue offline")
    return run


def restaura_generadores(estado: dict) -> None:
    """Los generadores global y de CUDA del estado. Va después de `iter(loader)`, que sortea una
    semilla del global."""
    torch.set_rng_state(estado["rng_cpu"])
    if torch.cuda.is_available() and len(estado["rng_cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(estado["rng_cuda"])


# --- EL BUCLE Y SUS PASOS --------------------------------------------------------------------

def gradiente_del_lote(piezas, mide_corr: bool) -> tuple:
    """Forward y backward del lote por micro-lotes; el gradiente queda acumulado. Devuelve (pérdida,
    |g| del primer micro-lote, suma de los σ, ‖p_0‖ y ‖p_S‖ con --guard-amp, `corr`)."""
    args, model, device = piezas.args, piezas.model, piezas.device
    acumulacion = len(piezas.tamanos)
    piezas.opt.zero_grad(set_to_none=True)
    perdida = torch.zeros((), device=device)
    p0, pS = torch.zeros((), device=device), torch.zeros((), device=device)
    suma_sigma = 0.0
    lote = piezas.lote_fijo if args.sobreajuste else next(piezas.lotes)
    for i, trozo in enumerate(torch.split(lote, piezas.tamanos)):
        # El peso del trozo en la media: con trozos iguales, un entero exacto (MICRO-LOTES).
        veces = args.lote / len(trozo)
        # Con cubos de borde, el canal 1 es la máscara M y la limpia ya viene como M·(limpia − c).
        mascara = None
        if args.fraccion_borde > 0:
            trozo, mascara = trozo[:, :1], trozo[:, 1:]
        if args.sigma_max > 0 or args.fraccion_limpias > 0:
            bajo, alto = ((args.sigma_min, args.sigma_max) if args.sigma_max > 0
                          else (args.sigma, args.sigma))
            noisy, sigmas = add_noise_ciego(trozo, bajo, alto, piezas.noise_gen, NOISE_SCALE,
                                            log=args.sigma_log,
                                            fraccion_limpias=args.fraccion_limpias)
            suma_sigma += float(sigmas.sum())
        else:
            noisy = add_noise(trozo, args.sigma, piezas.noise_gen, NOISE_SCALE)
            suma_sigma += args.sigma * len(trozo)
        forma, peso = (-1,) + (1,) * (trozo.dim() - 1), None
        if args.aug_ganancia > 1:
            # Ganancia relativa: limpia y ruidosa por el mismo g (mismo SNR) y la pérdida por 1/g²
            # (RUIDO CIEGO Y AUMENTOS).
            log_g = math.log(args.aug_ganancia)
            g = torch.exp((2 * torch.rand(len(trozo), generator=piezas.noise_gen) - 1) * log_g)
            trozo, noisy = trozo * g.view(forma), noisy * g.view(forma)
            peso = g.pow(-2).to(device)
        if mascara is not None:
            noisy = noisy * mascara   # ruido sólo adentro, como M·(α·χ) en el ADMM
            mascara = mascara.to(device, non_blocking=True)
        noisy = noisy.to(device, non_blocking=True)
        clean = trozo.to(device, non_blocking=True)
        if piezas.mide_amp:
            noisy.requires_grad_(True)

        with torch.autocast(device.type, dtype=piezas.mode["amp"],
                            enabled=piezas.mode["amp"] is not None):
            states = model(noisy, noisy)
            error = states[-1].float() - clean.float()
            loss = (error if mascara is None else error * mascara).pow(2).flatten(1).sum(1)
            loss = (loss if peso is None else loss * peso).mean()

        (loss / veces).backward()
        perdida += loss.detach() / veces
        # Sólo lee `.grad`, sin cambiar los bits; ×veces, la norma como si fuera el lote.
        if i == 0:
            g_micro = veces * get_total_norm(
                [q.grad for q in model.parameters() if q.grad is not None]).item()
        if piezas.mide_amp:
            p0 += noisy.grad.norm() / acumulacion
            r = states[-1].detach().float() - clean.float()
            r = r if peso is None else r * peso.view(forma)
            r = r if mascara is None else r * mascara
            pS += 2 * r.norm() / (args.lote * acumulacion)

    # Cuánto movieron los S pasos la imagen, relativo al ruido (~1 es denoising sano).
    corr = math.nan
    if mide_corr:
        with torch.no_grad():
            corr = ((states[-1] - states[0]).norm() / (noisy - clean).norm()).item()
    return perdida, g_micro, suma_sigma, p0, pS, corr


def alerta(piezas, titulo: str, texto: str) -> None:
    """Al log y, con seguimiento, como alerta de W&B."""
    print(f"    ALERTA: {titulo}: {texto}", flush=True)
    seguimiento.alerta(piezas.run, titulo, texto)


def anota_evento(piezas, corrida, it: int, tipo: str, **datos) -> None:
    """Un cambio del lr o del disyuntor fuera del calendario, a `history` y a W&B."""
    corrida.eventos.append({"it": it, "tipo": tipo, **datos})
    seguimiento.registra(piezas.run, {f"eventos/{tipo}": 1}, it)


def mitad_extra(piezas, corrida, it: int) -> str:
    """lr/2 desde `it + 1` como un hito más de la meseta, si le quedan mitades. Devuelve qué
    pasó, para el log."""
    hitos, tope = corrida.meseta["hitos"], piezas.args.meseta_mitades
    if len(hitos) >= tope:
        return (f"sin mitades que gastar ({len(hitos)} de {tope}): el lr queda, y la meseta corta "
                "en su próxima meseta")
    hitos.append(it)
    return f"lr/{1 / piezas.args.lr_bajada:g} desde la {it + 1} (mitad {len(hitos)} de {tope})"


def responde_trabada(piezas, corrida, it: int) -> None:
    """Tras el rebobinado de una corrida TRABADA: vuelve a la última validación sana, parte el lr y
    sondea SONDEO lotes sin paso (porque-del-codigo, CORRIDA TRABADA)."""
    if corrida.validado is not None:
        # `rebobina` copia lo que restaura: compartir `validado` con el respaldo es seguro.
        rebobina(piezas.model, piezas.opt, corrida.validado, corrida.escala)
        corrida.respaldo, corrida.it_respaldo = corrida.validado, corrida.it_validado
        corrida.descartadas = it - corrida.efectiva_validado
        donde = f"vuelve al estado de la validación sana de la it {corrida.it_validado}"
    else:
        donde = (f"sin validación sana todavía: se queda en el respaldo de la it "
                 f"{corrida.it_respaldo}")
    lr = mitad_extra(piezas, corrida, it)
    corrida.trabadas += 1
    corrida.sondeo, corrida.normas_sondeo = SONDEO, []
    corrida.seguidos = corrida.limpias = 0
    print(f"[{it:6d}] SE DESTRABA ({corrida.trabadas}.ª vez): {donde}; {lr}; sondea {SONDEO} "
          "lotes sin paso para rearmar la ventana", flush=True)
    alerta(piezas, "corrida destrabada", f"en la it {it}: {donde}; {lr}")
    anota_evento(piezas, corrida, it, "trabada", vuelve_a=corrida.it_respaldo, lr=lr)


def sondea(piezas, corrida, it: int, gnorm: float) -> float:
    """Una iteración del sondeo: anota ‖g‖ sin dar paso; al último, la ventana del relativo pasa a
    ser esas normas repetidas. Devuelve la mediana de la ventana vigente."""
    if math.isfinite(gnorm):
        corrida.normas_sondeo.append(gnorm)
    corrida.sondeo -= 1
    if corrida.sondeo == 0:
        normas, ventana = corrida.normas_sondeo, piezas.args.guard_ventana
        antes = float(np.median(corrida.escala)) if corrida.escala else math.nan
        if normas:
            corrida.escala[:] = (normas * -(-ventana // len(normas)))[:ventana]
            print(f"[{it:6d}] SONDEO: mediana de {len(normas)} lotes {np.median(normas):.1f} "
                  f"(la ventana tenía {antes:.1f}): ventana rearmada", flush=True)
        else:
            corrida.escala.clear()
            print(f"[{it:6d}] SONDEO: ningún lote finito; la ventana se vacía y el relativo se "
                  "arma con las próximas aceptadas", flush=True)
        corrida.normas_sondeo = []
    return float(np.median(corrida.escala)) if corrida.escala else math.nan


def aplica_disyuntor(piezas, corrida, it: int, rechazado: bool, gnorm: float, centro: float,
                     amp: float, perdida: torch.Tensor) -> bool:
    """Tras el paso: cuenta el rechazo, rebobina tras --guard-seguidos, refresca el respaldo y
    responde a una corrida TRABADA (DISYUNTOR EN 3D). Devuelve si rebobinó."""
    args = piezas.args
    if not rechazado:
        corrida.seguidos = 0
        corrida.limpias += 1
        # Sin el relativo armado una aceptada es sólo una finita: el respaldo no se refresca.
        armado = (math.isfinite(guard_vigente(args, corrida.control))
                  and len(corrida.escala) >= args.guard_ventana)
        if corrida.limpias >= args.guard_limpias and (
                corrida.respaldo is None
                or (armado and it - corrida.it_respaldo >= args.guard_respaldo)):
            corrida.respaldo = respalda(piezas.model, piezas.opt, corrida.escala)
            corrida.it_respaldo = it
        return False
    corrida.rechazos += 1
    corrida.seguidos, corrida.limpias = corrida.seguidos + 1, 0
    corrida.max_seguidos = max(corrida.max_seguidos, corrida.seguidos)
    if corrida.respaldo is not None and 0 < args.guard_seguidos <= corrida.seguidos:
        rebobina(piezas.model, piezas.opt, corrida.respaldo, corrida.escala)
        # Segundo rebobinado seguido al mismo respaldo.
        trabada = corrida.it_rebobinado > corrida.it_respaldo
        # Lo hecho desde el respaldo, sin contar dos veces lo que ya descartó un rebobinado.
        corrida.descartadas += min(it - corrida.it_respaldo, it - corrida.it_rebobinado)
        corrida.it_rebobinado = it
        corrida.rebobinados, corrida.seguidos = corrida.rebobinados + 1, 0
        print(f"[{it:6d}] REBOBINADO a la it {corrida.it_respaldo} "
              f"({corrida.rebobinados} en lo que va) |g|={gnorm:.3g}", flush=True)
        alerta(piezas, "rebobinado", f"{args.guard_seguidos} rechazos seguidos en la it {it}; "
               f"vuelve a la it {corrida.it_respaldo}")
        if trabada:
            alerta(piezas, "TRABADA", f"dos rebobinados seguidos al respaldo de la it "
                   f"{corrida.it_respaldo} (en la {it})"
                   + (". Si sigue, se relanza con otra semilla" if args.trabada == "avisa"
                      else ""))
            if args.trabada == "responde":
                responde_trabada(piezas, corrida, it)
        return True
    if corrida.seguidos <= 3 or corrida.seguidos % 1000 == 0:
        print(f"[{it:6d}] LOTE RECHAZADO |g|={gnorm:.1f} mediana={centro:.1f} "
              f"amp={amp:.3g} loss={perdida.item():.3f} (seguidos {corrida.seguidos})", flush=True)
    return False


def registra_progreso(piezas, corrida, it: int, perdida: torch.Tensor, corr: float, gnorm: float,
                      lr: float, t0: float, reloj: tuple[float, int]) -> None:
    """La línea de log de cada --log-every y sus métricas en W&B."""
    args, model = piezas.args, piezas.model
    eta = (time.time() - t0) / (it - piezas.it0) * (args.iterations - it) / 3600
    print(f"[{it:6d}/{args.iterations}] loss={perdida.item():8.3f} lr={lr:.2e} "
          f"T={model.T.item():.5f} lambda={model.lmbda.item():.5f} "
          f"|g|={gnorm:.1f} max|g|={corrida.max_grad:.3g} corr={corr:.3f} "
          f"rech={corrida.rechazos} reb={corrida.rebobinados} ef={it - corrida.descartadas} "
          f"({eta:.1f}h restantes)", flush=True)
    extra = {"train/grad_norm_max": corrida.max_grad,
             "train/s_por_it": (time.time() - reloj[0]) / (it - reloj[1])}
    if piezas.device.type == "cuda":
        extra["train/vram_pico_gib"] = torch.cuda.max_memory_allocated(piezas.device) / 2 ** 30
    if args.epocas:   # el eje x alternativo de W&B
        extra["train/epoca"] = it * args.lote / piezas.train_set.parches_por_epoca
    seguimiento.registra(piezas.run, seguimiento.metricas_traza(corrida.traza, it) | extra, it)


def valida_denoising(piezas, corrida, it: int, perdida: torch.Tensor):
    """La validación de denoising en el cerebro: `history.json`, `traza.npy`, `last.pth` y, si es
    la mejor, `best.pth`. Devuelve (la entrada de `history`, el PSNR)."""
    args, model, out = piezas.args, piezas.model, piezas.out
    model.eval()
    report = evaluate_denoising3d(model, piezas.eval_set, args.sigma, piezas.device,
                                  seed=SEMILLA_VAL, data_range=DATA_RANGE,
                                  noise_scale=NOISE_SCALE, amp=piezas.mode["amp"],
                                  devuelve_primero=piezas.run is not None)
    model.train()
    psnr = report["psnr_denoised"]
    entrada = {"iteration": it, "efectiva": it - corrida.descartadas, "psnr": psnr,
               "nrmse_pct": report["nrmse_denoised"],
               "T": model.T.item(), "lambda": model.lmbda.item()}
    if args.epocas:
        entrada["epoca"] = it * args.lote / piezas.train_set.parches_por_epoca
    if args.sobreajuste:
        # La pérdida suma C·P^3 valores por parche: dividida, es el MSE del lote fijo.
        mse = perdida.item() / (CHANNELS * args.patch ** 3)
        entrada["psnr_lote"] = 10 * math.log10(DATA_RANGE ** 2 / mse) if mse > 0 else math.inf
    # Sólo si hubo eventos, para que la entrada sin ellos sea la de siempre.
    if corrida.eventos:
        entrada["eventos"], corrida.eventos = corrida.eventos, []
    corrida.history.append(entrada)
    (out / "history.json").write_text(json.dumps(corrida.history, indent=2))

    guarda_traza(out / "traza.npy", corrida.traza[:it])
    payload = {"config": piezas.config, "model": model.state_dict(), "iteration": it,
               "psnr": psnr, "optimizer": piezas.opt.state_dict()}
    guarda_pth(payload, out / "last.pth")
    caida = corrida.best_psnr - psnr if corrida.best_psnr else 0.0
    if psnr > corrida.best_psnr:
        corrida.best_psnr = psnr
        guarda_pth(payload, out / "best.pth")
        corrida.mejor = copy.deepcopy(payload)   # `payload` apunta a los pesos vivos
    # La última validación sana, adonde vuelve una corrida TRABADA; un PSNR NaN no es sano.
    if psnr >= corrida.best_psnr - TOLERANCIA_PSNR:
        corrida.validado = respalda(model, piezas.opt, corrida.escala)
        corrida.it_validado, corrida.efectiva_validado = it, it - corrida.descartadas
    print(f"    eval PSNR en el cerebro {psnr:.3f} dB | NRMSE {entrada['nrmse_pct']:.2f} % "
          f"({report['num_volumenes']} vols)"
          + (f" | lote fijo {entrada['psnr_lote']:.3f} dB" if args.sobreajuste else "")
          + ("  *mejor*" if psnr == corrida.best_psnr else ""), flush=True)
    # Peor que la entrada ruidosa avisa aunque sea la primera validación.
    if psnr < report["psnr_noisy"]:
        alerta(piezas, "la red empeora la entrada", f"PSNR {psnr:.2f} dB en la it {it}, "
               f"contra {report['psnr_noisy']:.2f} dB de la ruidosa")
    elif caida >= CAIDA_PSNR and it > corrida.control["gracia_hasta"]:
        alerta(piezas, "PSNR de validación", f"{psnr:.2f} dB en la it {it}, "
               f"{caida:.1f} dB bajo el mejor")
    seguimiento.registra(piezas.run, {f"val/{k}": v for k, v in entrada.items()
                                      if k not in ("iteration", "efectiva", "T", "lambda",
                                                   "eventos")}, it)
    registra_lamina(piezas.run, "val/denoising", lambda: lamina_denoising(*report["primero"]),
                    it, f"{piezas.eval_set.files[0].stem}: limpia | ruidosa | salida | "
                        "5·|salida − limpia|, en [0, 1]")
    return entrada, psnr


def valida_niveles(piezas, corrida, it: int, entrada: dict) -> None:
    """--val-snr: la validación de denoising a otros SNR, a `history`, al log y a W&B; no elige."""
    args, model = piezas.args, piezas.model
    for snr in args.val_snr:
        model.eval()
        rep = evaluate_denoising3d(model, piezas.eval_set, DATA_RANGE / snr * NOISE_SCALE,
                                   piezas.device, seed=SEMILLA_VAL, data_range=DATA_RANGE,
                                   noise_scale=NOISE_SCALE, amp=piezas.mode["amp"],
                                   devuelve_primero=piezas.run is not None)
        model.train()
        m = {"psnr": rep["psnr_denoised"], "psnr_entrada": rep["psnr_noisy"],
             "nrmse_pct": rep["nrmse_denoised"], "nrmse_entrada_pct": rep["nrmse_noisy"]}
        clave = f"val_snr{snr:g}"
        entrada |= {f"{clave}_{k}": v for k, v in m.items()}
        print(f"    eval SNR {snr:g} en cerebro: PSNR {m['psnr_entrada']:.3f} → "
              f"{m['psnr']:.3f} dB | NRMSE {m['nrmse_entrada_pct']:.2f} → "
              f"{m['nrmse_pct']:.2f} %", flush=True)
        seguimiento.registra(piezas.run, {f"{clave}/{k}": v for k, v in m.items()}, it)
        registra_lamina(piezas.run, f"{clave}/denoising",
                        lambda: lamina_denoising(*rep["primero"]), it,
                        f"{piezas.eval_set.files[0].stem}, SNR {snr:g}: limpia | ruidosa | "
                        "salida | 5·|salida − limpia|, en [0, 1]")
    (piezas.out / "history.json").write_text(json.dumps(corrida.history, indent=2))


def valida_ganancias(piezas, corrida, it: int, entrada: dict) -> None:
    """--aug-ganancia: la validación con la entrada por g = 1/G y G, medida en la escala original
    (si la red es equivariante, da lo mismo que a g = 1); no elige."""
    args, model = piezas.args, piezas.model
    for g in (1 / args.aug_ganancia, args.aug_ganancia):
        model.eval()
        rep = evaluate_denoising3d(model, piezas.eval_set, args.sigma, piezas.device,
                                   seed=SEMILLA_VAL, data_range=DATA_RANGE,
                                   noise_scale=NOISE_SCALE, amp=piezas.mode["amp"], ganancia=g)
        model.train()
        m = {"psnr": rep["psnr_denoised"], "nrmse_pct": rep["nrmse_denoised"]}
        clave = f"val_g{g:.3g}"
        entrada |= {f"{clave}_{k}": v for k, v in m.items()}
        print(f"    eval ganancia {g:.3g} en cerebro: PSNR {rep['psnr_noisy']:.3f} → "
              f"{m['psnr']:.3f} dB | NRMSE {rep['nrmse_noisy']:.2f} → {m['nrmse_pct']:.2f} %",
              flush=True)
        seguimiento.registra(piezas.run, {f"{clave}/{k}": v for k, v in m.items()}, it)
    (piezas.out / "history.json").write_text(json.dumps(corrida.history, indent=2))


def valida_sim2(piezas, corrida, it: int) -> None:
    """La evaluación QSM en Sim2, a `qsm_sim2.jsonl` y a W&B; no elige checkpoints ni toca la
    meseta."""
    res, mejor = evalua_targets(piezas, piezas.sim2, piezas.args.qsm_mu_sim2,
                                piezas.args.qsm_target_std_sim2, FASE_POR_PPM_SIM2)
    r = res[mejor][0]
    fila, registro = fila_y_registro(res, mejor, "qsm_sim2")
    anota_jsonl(piezas.out / "qsm_sim2.jsonl",
                {"iteration": it, "efectiva": it - corrida.descartadas, **fila})
    imprime_targets("qsm Sim2", res, mejor, detalle=False)
    seguimiento.registra(piezas.run, registro, it)
    if "fallo" in r:
        return
    rotulo = f" (target {mejor:g})" if len(res) > 1 else ""
    registra_lamina(piezas.run, "qsm_sim2/reconstruccion",
                    lambda: lamina_qsm(r["chi"], piezas.sim2["chi"], piezas.sim2["mascara_eval"],
                                       orientacion=ORIENTACION_T1, chi0=r["chi0"]),
                    it, f"Sim2{rotulo}: GT | χ₀ sin red | reconstrucción | error, en la máscara, "
                        "±0.1 ppm")


def aplica_meseta(piezas, corrida, it: int, nrmse: float, psnr: float,
                  gracia: str = "") -> None:
    """Pasa la evaluación por `paso_meseta`, lo deja en el log y en W&B y marca el corte."""
    args, m = piezas.args, corrida.meseta
    accion = paso_meseta(m, nrmse, it, args.meseta, args.meseta_mitades,
                         psnr=psnr if args.meseta_psnr else None, gracia=bool(gracia))
    visto = ("ningún NRMSE finito" if m["mejor"] is None else
             f"{m['mejor']:.2f} % (la {m['it_mejor']})")
    if m.get("mejor_psnr") is not None:
        visto += f" ni subir de {m['mejor_psnr']:.3f} dB (la {m['it_mejor_psnr']})"
    if accion == "gracia":
        print(f"    meseta: sin récord, pero en gracia ({gracia}): no cuenta", flush=True)
    elif accion == "nula":
        que = "NRMSE mínimo" if not math.isfinite(nrmse) else "PSNR"
        print(f"    meseta: sin un {que} finito, esta evaluación no cuenta", flush=True)
    elif accion == "mitad":
        print(f"    meseta: {args.meseta} evaluaciones QSM sin bajar de {visto}: "
              f"lr/{1 / args.lr_bajada:g} desde la "
              f"{it + 1}, mitad {len(m['hitos'])} de {args.meseta_mitades}", flush=True)
    elif accion == "corte":
        corrida.corte = it
        print(f"    meseta: {args.meseta} evaluaciones QSM sin bajar de {visto} tras "
              f"{args.meseta_mitades} mitades del lr: la corrida se corta en la {it}",
              flush=True)
    seguimiento.registra(piezas.run, {"meseta/mitades": len(m["hitos"]),
                                      "meseta/sin_mejora": m["sin_mejora"]}
                         | ({} if m["mejor"] is None else
                            {"meseta/mejor_nrmse_min_pct": m["mejor"]})
                         | ({} if m.get("mejor_psnr") is None else
                            {"meseta/sin_mejora_psnr": m["sin_mejora_psnr"],
                             "meseta/mejor_psnr": m["mejor_psnr"]}), it)


def valida_qsm(piezas, corrida, it: int, psnr: float, gracia: str = "") -> None:
    """La evaluación QSM en COSMOS: `qsm.jsonl`, `best_qsm.pth` si es el menor NRMSE mínimo visto,
    la lámina y, con --meseta, la decisión sobre el lr."""
    args = piezas.args
    res, mejor = evalua_targets(piezas, piezas.cosmos, args.qsm_mu_cosmos,
                                fase_por_ppm=FASE_POR_PPM_COSMOS)
    r = res[mejor][0]
    fila_t, registro = fila_y_registro(res, mejor, "qsm")
    fila = {"iteration": it, "efectiva": it - corrida.descartadas, **fila_t}
    corrida.qsm_hist.append(fila)
    anota_jsonl(piezas.out / "qsm.jsonl", fila)
    imprime_targets("qsm", res, mejor, detalle=True)
    seguimiento.registra(piezas.run, registro, it)
    if "fallo" in r:
        return
    if r["iter_min"] == 0:
        alerta(piezas, "el ADMM devuelve χ0", f"en la it {it}, el mínimo del ADMM en COSMOS "
               f"({r['nrmse_min_pct']:.2f} %) es su iteración 0: la red no mejora la "
               "reconstrucción sin red")
    if r["nrmse_min_pct"] < (corrida.mejor_qsm["nrmse_min_pct"] if corrida.mejor_qsm
                             else math.inf):
        corrida.mejor_qsm = copy.deepcopy({
            "config": piezas.config, "model": piezas.model.state_dict(), "iteration": it,
            "psnr": psnr, "target_std": mejor,
            **{k: r[k] for k in ("nrmse_min_pct", "iter_min", "nrmse_final_pct",
                                 "iteraciones", "motivo")}})
        guarda_pth(corrida.mejor_qsm, piezas.out / "best_qsm.pth")
        print(f"    best_qsm.pth: NRMSE QSM mínimo {r['nrmse_min_pct']:.2f} % "
              f"(final {r['nrmse_final_pct']:.2f} %, motivo {r['motivo']}"
              + (f", target {mejor:g}" if len(res) > 1 else "") + "), el menor hasta ahora",
              flush=True)
    rotulo = f" (target {mejor:g})" if len(res) > 1 else ""
    registra_lamina(piezas.run, "qsm/reconstruccion",
                    lambda: lamina_qsm(r["chi"], piezas.cosmos["chi"],
                                       piezas.cosmos["mascara_eval"], chi0=r["chi0"]),
                    it, f"COSMOS{rotulo}: GT | χ₀ sin red | reconstrucción | error, en la "
                        "máscara, ±0.1 ppm")
    # Nunca la última: ya no hay lr que partir.
    if args.meseta and args.meseta_desde <= it < args.iterations:
        aplica_meseta(piezas, corrida, it, r["nrmse_min_pct"], psnr, gracia)


def aplica_rampa(piezas, corrida, it: int, psnr: float, entrada: dict) -> None:
    """Pasa la validación por `paso_rampa` y lo deja en el log, en `history` y en W&B."""
    r = corrida.rampa
    antes = r["factor"]
    accion = paso_rampa(r, it, corrida.rechazos, corrida.rebobinados, psnr, corrida.best_psnr)
    if accion == "nada":
        return
    entrada["rampa"] = {"accion": accion, "factor": r["factor"]}
    que = {"sube": "ventana sana: sube", "espera": "ventana no sana: el lr queda",
           "fin": "llegó al lr de la receta: termina", "agotada":
           f"{RAMPA_VALIDACIONES} validaciones sin llegar: termina donde está"}[accion]
    print(f"    RAMPA: {que}, factor {antes:g} → {r['factor']:g} (lr del calendario "
          f"×{r['factor']:g} desde la {it + 1})", flush=True)
    seguimiento.registra(piezas.run, {"lr/rampa": r["factor"]}, it)
    (piezas.out / "history.json").write_text(json.dumps(corrida.history, indent=2))


def valida(piezas, corrida, it: int, perdida: torch.Tensor) -> None:
    """Una validación: denoising, la rampa de --pesos y QSM con la cadencia de --eval-qsm-cada."""
    args = piezas.args
    entrada, psnr = valida_denoising(piezas, corrida, it, perdida)
    # Antes del paso de la rampa: esta evaluación corrió con el lr de la rampa.
    gracia = ("rampa del lr" if corrida.rampa["activa"] else
              f"control.json, hasta la {corrida.control['gracia_hasta']}"
              if it <= corrida.control["gracia_hasta"] else "")
    aplica_rampa(piezas, corrida, it, psnr, entrada)
    if args.val_snr:
        valida_niveles(piezas, corrida, it, entrada)
    if args.aug_ganancia > 1:
        valida_ganancias(piezas, corrida, it, entrada)
    # QSM al final: un corte a mitad del ADMM no pierde los archivos de la validación.
    toca_qsm = args.eval_qsm_cada <= 0 or it % args.eval_qsm_cada == 0 or it == args.iterations
    if piezas.cosmos is not None and toca_qsm:
        valida_qsm(piezas, corrida, it, psnr, gracia)
    if piezas.sim2 is not None and toca_qsm:
        valida_sim2(piezas, corrida, it)


def guarda_estado(piezas, corrida, it: int, t0: float) -> None:
    """`estado-<it>.pth`: todo lo que hace falta para seguir, bit a bit, desde esta iteración."""
    guarda_traza(piezas.out / "traza.npy", corrida.traza[:it])
    guarda_pth({
        "iteration": it, "config": piezas.config, "args": vars(piezas.args),
        "model": piezas.model.state_dict(), "optimizer": piezas.opt.state_dict(),
        **{clave: getattr(corrida, clave) for clave in CUENTAS + NUEVAS_DE_LA_CORRIDA},
        "traza": corrida.traza[:it].copy(), "qsm": corrida.qsm_hist,
        "mejor_qsm": corrida.mejor_qsm, "meseta": corrida.meseta,
        "noise_gen": piezas.noise_gen.get_state(),
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "horas": corrida.horas_previas + (time.time() - t0) / 3600,
    }, piezas.out / f"estado-{it:06d}.pth")


def lr_vigente(piezas, corrida, it: int) -> float:
    """El lr de la iteración `it`: el del calendario (con los hitos de la meseta) por el factor de
    la rampa y el de control.json."""
    args = piezas.args
    return (lr_en(it, piezas.hitos + corrida.meseta["hitos"], args.lr, args.lr_bajada)
            * corrida.rampa["factor"] * corrida.control["lr_factor"])


def lee_control(piezas, corrida, it: int) -> None:
    """Si control.json cambió, aplica lo pedido antes del lr y del disyuntor de `it`, y lo deja en
    el log, W&B y `eventos`. Lo que no vale es un AVISO; `lr_mitad` se consume."""
    ruta = piezas.out / CONTROL
    try:
        mtime = ruta.stat().st_mtime_ns
    except OSError:
        return
    if mtime == piezas.control_mtime:
        return
    piezas.control_mtime = mtime
    try:
        pedido = json.loads(ruta.read_text())
        if not isinstance(pedido, dict):
            raise ValueError("no es un objeto JSON")
    except Exception as e:
        print(f"[{it:6d}] AVISO: {ruta} no se pudo leer ({type(e).__name__}: {e}); no cambia "
              "nada", flush=True)
        return
    lr_antes = lr_vigente(piezas, corrida, it)
    try:
        cambios, avisos = aplica_control(corrida.control, corrida.meseta["hitos"], pedido, it)
    except Exception as e:
        print(f"[{it:6d}] AVISO: control.json no se pudo aplicar ({type(e).__name__}: {e}); no "
              "cambia nada", flush=True)
        return
    for aviso in avisos:
        print(f"[{it:6d}] AVISO: control.json: {aviso}", flush=True)
    if "lr_mitad" in pedido:
        resto = {k: v for k, v in pedido.items() if k != "lr_mitad"}
        try:
            temporal = ruta.with_suffix(".tmp")
            temporal.write_text(json.dumps(resto, indent=2) + "\n")
            temporal.replace(ruta)
            piezas.control_mtime = ruta.stat().st_mtime_ns
        except OSError as e:
            print(f"[{it:6d}] AVISO: no se pudo reescribir {ruta} sin lr_mitad ({e}): se aplicaría "
                  "otra vez si el archivo cambia", flush=True)
    if not cambios:
        return
    lr = lr_vigente(piezas, corrida, it)
    print(f"[{it:6d}] CONTROL: " + ", ".join(f"{k} {a} → {d}" for k, (a, d) in cambios.items())
          + f" | lr {lr_antes:.2e} → {lr:.2e}, guard "
          f"{guard_vigente(piezas.args, corrida.control):g}", flush=True)
    c = corrida.control
    seguimiento.registra(piezas.run, {"control/lr_factor": c["lr_factor"],
                                      "control/disyuntor": int(c["disyuntor"]),
                                      "control/guard": guard_vigente(piezas.args, c),
                                      "control/gracia_hasta": c["gracia_hasta"],
                                      "control/lr": lr}, it)
    anota_evento(piezas, corrida, it, "control",
                 **{k: d for k, (a, d) in cambios.items()})


def entrena(piezas, corrida, t0: float) -> None:
    """El bucle, hasta --iterations o hasta que corte la meseta (porque-del-codigo, BUCLE)."""
    args, model, opt = piezas.args, piezas.model, piezas.opt
    reloj = (t0, piezas.it0)   # desde dónde mide `train/s_por_it`
    for it in range(piezas.it0 + 1, args.iterations + 1):
        lee_control(piezas, corrida, it)
        # El lr sale del calendario en cada iteración: ningún estado trae un lr viejo.
        for grupo in opt.param_groups:
            grupo["lr"] = lr_vigente(piezas, corrida, it)
        if args.sobreajuste:
            piezas.noise_gen.manual_seed(args.seed * 100 + 1)
        perdida, g_micro, suma_sigma, p0, pS, corr = gradiente_del_lote(
            piezas, mide_corr=it % args.log_every == 0)

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip).item()
        amp = (p0 / pS).item() if piezas.mide_amp else float("nan")
        # El sondeo tras una corrida TRABADA no da paso ni pasa por el disyuntor.
        sondeando = corrida.sondeo > 0
        if sondeando:
            rechazado, centro = True, sondea(piezas, corrida, it, gnorm)
        else:
            rechazado, centro = rechaza_lote(gnorm, amp, corrida.escala,
                                             guard_vigente(args, corrida.control),
                                             args.guard_abs, args.guard_amp, args.guard_ventana)
        # loss T dT lambda dlambda |g| centro amp rechazado rebobinado |g|micro lr efectiva sigma
        # Las cinco primeras, antes del paso: los valores que produjeron esta pérdida.
        corrida.traza[it - 1, :5] = torch.stack((perdida, model.T.detach(), model.T.grad,
                                                 model.lmbda.detach(),
                                                 model.lmbda.grad)).cpu().numpy()
        lr = opt.param_groups[0]["lr"]
        if not rechazado:
            opt.step()
        model.project_()
        rebobinado = not sondeando and aplica_disyuntor(piezas, corrida, it, rechazado, gnorm,
                                                        centro, amp, perdida)
        corrida.traza[it - 1, 5:] = (gnorm, centro, amp, rechazado, rebobinado, g_micro, lr,
                                     it - corrida.descartadas, suma_sigma / args.lote)
        corrida.max_grad = max(corrida.max_grad, gnorm)

        if it % args.log_every == 0:
            registra_progreso(piezas, corrida, it, perdida, corr, gnorm, lr, t0, reloj)
            reloj = (time.time(), it)
            corrida.max_grad = 0.0
        if it % args.eval_every == 0 or it == args.iterations:
            valida(piezas, corrida, it, perdida)
            reloj = (time.time(), it)
        # Después de validar, para que el estado lleve su entrada de `history`.
        if args.guardar_cada and (it % args.guardar_cada == 0 or it == args.iterations
                                  or corrida.corte):
            guarda_estado(piezas, corrida, it, t0)
            reloj = (time.time(), it)
        del perdida, p0, pS
        # El único corte del bucle, y queda escrito en `estado.json`.
        if corrida.corte:
            break


def cierra(piezas, corrida, t0: float) -> None:
    """`estado.json` (la corrida terminó), la última línea del log y el cierre de W&B."""
    args = piezas.args
    hechas = corrida.corte or args.iterations
    peak = torch.cuda.max_memory_allocated() / 2**30 if piezas.device.type == "cuda" else 0.0
    horas = corrida.horas_previas + (time.time() - t0) / 3600
    final = {
        "terminada": True, "iteraciones_pedidas": args.iterations,
        "iteraciones_hechas": hechas, "iteracion_efectiva": hechas - corrida.descartadas,
        "corte": corrida.corte and {"motivo": "meseta del NRMSE QSM"
                                    + (" y del PSNR" if args.meseta_psnr else ""),
                                    "iteracion": corrida.corte,
                                    "mitades": len(corrida.meseta["hitos"])},
        "meseta": corrida.meseta if args.meseta or corrida.meseta["hitos"] else None,
        "mejor_psnr": corrida.best_psnr,
        "psnr_final": corrida.history[-1]["psnr"] if corrida.history else None,
        "rechazos": corrida.rechazos, "max_seguidos": corrida.max_seguidos,
        "rebobinados": corrida.rebobinados, "trabadas": corrida.trabadas,
        "rampa": None if corrida.rampa == rampa_nueva(False) else corrida.rampa,
        "control": corrida.control,
        "reanudada_de": args.reanudar, "horas": round(horas, 3),
        "vram_pico_gb": round(peak, 2), "vram_predicha_gb": round(piezas.predicha, 2),
        **resumen_qsm(corrida.qsm_hist),
        "best_qsm": corrida.mejor_qsm and {k: corrida.mejor_qsm.get(k) for k in RESUMEN_BEST_QSM}}
    (piezas.out / "estado.json").write_text(json.dumps(final, indent=2))
    print(f"\nmejor PSNR en el cerebro: "
          f"{corrida.best_psnr:.3f} dB | {horas:.2f} h | VRAM pico {peak:.2f} GiB "
          f"(predicho {piezas.predicha:.2f}) | lotes rechazados {corrida.rechazos} de {hechas} "
          f"(máx. seguidos {corrida.max_seguidos}) | rebobinados {corrida.rebobinados} | "
          f"iteración efectiva {hechas - corrida.descartadas}"
          + (f" | cortada por meseta en la {corrida.corte}, tras "
             f"{len(corrida.meseta['hitos'])} mitades del lr" if corrida.corte else "")
          + (f" | QSM: mejor NRMSE {final['qsm_nrmse_mejor_pct']:.2f} % en la "
             f"{final['qsm_iteracion_mejor']}, {final['qsm_fallos']} fallos"
             if final["qsm_nrmse_mejor_pct"] is not None else ""), flush=True)
    # Después de `estado.json`: online, cerrar puede tardar.
    seguimiento.resumen(piezas.run, final)
    seguimiento.cierra(piezas.run)


# --- MAIN ------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    """Arma la corrida, entrena y cierra. La semilla va antes del modelo, y los generadores se
    restauran después de arrancar el loader."""
    parser = opciones()
    args = parser.parse_args(argv)
    completa_receta(args)
    revisa_banderas(parser, args)
    mide_amp = math.isfinite(args.guard_amp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.sonda_vram and device.type != "cuda":
        parser.error("--sonda-vram mide el pico de memoria de una GPU y torch no ve ninguna "
                     "(torch.cuda.is_available() es False): correrla en la tarjeta de destino")
    presupuesto, tamanos, predicha = elige_micro_lote(parser, args, device, mide_amp)
    hitos = list(args.hitos)   # los de --hitos; los de la meseta van en `corrida.meseta`
    mode, out = MODES[args.mode], Path(args.out)

    estado, it0 = lee_estado(parser, args, out)
    prepara_backend(args.seed, mode)
    config = vnet_config3d(args.t_init, args.features, args.lambda_init, args.pasos)
    model = arma_modelo(parser, args, config, device, estado)
    if args.sonda_vram:
        sonda_vram(model, args, mode, presupuesto, out)
        return

    train_set, loader, lote_fijo = arma_entrenamiento(parser, args, it0, device)
    eval_set = arma_validacion(parser, args)
    cosmos = carga_qsm(args.qsm_datos, args.qsm_mascara_cosmos)
    if args.meseta and cosmos is None:
        parser.error(f"--meseta {args.meseta}: COSMOS no se pudo cargar de {args.qsm_datos} "
                     "(el AVISO de arriba), y sin evaluación QSM no hay NRMSE con qué decidir")
    sim2 = carga_sim2_o_aviso(args.qsm_sim2)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=tuple(args.betas))   # sin scheduler: `lr_vigente`
    noise_gen = torch.Generator(device="cpu").manual_seed(args.seed * 100 + 1)
    if estado is not None:
        opt.load_state_dict(estado["optimizer"])
        noise_gen.set_state(estado["noise_gen"])
        corrida = corrida_desde_estado(estado, args.iterations)
    else:
        corrida = corrida_nueva(args.iterations)
        if args.pesos:
            adam = (carga_adam(opt, args.pesos, device) if args.pesos_adam
                    else "Adam nuevo (--no-pesos-adam)")
            corrida.rampa = rampa_nueva(args.rampa)
            print(f"re-entrenar: {adam}; "
                  + ("lr en rampa" if args.rampa else "sin rampa (--no-rampa)"), flush=True)

    piezas = SimpleNamespace(
        args=args, device=device, mode=mode, out=out, it0=it0, hitos=hitos, tamanos=tamanos,
        predicha=predicha, mide_amp=mide_amp, config=config, model=model, opt=opt,
        noise_gen=noise_gen, train_set=train_set, lote_fijo=lote_fijo, eval_set=eval_set,
        cosmos=cosmos, sim2=sim2, lotes=None, run=None, control_mtime=None)
    commit = prepara_salida(piezas, corrida)
    imprime_arranque(piezas, corrida)
    # `iter(loader)` arranca los workers y sortea una semilla del generador global: antes de W&B y
    # de restaurar los generadores.
    piezas.lotes = iter(loader) if loader is not None else None
    piezas.run = abre_seguimiento(parser, piezas, commit)
    if estado is not None:
        restaura_generadores(estado)
        del estado

    t0 = time.time()
    entrena(piezas, corrida, t0)
    cierra(piezas, corrida, t0)


if __name__ == "__main__":
    main()
