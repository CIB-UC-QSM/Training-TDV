"""Seguimiento con Weights & Biases para `train3d.py`: una vista de `--out`, no otra fuente.

Nunca corta el entrenamiento: `abre` devuelve None si no puede, con None todo es no-op, y el primer
error de wandb apaga el seguimiento con un aviso. Con `modo="no"`, wandb ni se importa. El id de la
corrida vive en `<out>/seguimiento.json` (bloque final, IDENTIDAD).
"""

from __future__ import annotations

import importlib.util
import json
import math
import netrc
import os
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

__all__ = [
    "abre",
    "falta_para_online",
    "registra",
    "registra_imagenes",
    "resumen",
    "cierra",
    "metricas_traza",
]


# --- MODOS Y CREDENCIAL ----------------------------------------------------------------------
MODOS = ("auto", "online", "offline", "no")
PROYECTO = "training-tdv3d"
HOST = "https://api.wandb.ai"     # el de wandb cuando WANDB_BASE_URL no dice otro
INIT_TIMEOUT = 30.0               # segundos de `wandb.init`; el default de wandb es 90


def _hay_credencial() -> bool:
    """Si hay lo que wandb lee antes de preguntar: WANDB_API_KEY, WANDB_IDENTITY_TOKEN_FILE o el
    host en el .netrc. Sin red, sin prompt y sin importar wandb."""
    if os.environ.get("WANDB_API_KEY") or os.environ.get("WANDB_IDENTITY_TOKEN_FILE"):
        return True
    host = urlsplit(os.environ.get("WANDB_BASE_URL", HOST)).netloc
    ruta = Path(os.environ.get("NETRC", "~/.netrc")).expanduser()
    try:
        entrada = netrc.netrc(ruta).authenticators(host)
    except (OSError, netrc.NetrcParseError):
        return False
    # Sin password, wandb descarta la entrada y pregunta: contarla colgaría `auto` en el prompt.
    return entrada is not None and bool(entrada[2])


def _wandb_tiene_credencial(wandb) -> bool:
    """La misma pregunta, hecha a wandb sin prompt ni red: ve también el host de sus settings."""
    try:
        return bool(wandb.login(prompt=False, verify=False))
    except Exception:
        return False


def falta_para_online() -> str | None:
    """Qué falta para que `abre(modo="online")` abra (wandb instalado y una credencial), o None.
    Sin importar wandb, para preguntarlo antes de que el DataLoader forkee."""
    if importlib.util.find_spec("wandb") is None:
        return "wandb no está instalado (`uv sync` en la raíz del repo)"
    if not _hay_credencial():
        return "no hay credencial de W&B (`uv run wandb login`, o WANDB_API_KEY)"
    return None


def _modo(modo: str, previo: str | None) -> tuple[str, str]:
    """El modo efectivo ('online', 'offline' o 'no') y su porqué; `previo`, el de la corrida que
    se reabre. El orden de `auto`, en el bloque final (MODOS)."""
    if modo != "auto":
        return modo, f"modo {modo}"
    entorno = os.environ.get("WANDB_MODE", "").lower()
    if entorno in ("disabled", "offline", "dryrun", "online", "run"):
        efectivo = {"disabled": "no", "dryrun": "offline", "run": "online"}.get(entorno, entorno)
        return efectivo, f"WANDB_MODE={entorno}"
    if previo == "offline":
        return "offline", "la corrida que se reabre es offline"
    if not _hay_credencial():
        return "offline", "sin credencial: ni WANDB_API_KEY ni el host en ~/.netrc"
    return "online", "hay credencial"


# --- IDENTIDAD DE LA CORRIDA -----------------------------------------------------------------
ARCHIVO = "seguimiento.json"


def _lee_json(ruta: Path) -> dict | None:
    """El json de `ruta`, o None si no está o no se puede leer."""
    if not ruta.exists():
        return None
    try:
        return json.loads(ruta.read_text())
    except (OSError, ValueError) as e:
        print(f"seguimiento: {ruta} no se pudo leer ({type(e).__name__}: {e}); se abre otra "
              "corrida", flush=True)
        return None


def _escribe_json(ruta: Path, datos: dict) -> None:
    """A un temporal y después `replace`."""
    temporal = ruta.with_name(ruta.stem + ".tmp.json")
    temporal.write_text(json.dumps(datos, indent=2))
    temporal.replace(ruta)


def _identidad(out: Path, proyecto: str, nombre: str, grupo: str | None, padre,
               desde: int) -> tuple[dict, bool]:
    """Los datos de `seguimiento.json` para esta apertura, y si reabre la corrida que ya nombra
    (bloque final, IDENTIDAD)."""
    previo = _lee_json(out / ARCHIVO)
    datos = {"id": None, "proyecto": proyecto, "nombre": nombre, "grupo": grupo, "modo": None,
             "padre": None, "padre_id": None, "paso": desde, "descartadas": []}
    rama = padre is not None and Path(padre).resolve().parent != out.resolve()
    # Una rama en un `out` usado sigue su corrida sólo si sale del mismo estado.
    mismo_origen = not rama or (bool((previo or {}).get("padre"))
                                and Path(previo["padre"]).resolve() == Path(padre).resolve())
    if (previo and previo.get("proyecto") == proyecto and desde >= previo.get("paso", 0)
            and mismo_origen):
        return {**datos, **previo, "nombre": nombre, "grupo": grupo or previo.get("grupo")}, True
    if previo is not None:
        datos["descartadas"] = [i for i in previo.get("descartadas", []) + [previo.get("id")] if i]
        datos["grupo"] = grupo or previo.get("grupo")
    if rama:
        origen = Path(padre).resolve().parent
        tronco = _lee_json(origen / ARCHIVO) or {}
        datos["padre"], datos["padre_id"] = str(padre), tronco.get("id")
        datos["grupo"] = grupo or tronco.get("grupo") or tronco.get("nombre") or origen.name
    return datos, False


def abre(out_dir, config: dict | None = None, *, modo: str = "auto", proyecto: str = PROYECTO,
         nombre: str | None = None, grupo: str | None = None, padre=None, desde: int = 0):
    """Abre (o reabre) la corrida de W&B de `out_dir` y la devuelve; None si no hay seguimiento.

    `padre` es el estado de `--reanudar` y `desde` su iteración (sin reanudar, None y 0).
    """
    if modo == "no":
        return None
    try:
        if modo not in MODOS:
            raise ValueError(f"modo {modo!r}, que no es ninguno de {MODOS}")
        out = Path(out_dir)
        nombre = nombre or out.resolve().name
        datos, reabre = _identidad(out, proyecto, nombre, grupo, padre, desde)
        efectivo, motivo = _modo(modo, datos.get("modo") if reabre else None)
        if efectivo == "no":
            return None
        if efectivo == "online" and not _hay_credencial():
            # wandb.init preguntaría la clave por la terminal y esperaría para siempre.
            raise RuntimeError("online sin credencial: `wandb login` o WANDB_API_KEY")
        cfg = dict(config or {})
        if datos["padre"]:
            cfg.update(padre=datos["padre"], padre_id=datos["padre_id"])
        import wandb
        if efectivo == "online" and not _wandb_tiene_credencial(wandb):
            if modo != "auto":
                raise RuntimeError("online sin credencial para el host de wandb: `wandb login`")
            efectivo, motivo = "offline", "wandb no encuentra credencial para su host"
        out.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"seguimiento: no se abre ({type(e).__name__}: {e}); la corrida sigue sin W&B",
              flush=True)
        return None

    intentos = [efectivo] + (["offline"] if modo == "auto" and efectivo == "online" else [])
    run = None
    for m in intentos:
        try:
            run = wandb.init(project=proyecto, name=nombre, group=datos["grupo"], id=datos["id"],
                             resume="allow" if reabre else None, dir=str(out), mode=m,
                             config=cfg, settings=wandb.Settings(init_timeout=INIT_TIMEOUT,
                                                                 console="off"))
            if m != efectivo:
                efectivo, motivo = m, "online no arrancó"
            break
        except Exception as e:
            print(f"seguimiento: wandb.init en modo {m} falló ({type(e).__name__}: {e}); "
                  + ("se prueba offline" if m != intentos[-1] else "la corrida sigue sin W&B"),
                  flush=True)
    if run is None:
        return None

    try:
        for clave, extremo in EXTREMOS.items():
            run.define_metric(clave, summary=extremo)
        datos.update(id=run.id, modo=efectivo)
        _escribe_json(out / ARCHIVO, datos)
        _CORRIDAS[id(run)] = {"json": out / ARCHIVO, "datos": datos, "caido": False}
        como = ("reabierta" if reabre else f"rama de {datos['padre']}" if datos["padre"]
                else "nueva")
        print(f"seguimiento: W&B {efectivo} ({motivo}) | corrida {run.id}, {como}"
              + (f" | grupo {datos['grupo']}" if datos["grupo"] else "")
              + (f" | se sube con `wandb sync {out}/wandb/offline-run-*-{run.id}*`"
                 if efectivo == "offline" else f" | {run.url}"), flush=True)
    except Exception as e:
        print(f"seguimiento: no se abre ({type(e).__name__}: {e}); la corrida sigue sin W&B",
              flush=True)
        _CORRIDAS.pop(id(run), None)
        try:
            run.finish()
        except Exception:
            pass
        return None
    return run


# --- REGISTRO --------------------------------------------------------------------------------
_CORRIDAS: dict[int, dict] = {}    # id(run) -> {"json": Path, "datos": dict, "caido": bool}


def _protegido(run, que: str, accion) -> None:
    """Corre `accion` si la corrida existe y no se cayó; el primer error la apaga para siempre."""
    if run is None:
        return
    estado = _CORRIDAS.setdefault(id(run), {"json": None, "datos": None, "caido": False})
    if estado["caido"]:
        return
    try:
        accion()
    except Exception as e:
        estado["caido"] = True
        print(f"seguimiento: {que} falló ({type(e).__name__}: {e}); W&B queda apagado el resto "
              "de la corrida y el entrenamiento sigue", flush=True)


def _avanza(run, paso: int) -> None:
    """Anota en `seguimiento.json` el último paso registrado, el que compara `desde`."""
    estado = _CORRIDAS.get(id(run))
    if estado and estado["json"] is not None and paso > estado["datos"]["paso"]:
        estado["datos"]["paso"] = paso
        _escribe_json(estado["json"], estado["datos"])


def registra(run, metricas: dict, paso: int) -> None:
    """Las `metricas` en el paso `paso` (la iteración). W&B descarta sin aviso un paso menor que el
    último."""
    def accion():
        run.log(dict(metricas), step=int(paso))
        _avanza(run, int(paso))
    _protegido(run, "registra", accion)


def registra_imagenes(run, imagenes: dict, paso: int, leyendas: dict | None = None) -> None:
    """Imágenes uint8, `[H, W]` o `[H, W, 3]`, en el paso `paso`. Otro dtype es un error: wandb
    pasa un float a uint8 con `astype`, y una imagen en [0, 1] saldría negra."""
    def accion():
        import wandb
        lote = {}
        for clave, imagen in imagenes.items():
            a = np.asarray(imagen)
            if a.dtype != np.uint8:
                raise TypeError(f"la imagen {clave!r} es {a.dtype}, no uint8")
            lote[clave] = wandb.Image(a, caption=(leyendas or {}).get(clave))
        run.log(lote, step=int(paso))
        _avanza(run, int(paso))
    _protegido(run, "registra_imagenes", accion)


def alerta(run, titulo: str, texto: str) -> None:
    """Una alerta de W&B (correo o Slack, con las «Scriptable run alerts» encendidas). Si falla,
    avisa sin apagar el registro: offline no las manda."""
    if run is None or _CORRIDAS.get(id(run), {}).get("caido"):
        return
    try:
        run.alert(title=titulo, text=texto, level="WARN")
    except Exception as e:
        print(f"seguimiento: la alerta «{titulo}» no salió ({type(e).__name__}: {e})", flush=True)


def resumen(run, datos: dict) -> None:
    """Escribe `datos` en el resumen de la corrida."""
    _protegido(run, "resumen", lambda: run.summary.update(dict(datos)))


def cierra(run) -> None:
    """Cierra la corrida; si el seguimiento se cayó, la cierra wandb al salir el proceso."""
    if run is None:
        return
    _protegido(run, "cierra", lambda: run.finish())
    _CORRIDAS.pop(id(run), None)


# --- MÉTRICAS --------------------------------------------------------------------------------
# Columna de `traza.npy` -> nombre en W&B (docs/porque-del-codigo.md, TRAZA); la 8 y la 9 entran
# acumuladas por `metricas_traza`.
COLUMNAS_TRAZA = {
    0: "train/loss", 1: "train/T", 2: "train/dT", 3: "train/lambda", 4: "train/dlambda",
    5: "train/grad_norm", 6: "train/grad_mediana", 7: "train/amp", 10: "train/grad_norm_micro",
    11: "train/lr", 12: "train/iteracion_efectiva", 13: "train/sigma_medio",
}
# El resumen de W&B guarda el último valor; de éstas guarda el extremo, que es el que se compara.
EXTREMOS = {
    "val/psnr": "max", "val/nrmse_pct": "min",
    "qsm/nrmse_final_pct": "min", "qsm/nrmse_min_pct": "min",
    "qsm/hfen_pct": "min", "qsm/xsim": "max",
    "qsm_sim2/nrmse_min_pct": "min", "qsm_sim2/hfen_pct": "min", "qsm_sim2/xsim": "max",
}


def metricas_traza(traza: np.ndarray, it: int) -> dict[str, float]:
    """Las métricas `train/*` de la iteración `it` (1-indexada) de una traza de `train3d.py`.

    Rechazos y rebobinados van acumulados; `train/grad_razon` es ‖g‖ sobre la mediana de la
    ventana, lo que compara el disyuntor. Lo que es NaN por diseño (`amp`, la mediana con la
    ventana vacía) no entra; un NaN de la pérdida, de `T` o de ‖g‖ sí: es una muerte.
    """
    fila = traza[it - 1]
    m = {nombre: float(fila[c]) for c, nombre in COLUMNAS_TRAZA.items()}
    m["train/rechazos"] = float(traza[:it, 8].sum())
    m["train/rebobinados"] = float(traza[:it, 9].sum())
    for clave in ("train/amp", "train/grad_mediana"):
        if not math.isfinite(m[clave]):
            del m[clave]
    if m.get("train/grad_mediana", 0.0) > 0:
        m["train/grad_razon"] = m["train/grad_norm"] / m["train/grad_mediana"]
    return m



'''
# --- MODOS -----------------------------------------------------------------------------------
# `auto` elige: 1. WANDB_MODE, si está (la convención de wandb); 2. offline si se reabre una
# corrida offline, para que `wandb sync` suba sus segmentos en orden; 3. online si hay credencial,
# si no offline; 4. si `wandb.init` online falla, reintenta offline. `online` explícito no cae a
# offline. La credencial se mira antes de init porque wandb, online y sin ella, pregunta la clave
# por la terminal sin timeout; `_wandb_tiene_credencial` cubre lo que `_hay_credencial` no ve (el
# host de los settings de wandb). `console="off"`: el log de `train3d.py` es la fuente. Offline, la
# corrida vive en `<out>/wandb/offline-run-*-<id>*` y se sube con `wandb sync`.

# --- IDENTIDAD -------------------------------------------------------------------------------
# `abre` decide entre cuatro casos según `<out>/seguimiento.json`:
#   - sin json: una corrida nueva.
#   - mismo proyecto y `desde` >= el último paso registrado: la MISMA corrida (resume="allow").
#     En una rama, además el `padre` tiene que ser el del json.
#   - `desde` < paso: una corrida NUEVA, y el id viejo pasa a `descartadas`. Reabrir la misma no
#     sirve: W&B descarta sin aviso un paso menor que el último, y tiraría el linaje nuevo.
#   - `padre` en otro directorio: una rama, corrida nueva en el grupo del tronco, con
#     config["padre"] y config["padre_id"].
# La historia previa no se copia: está en la corrida del tronco y en `traza.npy`.
# Dónde se llama cada función en `train3d.py` y qué métricas van: docs/porque-del-codigo.md,
# SEGUIMIENTO. Abrir, registrar y cerrar no tocan los generadores (`tests/test_seguimiento.py`).
'''
