"""
Guardia de la regla 2 de AGENTS.md: lo que corre largo corre de una copia congelada, y la copia no
se toca. Hook `PreToolUse` compatible con Claude Code (`.claude/settings.json`) y con Antigravity
(`.agents/hooks.json`): lee por stdin el JSON de la llamada a punto de ejecutarse y mira sólo los
procesos de este usuario (la máquina es compartida: lo de otro usuario no cuenta).

- **Bloquea** (sale con 2 y el motivo va al agente) escribir en `runs/<X>/codigo/`, el registro de
  qué corrió, siempre; y en un `runs/<X>/*.sh` mientras un proceso propio nombra `runs/<X>/`.
- **Bloquea**, con un python propio del `.venv` de este árbol vivo, lo que cambia ese entorno:
  `uv sync`, `uv add`, `uv remove`, `uv lock`, `uv pip`, `pip install`, y editar `pyproject.toml`
  o `uv.lock` (el `uv run` siguiente sincronizaría). El `.venv` de un worktree es un enlace al del
  checkout principal, y las corridas congeladas lo usan.
- **Pregunta** (no bloquea) antes de editar un `.py` de un árbol del que corre un proceso propio
  que no es una copia congelada (un grid que abre un python por punto, la suite): los procesos que
  abra después leen el código editado.

En cualquier otro caso sale con 0 sin decir nada, y ante un error propio también: un hook no traba
la sesión.

    echo '{"tool_name":"Edit","tool_input":{"file_path":"/ruta/runs/x/codigo/train3d.py"}}' \\
        | python3 scripts/guardia_tanda.py

Alcance: protege contra el agente, no contra el autor en otro editor, y la rama de Bash mira el
texto del comando (un `python - <<'PY'` que escriba se le escapa): es un cinturón, no una cerradura.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

EDICION = {"Edit", "Write", "MultiEdit", "NotebookEdit", "edit_file", "write_file"}
# `runs/<X>/codigo/...` o un script de lanzamiento `runs/<X>/<algo>.sh`, sobre la ruta resuelta.
EN_CORRIDA = re.compile(r"/runs/([^/]+)/(codigo/.+|[^/]+\.sh)$")
CONGELADO = re.compile(r"/runs/[^/]+/codigo/")
# Qué corrida nombra un proceso: `--out runs/X`, `runs/X/codigo/train3d.py`, `runs/X/plan.sh`.
NOMBRA = re.compile(r"(?:^|[\s/=])runs/([^/\s]+)")
CAMBIA_ENTORNO = re.compile(r"\buv\s+(sync|add|remove|lock|pip)\b|\bpip3?\s+install\b"
                            r"|\bpython3?\s+-m\s+pip\s+install\b")
DEPENDENCIAS = {"pyproject.toml", "uv.lock"}
# En Bash, sólo para las rutas de `runs/<X>/` (lo demás del árbol se edita libre: regla 2).
ESCRIBE = re.compile(r"sed\s+-i|>>?\s|\btee\b|\bcp\b|\bmv\b|\brm\b|\bpatch\b|\btruncate\b")


def procesos_propios() -> list[dict]:
    """Los procesos de este usuario, menos este y su padre: argv y cwd (resuelto)."""
    uid, fuera = os.getuid(), {os.getpid(), os.getppid()}
    vivos = []
    for entrada in os.scandir("/proc"):
        if not entrada.name.isdigit() or int(entrada.name) in fuera:
            continue
        try:
            if entrada.stat().st_uid != uid:
                continue
            crudo = Path(entrada.path, "cmdline").read_bytes().split(b"\0")
            cwd = os.readlink(Path(entrada.path, "cwd"))
        except OSError:
            continue
        argv = [a.decode(errors="replace") for a in crudo if a]
        if argv:
            vivos.append({"pid": int(entrada.name), "argv": argv, "cwd": cwd})
    return vivos


def es_python(p: dict) -> bool:
    return re.search(r"(^|/)python[0-9.]*$", p["argv"][0]) is not None


def venv_de(p: dict) -> str | None:
    """El `.venv` (resuelto) del python de `p`, o None si no es el de un `.venv`."""
    exe = os.path.abspath(os.path.join(p["cwd"], p["argv"][0]))
    if "/.venv/bin/" not in exe:
        return None
    return os.path.realpath(exe.split("/.venv/bin/")[0] + "/.venv")


def arbol(ruta: str) -> str | None:
    """La raíz del árbol de git (checkout o worktree) que contiene `ruta`."""
    d = Path(ruta)
    for c in (d, *d.parents):
        if (c / ".git").exists():
            return str(c)
    return None


def de_donde_corre(p: dict) -> str | None:
    """El archivo o carpeta del que corre el python de `p`: su script, resuelto contra el cwd; el
    cwd con `-m` o `-c`, o si el script es un ejecutable del `.venv` (`uv run pytest`); None para
    un worker de una librería (los de `torch._inductor`, hijos de una corrida)."""
    args, i = p["argv"][1:], 0
    while i < len(args) and args[i].startswith("-"):
        if args[i] in ("-m", "-c"):
            return p["cwd"]
        i += 2 if args[i] in ("-X", "-W") else 1
    if i >= len(args):
        return None
    script = os.path.abspath(os.path.join(p["cwd"], args[i]))
    if "/site-packages/" in script:
        return None
    return p["cwd"] if "/.venv/" in script else os.path.realpath(script)


def corridas_vivas(vivos: list[dict]) -> set[str]:
    return {m for p in vivos for m in NOMBRA.findall(" ".join(p["argv"]))}


def bloquea(motivo: str, agy: bool = False) -> int:
    texto = f"BLOQUEADO por la regla 2 de AGENTS.md: {motivo}"
    if agy:
        print(json.dumps({"decision": "deny", "reason": texto}))
        return 0
    print(texto, file=sys.stderr)
    return 2


def pregunta(motivo: str, agy: bool = False) -> int:
    if agy:
        print(json.dumps({"decision": "ask", "reason": motivo}))
        return 0
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                             "permissionDecision": "ask",
                                             "permissionDecisionReason": motivo}}))
    return 0


def permite(agy: bool = False) -> int:
    if agy:
        print('{"decision": "allow"}')
    return 0


def revisa_ruta(ruta: str, vivos: list[dict], agy: bool = False, base: str = "") -> int:
    """Una ruta que la llamada va a escribir."""
    if base and not os.path.isabs(ruta):
        ruta = os.path.join(base, ruta)
    real = os.path.realpath(ruta)
    m = EN_CORRIDA.search(real)
    if m and m.group(2).startswith("codigo/"):
        return bloquea(f"{ruta} es parte de la copia congelada de `runs/{m.group(1)}`, el registro "
                       "de qué corrió. Otro código es otra corrida (`congela_corrida.py`).", agy)
    if m and m.group(1) in corridas_vivas(vivos):
        return bloquea(f"`runs/{m.group(1)}` está viva y {ruta} es su script de lanzamiento. Si "
                       "hay que cambiarlo, se para la corrida, y eso lo decide el autor.", agy)
    raiz = arbol(real)
    if raiz is None:
        return permite(agy)
    if Path(real).name in DEPENDENCIAS:
        venv = os.path.realpath(os.path.join(raiz, ".venv"))
        usan = [p for p in vivos if es_python(p) and venv_de(p) == venv]
        if usan:
            return bloquea(f"{len(usan)} proceso(s) propio(s) usan {venv}, y cambiar {Path(real).name} "
                           "hace que el próximo `uv run` lo sincronice. Para probar dependencias, "
                           "un worktree con su propio `.venv` (`rm .venv && uv sync`).", agy)
    if real.endswith(".py") and not CONGELADO.search(real):
        del_arbol = [p for p in vivos if es_python(p) and (d := de_donde_corre(p))
                     and not CONGELADO.search(d) and arbol(d) == raiz]
        if del_arbol:
            quienes = "; ".join(" ".join(p["argv"])[:120] for p in del_arbol[:3])
            return pregunta(f"Corre(n) del árbol {raiz}, no de una copia congelada: {quienes}. Si "
                            "abre(n) procesos nuevos, leerán este cambio.", agy)
    return permite(agy)


def main() -> int:
    try:
        llamada = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0
    agy = "toolCall" in llamada
    base = str(llamada.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
    if agy:
        tc = llamada.get("toolCall") or {}
        herramienta = str(tc.get("name", ""))
        entrada = tc.get("args") or {}
    else:
        herramienta = str(llamada.get("tool_name", ""))
        entrada = llamada.get("tool_input") or {}
    if herramienta in EDICION:
        ruta = str(entrada.get("file_path") or entrada.get("notebook_path")
                   or entrada.get("Path") or "")
        return revisa_ruta(ruta, procesos_propios(), agy, base) if ruta else permite(agy)
    if herramienta not in ("Bash", "run_command"):
        return permite(agy)
    comando = str(entrada.get("command") or entrada.get("CommandLine") or "")
    if CAMBIA_ENTORNO.search(comando):
        venv = os.path.realpath(os.path.join(base, ".venv"))
        usan = [p for p in procesos_propios() if es_python(p) and venv_de(p) == venv]
        if usan:
            return bloquea(f"{len(usan)} proceso(s) propio(s) usan {venv}, y este comando cambia "
                           "ese entorno a mitad de su corrida (un import tardío, una recompilación). "
                           "Esperar, o un worktree con su propio `.venv`.", agy)
    if ESCRIBE.search(comando) and "runs/" in comando:
        vivos = procesos_propios()
        for parte in comando.split():
            if EN_CORRIDA.search("/" + parte.lstrip("./")):
                if agy:
                    # Evaluamos primero en modo silencioso para cortar en el primer bloqueo.
                    real_parte = parte if os.path.isabs(parte) else os.path.join(base, parte)
                    if EN_CORRIDA.search(os.path.realpath(real_parte)):
                        return revisa_ruta(parte, vivos, agy, base)
                else:
                    codigo = revisa_ruta(parte, vivos, agy, base)
                    if codigo:
                        return codigo
    return permite(agy)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        sys.exit(0)   # un error propio no traba la sesión
