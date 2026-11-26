"""Vigila el log de una corrida y sale (imprimiendo la línea) en cuanto aparece algo que pide
actuar: TRABADA, un error o fallo QSM, el corte de la meseta, una alerta de PSNR o QSM, un
control.json que no se pudo aplicar; o cuando la unidad systemd deja de estar activa. Lee cada 30 s
(`--cada`) desde el final actual del log. Toda corrida lanzada lleva uno (AGENTS.md, «Mecánica de
la sesión»). Uso:

    .venv/bin/python scripts/vigila_corrida.py runs/<nombre>/salida.log tdv-<nombre>
"""
import argparse
import re
import subprocess
import time
from pathlib import Path

PATRON = re.compile(r"TRABADA|Traceback|Error|Killed|FALLARON|FALLÓ|"
                    r"meseta: .*la corrida se corta|"
                    r"ALERTA: (la red empeora|PSNR de validación|el ADMM devuelve)|"
                    r"AVISO: .*control\.json")


def alerta_en(texto: str) -> str | None:
    """La primera línea de `texto` que pide actuar, sin los espacios de los bordes; None si no
    hay."""
    for linea in texto.splitlines():
        # La línea del arranque que describe la respuesta a TRABADA no es una alerta.
        if linea.startswith("disyuntor ante una corrida TRABADA"):
            continue
        if PATRON.search(linea):
            return linea.strip()
    return None


def estado_unidad(unidad: str) -> str:
    """Lo que dice `systemctl --user is-active` de la unidad ("active" mientras corre)."""
    return subprocess.run(["systemctl", "--user", "is-active", unidad], capture_output=True,
                          text=True).stdout.strip()


def vigila(log: Path, unidad: str, cada: float = 30.0, posicion: int | None = None,
           activa=estado_unidad) -> str:
    """Lee `log` cada `cada` segundos desde `posicion` (por defecto, su final al arrancar) y
    devuelve la primera línea que pide actuar o, si la unidad deja de estar activa,
    «<unidad>: <estado>»."""
    posicion = log.stat().st_size if posicion is None else posicion
    while True:
        time.sleep(cada)
        with log.open("rb") as f:
            f.seek(posicion)
            nuevo = f.read()
        posicion += len(nuevo)
        linea = alerta_en(nuevo.decode(errors="replace"))
        if linea is not None:
            return linea
        estado = activa(unidad)
        if estado != "active":
            return f"{unidad}: {estado}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    ap.add_argument("log", type=Path)
    ap.add_argument("unidad")
    ap.add_argument("--cada", type=float, default=30.0, help="segundos entre lecturas")
    a = ap.parse_args()
    print(vigila(a.log, a.unidad, a.cada), flush=True)
