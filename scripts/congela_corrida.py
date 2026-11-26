"""Congela el código de una corrida y escribe su `plan.sh`, sin lanzarla (AGENTS.md, «Mecánica de la
sesión» y regla 2). Copia a `runs/<nombre>/codigo/` los archivos que sigue git en el árbol desde el
que se corre, tal como están en disco (lo nuevo entra si está en el índice: `git add`, sin commit),
deja `git diff HEAD` en `codigo.diff` y el commit base en `codigo/COMMIT`, y escribe
`runs/<nombre>/plan.sh`: entra al checkout principal (donde están `.venv` y `datasets/`) y termina en
`exec`, así que después de arrancar nada del árbol ni del plan alcanza a la corrida. Si
`runs/<nombre>` existe, sale sin tocarlo.

    .venv/bin/python scripts/congela_corrida.py ciego-g5-b -- \\
        --iterations 30000 --seed 4 --ciego --aug-ganancia 5 --meseta-desde 1000
    systemd-run --user --collect --unit tdv-ciego-g5-b -p AllowedCPUs=16-31 \\
        -E CUDA_VISIBLE_DEVICES=1 runs/ciego-g5-b/plan.sh

El plan agrega `--out runs/<nombre>`; `--script train.py` congela una corrida 2D. El `.venv` no se
congela: es el del checkout principal, compartido (regla 2). Para reanudar tras un corte, otro
plan con las mismas banderas y `--reanudar`, sobre el mismo `codigo/`.
"""
import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def git(arbol: Path, *orden: str) -> bytes:
    return subprocess.run(["git", "-C", str(arbol), *orden], capture_output=True,
                          check=True).stdout


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                usage="%(prog)s nombre [--script S] [--runs R] -- <banderas>")
    p.add_argument("nombre")
    p.add_argument("--script", default="train3d.py")
    p.add_argument("--runs", type=Path, default=None,
                   help="la carpeta de corridas; por defecto, runs/ del árbol, resuelta")
    # Lo de después de `--` es de la corrida: separado a mano, para que una bandera de la corrida
    # no se confunda con una de este script.
    argv = sys.argv[1:]
    antes = argv[:argv.index("--")] if "--" in argv else argv
    if "-h" in antes or "--help" in antes:
        p.parse_args(["--help"])
    if "--" not in argv:
        p.error("faltan `--` y las banderas de la corrida (pueden ser ninguna: `--` solo)")
    corte = argv.index("--")
    a, banderas = p.parse_args(argv[:corte]), argv[corte + 1:]
    if any(b == "--out" or b.startswith("--out=") for b in banderas):
        sys.exit("--out lo pone el plan: runs/<nombre>")

    arbol = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").decode().strip())
    runs = (a.runs or arbol / "runs").resolve()
    principal, run = runs.parent, runs / a.nombre
    if run.exists():
        sys.exit(f"{run} ya existe: no se toca")

    codigo, copiados = run / "codigo", 0
    for f in filter(None, git(arbol, "ls-files", "-z").decode().split("\0")):
        origen = arbol / f
        if origen.is_file() and not origen.is_symlink():
            destino = codigo / f
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origen, destino)
            copiados += 1
    if not (codigo / a.script).is_file():
        shutil.rmtree(run)
        sys.exit(f"{a.script}: git no lo sigue en {arbol}")
    (codigo / "COMMIT").write_text(git(arbol, "rev-parse", "HEAD").decode())
    diff = git(arbol, "diff", "HEAD")
    (run / "codigo.diff").write_bytes(diff)

    rel = run.relative_to(principal)
    plan = run / "plan.sh"
    plan.write_text(
        "#!/bin/bash\n"
        f"# {a.nombre}: {a.script} congelado de {arbol} (codigo/COMMIT"
        f"{' más codigo.diff' if diff else ''}).\n"
        f"cd {shlex.quote(str(principal))} || exit 1\n"
        f"exec > {rel}/salida.log 2>&1\n"
        f"exec .venv/bin/python -u {rel}/codigo/{a.script} --out {rel} {shlex.join(banderas)}\n")
    plan.chmod(0o775)
    print(f"{copiados} archivos en {codigo}; diff de {len(diff)} bytes\n{plan.read_text()}")


if __name__ == "__main__":
    main()
