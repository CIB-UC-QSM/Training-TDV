"""Datos QSM in vivo de Shi et al., NeuroImage 2022;261:119522 (8 sujetos, multi-orientación):
descarga desde OSF (`descarga`), conversión de la orientación 1 a `sujetoN.npz` (`arma`), lector
con las claves de `qsm3d.carga_cosmos` (`carga_shi2022`) y verificación (`verifica`).

    phase ≈ D ∗ χ   (ppm),   D = 1/3 − (k·h)²/|k|²   (dipole_kernel_angulated.m:28-41, modo 0)

Tres pasos (en orden) para preparar los datos, y `carga_shi2022` para leerlos con sólo numpy/scipy:

    .venv/bin/python datasets/shi2022.py descarga [--solo-listar]
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 taskset -c 16-31 uv run --no-project \\
        --with h5py --with nibabel --with numpy --with scipy python -I datasets/shi2022.py arma
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 taskset -c 16-31 .venv/bin/python \\
        datasets/shi2022.py verifica

`arma` corre fuera del `.venv` si hay entrenamientos activos (`h5py` no está en `.venv`: regla 2).
Ojo con las unidades y la orientación del crudo:
- `phi` está en ppm, como `cosmos1`: el ajuste φ ≈ a·(D∗cosmos1) en `mask1` da a ≈ 1 (`ESCALA_PPM`;
  en rad a TE 7.7 ms sería a ≈ 6.0, y en Hz ≈ 123).
- En HDF5 (`1.mat` v7.3), `data` viene en orden `(eco, z, y, x)`; transpuesto a `(x, y, z)` tiene
  el eje `y` invertido respecto de los NIfTI (`INVIERTE_CRUDO`). `arma` verifica la alineación por
  correlación pasa-altos sin desplazamiento sobre los 6 vecinos a ±1 vóxel; si algún sujeto no
  queda alineado, guarda `W = mask1`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import scipy.io
from scipy import ndimage

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from datasets.challenge2016 import ajuste_escala, campo_de  # noqa: E402
from ddr import qsm3d  # noqa: E402

DIRECTORIO = RAIZ / "datasets/shi2022"
SUJETOS = tuple(range(1, 9))

# Ajuste φ ≈ a·(D∗χ) en mask1, medido el 2026-11-11 en los 8 sujetos: contra cosmos1,
# a = 1.034–1.076, r = 0.846–0.893, residuo 49.3–55.9 % del campo (sujeto 1: 1.055, 0.893, 49.28 %);
# contra χ33, a = 1.030–1.097, r = 0.762–0.834.
ESCALA_PPM = (0.9, 1.2)
CORRELACION_MIN = 0.8
RESIDUO_MAX_PCT = 60.0

# Constantes de descarga (OSF) y armado (`sujetoN.npz`).
API_OSF = "https://api.osf.io/v2/nodes/{}/files/osfstorage/"
TOPE_BYTES = 10 * 1024 ** 3
ORIENTACION = 1
ARCHIVO_CRUDO = f"{ORIENTACION}.mat"
CARPETA = {s: ("train_data" if s <= 5 else "test_data") for s in SUJETOS}
TE_S_POR_DEFECTO = (7.70e-3, 13.37e-3, 18.79e-3, 25.25e-3, 31.71e-3, 38.17e-3)
# chi_tensor1 trae 6 componentes en orden STI Suite (χ11, χ12, χ13, χ22, χ23, χ33): la 5 es χ33
# (r = 0.908 con cosmos1 en el sujeto 1).
COMPONENTE_CHI33 = 5
INVIERTE_CRUDO = (False, True, False)
FRACCION_CABEZA = 0.05
DILATA_CABEZA = 5
DISTANCIA_FONDO = 20
LADO_BLOQUE = 16
PISO_LOG = 1.0
COCIENTE_PICO = 1.2          # medido en sujeto 1: 0.217 / 0.134 = 1.62
SIGMA_PASA_ALTOS = 1.5
EROSION_ALINEACION = 4


# --- DIPOLO Y CARGA --------------------------------------------------------------------------

def dipolo_angulado(N: tuple[int, int, int], spatial_res, b0_dir) -> np.ndarray:
    """`dipole_kernel_angulated.m:24-41` (modo 0, el continuo) en float32, como el `single`.

    El vóxel se divide primero por su máximo (:25); cada eje va de −⌊N/2⌋ a ⌈N/2⌉ − 1, dividido por
    su máximo absoluto y por el vóxel (:30-32); el centro queda en el índice 0 (`ifftshift`) y vale
    0 (:41). Con b0_dir = (0, 0, 1) y vóxel isotrópico coincide con `dipole_kernel_fansi.m` modo 0.
    """
    res = np.asarray(spatial_res, dtype=np.float64).ravel()
    res = (res / res.max()).astype(np.float32)
    h = np.asarray(b0_dir, dtype=np.float32).ravel()
    ejes = []
    for n, d in zip(N, res):
        k = np.arange(-(n // 2), -(-n // 2), dtype=np.float32)
        ejes.append(k / np.abs(k).max() / d)
    kx, ky, kz = np.meshgrid(*ejes, indexing="ij")
    k2 = kx * kx + ky * ky + kz * kz
    k2[k2 == 0] = np.finfo(np.float32).eps
    kh = kx * h[0] + ky * h[1] + kz * h[2]
    kernel = np.fft.ifftshift(np.float32(1 / 3) - kh * kh / k2).astype(np.float32)
    kernel[0, 0, 0] = 0.0
    return kernel


def carga_shi2022(directorio: str | Path = DIRECTORIO, sujeto: int = 1,
                  margen: int | None = None) -> dict:
    """El dict de `qsm3d.carga_cosmos` (vía `qsm3d.prepara_datos` con `mascara` = mask1, así que
    W2 = (RSS·mask1 a media 1 en mask1)², o W2 = mask1 si el crudo no quedó alineado), con cosmos1
    como `chi` y `mascara_eval` = mask1 (`cal_metrics.m`), más:

    `chi_sti` (χ33 del tensor), `atlas` (int16), `voxel_mm`, `b0_dir`, `te_s` (6,), `b0_t`,
    `cf_hz`, `fase_por_ppm_eco` = 2π·CF·1e-6·TE (rad/ppm en cada eco), `alineado` y, si lo está:
    `sigma_n` (6,), `sigma_n_rss`, `m0`, `r2s` (1/s) y `magnitud_rss`.

    Con `margen` = m, recorta a la caja de mask1 más m vóxeles por lado y arma el dipolo para ese
    tamaño (con m = 16 reduce el volumen al 67–81 % y entra en 16 GB de VRAM con la red 3D).
    """
    z = dict(np.load(Path(directorio) / f"sujeto{sujeto}.npz"))
    alineado = bool(z["alineado"])
    M = z["mascara"].astype(bool)
    recorte = tuple(slice(None) for _ in M.shape)
    if margen is not None:
        idx = np.nonzero(M)
        recorte = tuple(slice(max(int(i.min()) - margen, 0), min(int(i.max()) + 1 + margen, n))
                        for i, n in zip(idx, M.shape))
        for c in ("phi", "cosmos", "chi33", "atlas", "magnitud_rss", "m0", "r2s", "mascara"):
            if c in z and np.ndim(z[c]) == 3:
                z[c] = z[c][recorte]
        M = z["mascara"].astype(bool)
    voxel = z["voxel_mm"].astype(np.float64)
    b0_dir = z["b0_dir"].astype(np.float64)
    magnitud = z["magnitud_rss"] if alineado else M.astype(np.float32)
    datos = qsm3d.prepara_datos(z["phi"], dipolo_angulado(M.shape, voxel, b0_dir), magnitud,
                                z["cosmos"], M)
    te_s = z["te_s"].astype(np.float64)
    cf = float(z["cf_hz"])
    datos.update(mascara_eval=M, chi_sti=z["chi33"].astype(np.float32), atlas=z["atlas"],
                 voxel_mm=voxel, b0_dir=b0_dir, te_s=te_s, b0_t=float(z["b0_t"]), cf_hz=cf,
                 fase_por_ppm_eco=2 * np.pi * cf * 1e-6 * te_s, alineado=alineado,
                 recorte=recorte)
    if alineado:
        datos.update(sigma_n=z["sigma_n"].astype(np.float64), sigma_n_rss=float(z["sigma_n_rss"]),
                     m0=z["m0"], r2s=z["r2s"], magnitud_rss=z["magnitud_rss"])
    return datos


# --- DESCARGA DESDE OSF ----------------------------------------------------------------------

def _lista_osf(url: str):
    while url:
        with urllib.request.urlopen(url, timeout=60) as r:
            d = json.load(r)
        yield from d["data"]
        url = d["links"].get("next")


def _recorre_osf(url: str, rel: Path = Path()):
    for x in _lista_osf(url):
        a = x["attributes"]
        if a["kind"] == "folder":
            yield from _recorre_osf(x["relationships"]["files"]["links"]["related"]["href"],
                                    rel / a["name"])
        else:
            yield rel / a["name"], x["links"]["download"], a["size"], a["extra"]["hashes"]["sha256"]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def descarga(destino: Path = DIRECTORIO, solo_listar: bool = False) -> None:
    """Procesado (nodo yfms7) entero a `<destino>/procesado/`; crudo (nodo y6rc3), `subjectN/1.mat`
    a `<destino>/crudo/subjectN/`, verificado contra el sha256 de OSF."""
    archivos = [(Path("procesado") / r, u, n, s)
                for r, u, n, s in _recorre_osf(API_OSF.format("yfms7"))]
    for x in _lista_osf(API_OSF.format("y6rc3")):
        suj = x["attributes"]["name"]
        for r, u, n, s in _recorre_osf(x["relationships"]["files"]["links"]["related"]["href"]):
            if r.name == ARCHIVO_CRUDO:
                archivos.append((Path("crudo") / suj / r, u, n, s))
    total = sum(n for _, _, n, _ in archivos)
    print(f"{len(archivos)} archivos, {total / 1e9:.3f} GB")
    if total > TOPE_BYTES:
        sys.exit(f"pasa el tope de {TOPE_BYTES / 1e9:.2f} GB: no se baja")
    if solo_listar:
        return
    manifiesto = []
    for rel, url, n, s in archivos:
        p = destino / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        ok = p.exists() and p.stat().st_size == n and _sha256(p) == s
        if not ok:
            if p.exists() and p.stat().st_size >= n:
                p.unlink()
            subprocess.run(["curl", "-sS", "-L", "--retry", "5", "-C", "-", "-o", str(p), url],
                           check=True)
            ok = p.stat().st_size == n and _sha256(p) == s
        print(("ok  " if ok else "MAL ") + str(rel), flush=True)
        manifiesto.append(dict(ruta=str(rel), url=url, bytes=n, sha256=s, ok=ok))
    (destino / "manifiesto.json").write_text(json.dumps(manifiesto, indent=1))
    if not all(m["ok"] for m in manifiesto):
        sys.exit("hay archivos que no verifican")


# --- ARMADO DE sujetoN.npz -------------------------------------------------------------------

def _nifti(carpeta: Path, nombre: str) -> tuple[np.ndarray, tuple[float, ...]]:
    import nibabel as nib
    im = nib.load(carpeta / nombre)
    return np.asarray(im.dataobj), tuple(float(z) for z in im.header.get_zooms()[:3])


def _crudo(archivo: Path) -> dict:
    import h5py
    with h5py.File(archivo, "r") as h:
        x = h["data"][()]
        te = np.asarray(h["TE"][()], dtype=np.float64).ravel() if "TE" in h else None
        escalar = {k: float(np.asarray(h[k][()]).ravel()[0]) for k in ("B0", "CF") if k in h}
        H = np.asarray(h["H"][()], dtype=np.float64).ravel() if "H" in h else None
    z = (x["real"] + 1j * x["imag"]).astype(np.complex64).transpose(3, 2, 1, 0)
    z = z[tuple(slice(None, None, -1) if inv else slice(None) for inv in INVIERTE_CRUDO)]
    return {"z": np.ascontiguousarray(z), "te_s": te, "H": H, **escalar}


def _pasa_altos(v: np.ndarray, region: np.ndarray) -> np.ndarray:
    peso = ndimage.gaussian_filter(region.astype(np.float64), SIGMA_PASA_ALTOS)
    return v - ndimage.gaussian_filter(v * region, SIGMA_PASA_ALTOS) / np.maximum(peso, 1e-6)


def frecuencia_multieco(z: np.ndarray, te_s: np.ndarray) -> np.ndarray:
    return np.mean([np.angle(z[..., j + 1] * np.conj(z[..., j])) / (te_s[j + 1] - te_s[j])
                    for j in range(z.shape[-1] - 1)], axis=0)


def alineacion(z: np.ndarray, te_s: np.ndarray, phi: np.ndarray, mascara: np.ndarray) -> dict:
    Mi = ndimage.binary_erosion(mascara, iterations=EROSION_ALINEACION)
    a = _pasa_altos(frecuencia_multieco(z, te_s), Mi)
    b = _pasa_altos(phi.astype(np.float64), Mi)[Mi]
    r0 = float(np.corrcoef(a[Mi], b)[0, 1])
    vecinos = {f"{'xyz'[eje]}{paso:+d}": abs(float(np.corrcoef(np.roll(a, paso, axis=eje)[Mi], b)[0, 1]))
               for eje in range(3) for paso in (-1, 1)}
    rss = np.sqrt((np.abs(z) ** 2).sum(-1))
    return {"r_pasa_altos": r0, "r_vecinos_abs": vecinos,
            "r_rss_mascara": float(np.corrcoef(rss.ravel(), mascara.ravel())[0, 1]),
            "alineado": bool(abs(r0) > COCIENTE_PICO * max(vecinos.values()))}


def ajuste_r2s(m: np.ndarray, te_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    A = np.stack([np.ones_like(te_s), -te_s], axis=1)
    L = np.log(np.maximum(m, PISO_LOG)).reshape(-1, len(te_s)).T
    coef = np.linalg.lstsq(A, L, rcond=None)[0]
    forma = m.shape[:-1]
    return (np.exp(coef[0]).reshape(forma).astype(np.float32),
            coef[1].reshape(forma).astype(np.float32))


def region_aire(rss: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    cabeza = ndimage.binary_fill_holes(rss > FRACCION_CABEZA * np.median(rss[mascara]))
    cabeza = ndimage.binary_dilation(cabeza, iterations=DILATA_CABEZA)
    aire = ~cabeza & (ndimage.distance_transform_edt(~mascara) > DISTANCIA_FONDO)
    for eje in range(3):
        otros = tuple(j for j in range(3) if j != eje)
        vacio = np.all(rss == 0, axis=otros)
        idx = [slice(None)] * 3
        idx[eje] = vacio
        aire[tuple(idx)] = False
    return aire


def sigma_rayleigh(m: np.ndarray, aire: np.ndarray) -> dict:
    n = LADO_BLOQUE
    X, Y, Z = (s // n for s in aire.shape)
    corta = (slice(0, X * n), slice(0, Y * n), slice(0, Z * n))
    lleno = aire[corta].reshape(X, n, Y, n, Z, n).all(axis=(1, 3, 5))
    out = {"sigma_n": [], "fraccion_ceros": [], "sigma_cubos_p10_p50_p90": [],
           "voxeles": int(aire.sum()), "cubos": int(lleno.sum())}
    for e in range(m.shape[-1]):
        v = m[..., e].astype(np.float64)
        out["sigma_n"].append(float(np.sqrt(np.mean(v[aire] ** 2) / 2)))
        out["fraccion_ceros"].append(float(np.mean(v[aire] == 0)))
        cubos = np.sqrt((v[corta] ** 2).reshape(X, n, Y, n, Z, n).mean(axis=(1, 3, 5)) / 2)[lleno]
        out["sigma_cubos_p10_p50_p90"].append(
            [float(q) for q in np.percentile(cubos, [10, 50, 90])] if cubos.size else None)
    return out


def arma_sujeto(sujeto: int, directorio: Path = DIRECTORIO) -> dict:
    """Escribe `sujeto{N}.npz` y devuelve su entrada del informe."""
    carpeta = directorio / "procesado" / CARPETA[sujeto] / f"Subject{sujeto}"
    o = ORIENTACION
    phi, vox = _nifti(carpeta, f"phi{o}.nii.gz")
    cosmos, vox_c = _nifti(carpeta, f"cosmos{o}.nii.gz")
    mascara = _nifti(carpeta, f"mask{o}.nii.gz")[0] > 0
    atlas = _nifti(carpeta, f"atlas_modified_{o}.nii.gz")[0]
    tensor = _nifti(carpeta, f"chi_tensor{o}.nii.gz")[0]
    H = scipy.io.loadmat(carpeta / "H_Matrix.mat")
    clave_H = [k for k in H if not k.startswith("__")][0]
    b0_dir = np.asarray(H[clave_H], dtype=np.float64)[o - 1]
    if vox != vox_c or phi.shape != mascara.shape or tensor.shape[:3] != phi.shape:
        raise ValueError(f"sujeto {sujeto}: vóxel {vox}/{vox_c}, formas {phi.shape}, "
                         f"{mascara.shape}, {tensor.shape}")

    archivo_crudo = directorio / "crudo" / f"subject{sujeto}" / f"{o}.mat"
    crudo = _crudo(archivo_crudo)
    te_s = crudo["te_s"] if crudo["te_s"] is not None else np.array(TE_S_POR_DEFECTO)
    z = crudo["z"]
    m = np.abs(z)
    rss = np.sqrt((m.astype(np.float64) ** 2).sum(-1)).astype(np.float32)
    misma_forma = z.shape[:3] == phi.shape
    alin = alineacion(z, te_s, phi, mascara) if misma_forma else {"alineado": False}
    H_crudo_igual = crudo["H"] is not None and bool(np.allclose(crudo["H"], b0_dir, atol=1e-4))
    alineado = misma_forma and alin["alineado"] and H_crudo_igual

    aire = region_aire(rss, mascara) if misma_forma else None
    ruido = sigma_rayleigh(m, aire) if misma_forma else None
    m0, r2s = ajuste_r2s(m, te_s) if misma_forma else (None, None)

    arrays = {"phi": phi.astype(np.float32), "cosmos": cosmos.astype(np.float32),
              "chi33": tensor[..., COMPONENTE_CHI33].astype(np.float32),
              "mascara": mascara, "atlas": atlas.astype(np.int16),
              "voxel_mm": np.asarray(vox), "b0_dir": b0_dir, "te_s": te_s,
              "b0_t": np.float64(crudo.get("B0", np.nan)),
              "cf_hz": np.float64(crudo.get("CF", np.nan)),
              "alineado": np.bool_(alineado)}
    if alineado:
        arrays.update(magnitud_rss=rss, m0=m0, r2s=r2s,
                      sigma_n=np.asarray(ruido["sigma_n"]),
                      sigma_n_rss=np.float64(np.sqrt(np.sum(np.square(ruido["sigma_n"])))))
    salida = directorio / f"sujeto{sujeto}.npz"
    np.savez_compressed(salida, **arrays)

    rel = lambda p: str(p.relative_to(directorio))
    return {
        "salida": rel(salida),
        "de_donde": {
            "phi": rel(carpeta / f"phi{o}.nii.gz"), "cosmos": rel(carpeta / f"cosmos{o}.nii.gz"),
            "mascara": rel(carpeta / f"mask{o}.nii.gz") + " (> 0)",
            "atlas": rel(carpeta / f"atlas_modified_{o}.nii.gz"),
            "chi33": rel(carpeta / f"chi_tensor{o}.nii.gz") + f" [..., {COMPONENTE_CHI33}]",
            "b0_dir": rel(carpeta / "H_Matrix.mat") + f" {clave_H}[{o - 1}]",
            "voxel_mm": "cabecera NIfTI de phi (get_zooms)",
            "te_s, b0_t, cf_hz": rel(archivo_crudo) + (" (TE, B0, CF)" if crudo["te_s"] is not None
                                                      else " (B0, CF); TE por defecto"),
            "magnitud_rss, m0, r2s, sigma_n": (rel(archivo_crudo) + " data, |·| de los 6 ecos, "
                                               f"invertido {INVIERTE_CRUDO}") if alineado
            else "no guardados: crudo no alineado (W = mask1)",
        },
        "forma": list(phi.shape), "voxel_mm": list(vox), "b0_dir": b0_dir.tolist(),
        "H_crudo": None if crudo["H"] is None else crudo["H"].tolist(),
        "H_crudo_igual_fila_1": H_crudo_igual, "forma_crudo": list(z.shape),
        "te_s": te_s.tolist(), "b0_t": crudo.get("B0"), "cf_hz": crudo.get("CF"),
        "alineacion": alin, "alineado": alineado, "ruido": ruido,
        "cosmos_no_nulo_igual_mascara": bool(np.array_equal(cosmos != 0, mascara)),
        "r2s_mascara_p1_p50_p99": (None if r2s is None else
                                   [float(q) for q in np.percentile(r2s[mascara], [1, 50, 99])]),
    }


# --- VERIFICACIÓN ----------------------------------------------------------------------------

def verifica(directorio: Path = DIRECTORIO) -> None:
    cab = (f"{'suj':>3} {'forma':>15} {'vóxel':>13} {'b0_dir':>24} {'a':>6} {'r':>6} "
           f"{'res %':>6} {'a χ33':>6} {'r χ33':>6} {'alin':>5}  sigma_n por eco")
    print(cab)
    print("-" * (len(cab) + 36))
    for s in SUJETOS:
        if not (directorio / f"sujeto{s}.npz").exists():
            print(f"{s:>3} sin sujeto{s}.npz")
            continue
        d = carga_shi2022(directorio, s)
        M = d["mascara"]
        r = ajuste_escala(d["phase"], campo_de(d["chi"], d["kernel"]), M)
        r33 = ajuste_escala(d["phase"], campo_de(d["chi_sti"], d["kernel"]), M)
        sig = np.round(d["sigma_n"], 3).tolist() if d["alineado"] else "-"
        print(f"{s:>3} {str(M.shape):>15} {str(d['voxel_mm'].tolist()):>13} "
              f"{str(np.round(d['b0_dir'], 4).tolist()):>24} {r['a']:6.3f} "
              f"{r['correlacion']:6.3f} {r['residuo_pct']:6.2f} {r33['a']:6.3f} "
              f"{r33['correlacion']:6.3f} {str(d['alineado']):>5}  {sig}", flush=True)
        if s == 1:
            for h in ((1, 0, 0), (0, 1, 0)):
                k = dipolo_angulado(M.shape, d["voxel_mm"], h)
                rh = ajuste_escala(d["phase"], campo_de(d["chi"], k), M)
                print(f"    control, B0 en {h}: a = {rh['a']:.3f}, r = {rh['correlacion']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="accion")
    p_desc = sub.add_parser("descarga", help="baja procesado y crudo (orientación 1) desde OSF")
    p_desc.add_argument("--destino", type=Path, default=DIRECTORIO)
    p_desc.add_argument("--solo-listar", action="store_true")
    p_arma = sub.add_parser("arma", help="convierte NIfTI + crudo HDF5 a sujetoN.npz")
    p_arma.add_argument("--directorio", type=Path, default=DIRECTORIO)
    p_arma.add_argument("--sujetos", type=int, nargs="+", default=list(SUJETOS))
    p_ver = sub.add_parser("verifica", help="verifica escalas y correlaciones de sujetoN.npz")
    p_ver.add_argument("--directorio", type=Path, default=DIRECTORIO)
    args = ap.parse_args()

    if args.accion == "descarga":
        descarga(args.destino, args.solo_listar)
    elif args.accion == "arma":
        ruta = args.directorio / "informe.json"
        informe = json.loads(ruta.read_text()) if ruta.exists() else {}
        for s in args.sujetos:
            informe[f"sujeto{s}"] = e = arma_sujeto(s, args.directorio)
            a = e["alineacion"]
            print(f"sujeto {s}: forma {e['forma']} vóxel {e['voxel_mm']} b0 "
                  f"{np.round(e['b0_dir'], 4).tolist()} alineado {e['alineado']} "
                  f"(r_pa {a.get('r_pasa_altos', float('nan')):+.3f}, vecinos máx "
                  f"{max(a.get('r_vecinos_abs', {'-': float('nan')}).values()):.3f}, r_rss_mask "
                  f"{a.get('r_rss_mascara', float('nan')):.3f}) sigma_n "
                  f"{None if e['ruido'] is None else np.round(e['ruido']['sigma_n'], 3).tolist()}",
                  flush=True)
            ruta.write_text(json.dumps(informe, indent=1, ensure_ascii=False))
    else:
        verifica(getattr(args, "directorio", DIRECTORIO))


if __name__ == "__main__":
    main()
