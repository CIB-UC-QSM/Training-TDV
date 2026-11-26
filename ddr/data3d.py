"""Datos 3D: volúmenes `[D, H, W]`, parches cúbicos con las 48 simetrías del cubo y ruido ciego.

Los volúmenes son los `.npy` float16 en [0, 1] de `datasets/cache_ldm100k3d.py`; un lote de parches
es `[B, 1, P, P, P]` (`[B, 2, P, P, P]` con cubos de borde: limpia y máscara). El parche `i` depende
sólo de `(seed, offset + i)`: reanudar en la iteración k es `offset = k * lote`.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset

from .data import _filtra, add_noise, list_images, psnr

__all__ = [
    "ORIENTACIONES",
    "PatchDataset3D",
    "VolumeDataset3D",
    "esquinas_validas",
    "load_volume",
    "orienta",
    "add_noise",
    "add_noise_ciego",
    "cubo_de_borde_valido",
    "enmascara_cubo",
    "erosiona_cubo",
    "esquinas_borde",
    "psnr",
    "valor_del_borde",
]


# Los números de cada constante, en el bloque final.
UMBRAL_TEJIDO = 0.05   # el de `datasets/cache_ldm100k3d.py`
MIN_TEJIDO = 0.35      # fracción mínima de tejido de un parche, como en los cortes 2D
INTENTOS = 12
EVAL_RECORTE = 128
MARGEN_CEREBRO = 1     # el borde de la máscara es incierto en un vóxel

FUERA_MIN, FUERA_MAX = 0.05, 0.25   # fracción de un cubo de borde fuera de su máscara
EROSION_BORDE = 5                   # χ de Sim2 sobresale 3–5 vóxeles de su máscara
INTENTOS_BORDE = 12
MAX_ESQUINAS_BORDE = 100_000        # por volumen


# --- CARGA -----------------------------------------------------------------------------------

def _carga(path: str | Path, dtype: type) -> np.ndarray:
    """Un `.npy` `[D, H, W]` en `dtype`, sin copiar si ya lo está."""
    a = np.load(path)
    if a.ndim != 3:
        raise ValueError(f"{Path(path).name}: forma {a.shape}, se esperaba [D, H, W]")
    return a.astype(dtype, copy=False)


def load_volume(path: str | Path) -> np.ndarray:
    """Lee un volumen `.npy` como float32 `[D, H, W]`."""
    return _carga(path, np.float32)


def _recorte_centrado(tejido: np.ndarray, r: int) -> tuple[slice, slice, slice]:
    """Ventana de `r`^3 centrada en la caja de `tejido`, corrida hacia adentro si se sale."""
    ventana = []
    for eje, n in enumerate(tejido.shape):
        idx = np.flatnonzero(tejido.any(axis=tuple(a for a in range(3) if a != eje)))
        centro = (int(idx[0]) + int(idx[-1]) + 1) // 2 if idx.size else n // 2
        inicio = min(max(centro - r // 2, 0), n - r)
        ventana.append(slice(inicio, inicio + r))
    return tuple(ventana)


# --- ESQUINAS --------------------------------------------------------------------------------

def _sumas_cubo(m: np.ndarray, q: int) -> np.ndarray:
    """Suma de `m` en cada cubo `q`^3, indexada por su esquina: forma `n - q + 1` por eje."""
    c = np.zeros(tuple(n + 1 for n in m.shape), np.int64)
    c[1:, 1:, 1:] = m.astype(np.int64).cumsum(0).cumsum(1).cumsum(2)
    return (c[q:, q:, q:] - c[:-q, q:, q:] - c[q:, :-q, q:] - c[q:, q:, :-q]
            + c[:-q, :-q, q:] + c[:-q, q:, :-q] + c[q:, :-q, :-q] - c[:-q, :-q, :-q])


def _grilla(forma: tuple[int, ...], patch: int) -> tuple[tuple[int, int, int], type]:
    """La grilla de esquinas de un volumen, `n - patch + 1` por eje, y el dtype de sus índices."""
    grilla = tuple(n - patch + 1 for n in forma)
    return grilla, np.uint32 if np.prod(grilla, dtype=np.int64) <= 2 ** 32 else np.int64


def esquinas_validas(mascara: np.ndarray, patch: int,
                     margen: int = MARGEN_CEREBRO) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Esquinas (índices planos ordenados, y la grilla) de los parches `patch`^3 a `margen` vóxeles
    o más del borde de `mascara`. El borde del volumen cuenta como afuera."""
    mascara = np.asarray(mascara, dtype=bool)
    grilla, tipo = _grilla(mascara.shape, patch)
    q = patch + 2 * margen
    # Las sumas, sólo en la caja de la máscara: ~3x más rápido.
    caja = []
    for eje in range(3):
        idx = np.flatnonzero(mascara.any(axis=tuple(a for a in range(3) if a != eje)))
        if idx.size < q:
            return np.empty(0, tipo), grilla
        caja.append(slice(int(idx[0]), int(idx[-1]) + 1))
    d, h, w = np.nonzero(_sumas_cubo(mascara[tuple(caja)], q) == q ** 3)
    esquinas = np.ravel_multi_index((d + caja[0].start + margen, h + caja[1].start + margen,
                                     w + caja[2].start + margen), grilla)
    return esquinas.astype(tipo), grilla


# --- CUBOS DE BORDE --------------------------------------------------------------------------

def valor_del_borde(limpia: np.ndarray, mascara: np.ndarray) -> float:
    """La media de `limpia` en la capa exterior de `mascara` (el borde del recorte no cuenta como
    afuera)."""
    capa = mascara & ~ndimage.binary_erosion(mascara, border_value=1)
    return float(limpia[capa].mean()) if capa.any() else 0.0


def esquinas_borde(mascara: np.ndarray, patch: int, fuera_max: float = FUERA_MAX,
                   maximo: int = MAX_ESQUINAS_BORDE) -> np.ndarray:
    """Esquinas de los parches que cruzan el borde de `mascara` con a lo sumo `fuera_max` afuera.
    Si hay más de `maximo`, una de cada ceil(n / maximo), en orden."""
    mascara = np.asarray(mascara, dtype=bool)
    _, tipo = _grilla(mascara.shape, patch)
    total = patch ** 3
    s = _sumas_cubo(mascara, patch)
    planos = np.flatnonzero((s >= math.ceil((1 - fuera_max) * total)) & (s < total))
    if planos.size > maximo:
        planos = planos[::-(-planos.size // maximo)]
    return planos.astype(tipo)


def erosiona_cubo(mascara: np.ndarray, erosion: int) -> np.ndarray:
    """La máscara de un cubo erosionada `erosion` vóxeles, con el borde del cubo como adentro; si
    se vaciara, sin erosionar."""
    m = np.asarray(mascara, dtype=bool)
    if erosion > 0:
        erosionada = ndimage.binary_erosion(m, iterations=erosion, border_value=1)
        if erosionada.any():
            return erosionada
    return m


def cubo_de_borde_valido(mascara: np.ndarray) -> bool:
    """Entre FUERA_MIN y FUERA_MAX de los vóxeles afuera, y la máscara conexa (por caras)."""
    fuera = 1.0 - float(np.mean(mascara))
    return FUERA_MIN <= fuera <= FUERA_MAX and ndimage.label(mascara)[1] == 1


def enmascara_cubo(limpia: np.ndarray, mascara: np.ndarray,
                   erosion: int) -> tuple[np.ndarray, np.ndarray]:
    """Un cubo de borde como lo ve el ADMM: (M·(limpia − c), M) en float32, con M erosionada y c
    el valor de la limpia en su capa exterior."""
    m = erosiona_cubo(mascara, erosion)
    c = valor_del_borde(limpia, m)
    return ((limpia - c) * m).astype(np.float32), m.astype(np.float32)


# --- ORIENTACIONES ---------------------------------------------------------------------------
# 6 permutaciones de ejes por 8 combinaciones de flips (la 0, la identidad): el grupo de simetrías
# del cubo, el análogo 3D de los flips y rotaciones de 90° del paper.
ORIENTACIONES: list[tuple[tuple[int, ...], tuple[bool, ...]]] = [
    (perm, flips)
    for perm in itertools.permutations(range(3))
    for flips in itertools.product((False, True), repeat=3)
]


def orienta(vol: np.ndarray, k: int) -> np.ndarray:
    """La k-ésima de `ORIENTACIONES` sobre los tres últimos ejes (permuta y después invierte), como
    vista."""
    perm, flips = ORIENTACIONES[k]
    n = vol.ndim - 3
    vol = vol.transpose(*range(n), *(n + p for p in perm))
    ejes = tuple(n + e for e, f in enumerate(flips) if f)
    return np.flip(vol, ejes) if ejes else vol


# --- RUIDO CIEGO -----------------------------------------------------------------------------

def add_noise_ciego(y: torch.Tensor, sigma_min: float, sigma_max: float, generator=None,
                    noise_scale: float = 255.0, log: bool = False,
                    fraccion_limpias: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Ruido gaussiano con un sigma por muestra, uniforme (o log-uniforme, con `log`) en
    [sigma_min, sigma_max], en las unidades de `add_noise`; con `fraccion_limpias` p, cada muestra
    queda sin ruido con probabilidad p. Devuelve `(ruidosa, sigmas)`."""
    if sigma_min > sigma_max:
        raise ValueError(f"sigma_min {sigma_min} > sigma_max {sigma_max}")
    if log and not sigma_min > 0:
        raise ValueError(f"log: sigma_min {sigma_min} tiene que ser > 0")
    if not 0 <= fraccion_limpias < 1:
        raise ValueError(f"fraccion_limpias {fraccion_limpias} tiene que estar en [0, 1)")
    n = y.shape[0]
    # Orden de los sorteos (fijo): sigmas, limpias, ruido.
    u = torch.rand(n, generator=generator, dtype=y.dtype, device=y.device)
    if log:
        sigmas = torch.exp(math.log(sigma_min) + (math.log(sigma_max) - math.log(sigma_min)) * u)
    else:
        sigmas = sigma_min + (sigma_max - sigma_min) * u
    if fraccion_limpias > 0:
        limpias = torch.rand(n, generator=generator, dtype=y.dtype, device=y.device)
        sigmas = torch.where(limpias < fraccion_limpias, torch.zeros_like(sigmas), sigmas)
    noise = torch.randn(y.shape, generator=generator, dtype=y.dtype, device=y.device)
    escala = (sigmas / noise_scale).view(n, *([1] * (y.ndim - 1)))
    return y + escala * noise, sigmas


# --- DATASETS --------------------------------------------------------------------------------

class PatchDataset3D(Dataset):
    """Parches cúbicos al azar con una de las 48 orientaciones; `__len__` es `length`.

    Con `mascaras` (bool, una por volumen), cada parche es un cubo dentro del cerebro; con
    `fraccion_borde`, esa fracción cruza el borde y todos salen `[2, P, P, P]` (CUBOS DE BORDE).
    El ruido no se agrega acá.
    """

    def __init__(self, files, patch_size=48, length=100_000, seed=0, offset=0, augment=True,
                 min_tejido=MIN_TEJIDO, umbral_tejido=UMBRAL_TEJIDO, intentos=INTENTOS,
                 signo=False, mascaras: Iterable[np.ndarray] | None = None,
                 margen_cerebro=MARGEN_CEREBRO, lote_epoca: int | None = None,
                 fraccion_borde: float = 0.0, erosion_max: int = EROSION_BORDE):
        if intentos < 1:
            raise ValueError(f"intentos = {intentos}: hace falta al menos uno")
        if not 0 <= fraccion_borde <= 1 or (fraccion_borde > 0 and mascaras is None):
            raise ValueError(f"fraccion_borde = {fraccion_borde:g}: va en [0, 1] y pide "
                             "`mascaras`")
        self.fraccion_borde, self.erosion_max = fraccion_borde, erosion_max
        self.patch_size, self.length, self.seed, self.offset = patch_size, length, seed, offset
        self.augment, self.intentos = augment, intentos
        self.min_tejido, self.umbral_tejido = min_tejido, umbral_tejido
        self.signo = signo
        self.files = [Path(f) for f in files]
        self.volumes = [_del_disco(f) for f in self.files]   # leídos a pedido (DEL DISCO)
        for f, v in zip(self.files, self.volumes):
            if min(v.shape) < patch_size:
                raise ValueError(f"{f.name}: volumen {v.shape} menor que el parche {patch_size}")
        self.margen_cerebro = margen_cerebro
        self.esquinas = self.grillas = self.con_esquinas = None
        self.bordes = self.bits = None
        if mascaras is not None:
            self._indexa(mascaras)
        # Con `lote_epoca`, cada época recorre los volúmenes en una permutación, un parche por
        # volumen, cortada a un múltiplo del lote; sin ella, el volumen se sortea con reemplazo.
        candidatos = len(self.volumes) if self.con_esquinas is None else len(self.con_esquinas)
        if lote_epoca is not None and not 1 <= lote_epoca <= candidatos:
            raise ValueError(f"lote_epoca = {lote_epoca}: tiene que estar en [1, {candidatos}]")
        self.parches_por_epoca = (None if lote_epoca is None
                                  else candidatos // lote_epoca * lote_epoca)

    def _indexa(self, mascaras: Iterable[np.ndarray]) -> None:
        """Las esquinas válidas de cada volumen, y los volúmenes que tienen alguna. Las máscaras
        no se guardan (salvo en bits, con cubos de borde): 2 000 juntas serían ~10 GB."""
        self.esquinas, self.grillas = [], []
        if self.fraccion_borde > 0:
            self.bordes, self.bits = [], []
        for k, m in enumerate(mascaras):
            if k == len(self.files):
                raise ValueError(f"más máscaras que volúmenes ({len(self.files)})")
            m = np.asarray(m)
            if m.dtype != bool or m.shape != self.volumes[k].shape:
                raise ValueError(f"{self.files[k].name}: máscara {m.dtype} {m.shape}, se "
                                 f"esperaba bool {self.volumes[k].shape}, la forma del volumen")
            esquinas, grilla = esquinas_validas(m, self.patch_size, self.margen_cerebro)
            self.esquinas.append(esquinas)
            self.grillas.append(grilla)
            if self.fraccion_borde > 0:
                self.bordes.append(esquinas_borde(m, self.patch_size))
                self.bits.append(np.packbits(m, axis=-1))
        if len(self.esquinas) != len(self.files):
            raise ValueError(f"{len(self.esquinas)} máscaras para {len(self.files)} volúmenes")
        # Con cubos de borde, un volumen sin cubos de adentro entra igual y da sólo de borde.
        self.con_esquinas = [k for k, e in enumerate(self.esquinas)
                             if e.size or (self.bordes is not None and self.bordes[k].size)]
        lado = self.patch_size + 2 * self.margen_cerebro
        if not self.con_esquinas:
            raise ValueError(f"ningún volumen de {len(self.files)} tiene un cubo de {lado}^3 "
                             f"(parche {self.patch_size}^3 y margen {self.margen_cerebro}) entero "
                             "dentro de su máscara")
        sin = [f.name for k, f in enumerate(self.files) if k not in self.con_esquinas]
        if sin:
            warnings.warn(f"{len(sin)} de {len(self.files)} volúmenes sin un cubo de {lado}^3 "
                          f"dentro de su máscara quedan fuera del sorteo: {sin[:5]}", stacklevel=3)

    @classmethod
    def from_root(cls, root, splits, **kw):
        return cls(list_images(root, splits), **kw)

    def __len__(self) -> int:
        return self.length

    def _volumen_de(self, muestra: int, rng: np.random.Generator, n: int) -> int:
        """Cuál de los `n` candidatos da la muestra global `muestra`: al azar con reemplazo o, con
        épocas, su lugar en la permutación de su época."""
        if self.parches_por_epoca is None:
            return int(rng.integers(n))
        epoca, lugar = divmod(muestra, self.parches_por_epoca)
        return int(np.random.default_rng((self.seed, epoca, 1)).permutation(n)[lugar])

    def __getitem__(self, index: int) -> torch.Tensor:
        # Semilla por índice global: sin estado compartido entre workers ni al reanudar. El orden
        # de los sorteos fija los parches (bloque final, SORTEOS).
        rng = np.random.default_rng((self.seed, self.offset + index))
        size = self.patch_size
        if self.esquinas is None:
            vol = self.volumes[self._volumen_de(self.offset + index, rng, len(self.volumes))]
            for _ in range(self.intentos):   # si ninguno pasa, queda el último
                d, h, w = (int(rng.integers(n - size + 1)) for n in vol.shape)
                patch = vol[d:d + size, h:h + size, w:w + size]
                if (patch > self.umbral_tejido).mean() >= self.min_tejido:
                    break
        else:
            k = self.con_esquinas[self._volumen_de(self.offset + index, rng,
                                                   len(self.con_esquinas))]
            de_borde = self.fraccion_borde > 0 and (
                (rng.random() < self.fraccion_borde and self.bordes[k].size > 0)
                or self.esquinas[k].size == 0)
            if de_borde:
                (d, h, w), m, _ = self.cubo_de_borde(k, rng)
                return self._con_mascara(self.volumes[k][d:d + size, h:h + size, w:w + size],
                                         m, rng)
            esquinas = self.esquinas[k]
            plano = int(esquinas[rng.integers(len(esquinas))])
            d, h, w = (int(i) for i in np.unravel_index(plano, self.grillas[k]))
            patch = self.volumes[k][d:d + size, h:h + size, w:w + size]
            if self.fraccion_borde > 0:
                return self._con_mascara(patch, None, rng)

        if self.augment:
            patch = orienta(patch, int(rng.integers(len(ORIENTACIONES))))
        patch = np.ascontiguousarray(patch, dtype=np.float32)
        if self.signo and rng.random() < 0.5:
            patch *= -1.0
        return torch.from_numpy(patch)[None]

    def cubo_de_borde(self, k: int, rng: np.random.Generator):
        """Sortea (esquina, erosión) del volumen `k` hasta un cubo de borde válido, a lo sumo
        INTENTOS_BORDE veces (si no, el último). Devuelve (esquina, máscara, intentos)."""
        size, esquinas = self.patch_size, self.bordes[k]
        for intento in range(1, INTENTOS_BORDE + 1):
            plano = int(esquinas[rng.integers(len(esquinas))])
            d, h, w = (int(i) for i in np.unravel_index(plano, self.grillas[k]))
            m = np.unpackbits(self.bits[k][d:d + size, h:h + size], axis=-1)[..., w:w + size]
            m = erosiona_cubo(m.astype(bool), int(rng.integers(self.erosion_max + 1)))
            if cubo_de_borde_valido(m):
                break
        return (d, h, w), m, intento

    def _con_mascara(self, patch: np.ndarray, m: np.ndarray | None,
                     rng: np.random.Generator) -> torch.Tensor:
        """`[2, P, P, P]`: la limpia y la máscara. Uno de adentro (`m` None) sale con la máscara
        en 1 y sin tocar; uno de borde, como lo ve el ADMM (`enmascara_cubo`)."""
        m = np.ones((self.patch_size,) * 3, bool) if m is None else m
        par = np.stack([patch.astype(np.float32), m.astype(np.float32)])
        if self.augment:
            par = orienta(par, int(rng.integers(len(ORIENTACIONES))))
        par = np.ascontiguousarray(par, dtype=np.float32)
        if self.signo and rng.random() < 0.5:
            par[0] *= -1.0
        if not par[1].all():
            par[0], par[1] = enmascara_cubo(par[0], par[1] > 0, 0)
        return torch.from_numpy(par)


class VolumeDataset3D(Dataset):
    """Volúmenes de evaluación: un recorte fijo de `recorte`^3 centrado en la caja del tejido.

    Con `mascaras` (carpeta de `<sujeto>.npy`), `cerebro` guarda la máscara de cada uno con la
    misma ventana. Un volumen menor que el recorte es un error: no se rellena.
    """

    def __init__(self, files, recorte=EVAL_RECORTE, umbral_tejido=UMBRAL_TEJIDO,
                 names: Sequence[str] | None = None, mascaras: str | Path | None = None):
        self.files = _filtra(files, names)
        self.recorte = recorte
        self.recortes = []
        self.cerebro = None if mascaras is None else []
        for f in self.files:
            vol = load_volume(f)
            if min(vol.shape) < recorte:
                raise ValueError(f"{f.name}: volumen {vol.shape} menor que el recorte {recorte}")
            ventana = _recorte_centrado(vol > umbral_tejido, recorte)
            self.recortes.append(np.ascontiguousarray(vol[ventana]))
            if mascaras is not None:
                m = _carga(Path(mascaras) / f.name, bool)
                if m.shape != vol.shape:
                    raise ValueError(f"{f.name}: máscara {m.shape} y volumen {vol.shape}")
                self.cerebro.append(np.ascontiguousarray(m[ventana]))

    @classmethod
    def from_root(cls, root, split, names=None, **kw):
        return cls(list_images(root, (split,)), names=names, **kw)

    def __len__(self) -> int:
        return len(self.recortes)

    def __getitem__(self, index: int):
        return torch.from_numpy(self.recortes[index])[None], self.files[index].stem


def _del_disco(path: str | Path) -> np.ndarray:
    """Un `.npy` float16 `[D, H, W]` mapeado del disco, de sólo lectura, sin dejar un descriptor
    abierto; en otro tipo, en RAM y convertido a float16, como `_carga` (DEL DISCO)."""
    import mmap
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        lee = (np.lib.format.read_array_header_1_0 if version == (1, 0)
               else np.lib.format.read_array_header_2_0)
        forma, fortran, tipo = lee(f)
        if tipo != np.float16 or len(forma) != 3:
            return _carga(path, np.float16)
        inicio = f.tell()
        mapa = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ, trackfd=False)
    # La cache sale en orden de Fortran, el del NIfTI: `np.load` la deja así también en RAM.
    return np.frombuffer(mapa, np.float16, math.prod(forma), inicio).reshape(
        forma, order="F" if fortran else "C")

'''
# --- TEJIDO Y RECORTES -----------------------------------------------------------------------
# Medido sobre 200 volúmenes de LDM_100k normalizados:
# MIN_TEJIDO = 0.35 rechaza el 6.5 % de los parches 48^3 (el peor volumen, 13.2 %), y con
# INTENTOS = 12 que fallen todos tiene probabilidad ≤ 3e-11. El filtro no es del paper: acá un
# tercio del cubo puede ser aire. EVAL_RECORTE = 128 entra en la caja del tejido de los 200
# (mínimo 144, 195, 144 por eje), así que el recorte centrado no toca el borde del campo.

# --- CUBOS DE CEREBRO ------------------------------------------------------------------------
# LDM_100k no está skull-stripped: sin `mascaras`, sólo el 4 % de los parches cae entero en el
# cerebro. La máscara es deepbet ∩ HD-BET sin TTA (`datasets/mascaras_ldm100k3d.py`). Una esquina
# es válida si el cubo (P + 2·MARGEN_CEREBRO)^3 que la rodea cae entero en la máscara (suma
# acumulada 3D; `tests/test_data3d.py` lo compara con la definición). MARGEN_CEREBRO = 1: HD-BET
# con y sin TTA difieren en ~1 vóxel; con 0, el 0.3 % de los cubos 48^3 toca lo que la de TTA
# excluye, con 1, el 0.0 %, y con 2 se pierde otro 22 % de esquinas (docs/porque-del-codigo.md,
# MÁSCARA DE CEREBRO).

# --- CUBOS DE BORDE --------------------------------------------------------------------------
# Un cubo de borde es la entrada del ADMM en chico: M·(limpia − c) + M·ruido, con c el valor de
# la limpia en la capa exterior de M (el mismo que centra la validación) y la pérdida sólo en M
# (el ruido y la pérdida, en `train3d.py`). M es la del cerebro erosionada al azar 0–EROSION_BORDE
# vóxeles. Las candidatas son las esquinas con algo afuera y a lo sumo FUERA_MAX sin erosionar (la
# erosión sólo agrega afuera); se guardan como mucho MAX_ESQUINAS_BORDE. La máscara viaja
# empaquetada en bits en el último eje (~0.6 MB por volumen). Detalle y mediciones:
# docs/porque-del-codigo.md, CUBOS DE BORDE.

# --- SORTEOS ---------------------------------------------------------------------------------
# Orden en `PatchDataset3D.__getitem__`, del generador `(seed, offset + index)`: 1. el volumen;
# 2. la esquina (sin máscaras, tres enteros por intento; con ellas, un índice de su lista);
# 3. la orientación, si `augment`; 4. el signo, si `signo`. Con `fraccion_borde` > 0 va un sorteo
# más entre 1 y 2 (¿de borde?), y en los de borde 2 son pares (esquina, erosión). Los aumentos de
# intensidad van al final para que prenderlos no cambie la geometría. Sin las opciones el flujo
# es bit a bit el mismo: `tests/test_data3d.py` lo fija con el sha256 de 50 parches.
# En `add_noise_ciego` el sorteo de los sigmas va antes que el ruido: con sigma_min == sigma_max
# el ruido NO es el de `add_noise`.

# --- DEL DISCO -------------------------------------------------------------------------------
# En RAM, un volumen de la cache ocupa ~10 MB y su índice ~1.2 MB (esquinas 0.22, de borde 0.35,
# bits 0.64): 2 000 son ~22 GB y 8 000, ~90 GB. Del disco, la RAM es el índice (8 000: ~9.4 GB)
# y los volúmenes quedan en la caché de páginas del sistema mientras quepan; los workers del
# DataLoader (fork) comparten las dos. Un parche 48^3 cuesta 0.27 ms en RAM, 0.75 ms del disco con
# la caché tibia y 2.6 ms en frío (NVMe, en la máquina del autor, 2026-11-25): un lote de 48, a lo
# sumo ~0.13 s contra ~31 s de la iteración. Los parches son bit a bit los mismos (el sha256 de
# `tests/test_data3d.py`). Sin descriptor: `np.load(mmap_mode="r")` deja uno abierto por archivo,
# y 8 000 pasan el límite de 1 024 que pone systemd a una unidad (`trackfd=False`, Python 3.13).
'''
