"""El ajuste multi-eco complejo no lineal de FANSI (`MultiechoFit/nlme_tik.m`) y el desenvolvido
laplaciano con que arranca (`Unwrapping/unwrap.m` y `unwrapLaplacian.m`), en torch, y la
desviación del campo por propagación del error (MEDI-style).

Modelo por vóxel y eco j: S_j = m_j·exp(i·(θ + b·TE_j)), con b en rad/ms (TE en ms) y θ el
offset. `nlme_tik` minimiza Σ_j W_j·(1 − cos(z_j − φ_j)) + (λ/2)·θ² con z_j = TE_j·b + θ por ADMM
(W = peso², peso = magnitud en [0, 1]):

- arranque (nlme_tik.m:85-116): b y θ de los ecos 1 y 2 desenvueltos (`desenvuelve`), y z_j la
  fase con los 2π que la acercan a TE_j·b + θ (cinco pasadas, :110-112);
- b y θ cerrados por mínimos cuadrados sobre z − s (:119-140, la matriz A con λ/μ en θ);
- z_j por Newton sobre W·sin(z − φ) + μ·z − rhs (:151-169), hasta 50 pasos o un paso relativo
  ≤ `delta_tol`, y el dual s_j += TE_j·b + θ − z_j (:171-173);
- corta con el update de b < `tol_update` (%) y t > 25 (:142-147);
- `lnoise` y `cnoise` (:181-189): el residuo de fase y el complejo, RMS sobre los ecos.

Ojo, tres apartamientos del original, los tres a propósito:
- `lnoise` usa el residuo envuelto, angle(exp(i·(y − φ))): el de :185 es (y − φ)², pensado para
  fase ya desenvuelta, y con la fase envuelta del challenge sumaría múltiplos de 2π.
- El laplaciano de `unwrapLaplacian.m:41-53` centra el delta con `fftshift`, que en una dimensión
  impar (205 en Sim2) lo deja en el índice N − 1 y no en 0: el operador queda corrido un vóxel.
  Acá el núcleo es el laplaciano discreto de 7 puntos en Fourier, Σ_d (2·cos(2π·k_d) − 2)/h_d²,
  que es lo que el original da con N par.
- `n_std` no es de FANSI: es la desviación de b por mínimos cuadrados pesados con varianza de fase
  σ²/m_j² en cada eco (la que MEDI llama N_std en `Fit_ppm_complex`), con σ la del ruido complejo
  por componente.
"""
from __future__ import annotations

import math

import numpy as np
import torch

# --- PARÁMETROS DE nlme_tik ------------------------------------------------------------------
MU = 1.0             # nlme_tik.m:43, el default
MAX_ITER = 300       # nlme_tik.m:49, «recommended = 300»
TOL_UPDATE = 0.1     # nlme_tik.m:55, en %
DELTA_TOL = 1e-6     # nlme_tik.m:66
NEWTON_MAX = 50      # nlme_tik.m:161
ITER_MINIMAS = 25    # nlme_tik.m:145, no corta antes
# script_DICOM_Philips.m:266, «a small regularization weight for denoising purposes» (lo usa con
# nlme_L2gradient; el mismo valor para la Tikhonov de θ: con nE = 4 en la matriz, λ/μ no pesa).
LAMBDA = 3e-4
PASADAS_ARRANQUE = 5  # nlme_tik.m:110
PASADAS_UNWRAP = 150  # unwrap.m:16


# --- DESENVOLVIDO ----------------------------------------------------------------------------

def _laplaciano_k(forma, voxel) -> np.ndarray:
    f = np.meshgrid(*(np.fft.fftfreq(n) for n in forma), indexing="ij")
    return sum((2 * np.cos(2 * np.pi * fd) - 2) / h ** 2 for fd, h in zip(f, voxel))


def desenvuelve_laplaciano(fase: np.ndarray, voxel=(1.0, 1.0, 1.0)) -> np.ndarray:
    """`unwrapLaplacian.m:65-68` (Schofield y Zhu, 2003): ∇⁻²[cos φ·∇² sin φ − sin φ·∇² cos φ],
    la solución aproximada (no difiere de la verdadera en múltiplos de 2π)."""
    L = _laplaciano_k(fase.shape, voxel)
    inv = np.zeros_like(L)
    no_nulo = np.abs(L) >= 1e-10                 # :61-62
    inv[no_nulo] = 1 / L[no_nulo]
    lap = lambda x: np.real(np.fft.ifftn(L * np.fft.fftn(x)))
    s, c = np.sin(fase), np.cos(fase)
    return np.real(np.fft.ifftn(inv * np.fft.fftn(c * lap(s) - s * lap(c))))


def desenvuelve(fase: np.ndarray, voxel=(1.0, 1.0, 1.0)) -> np.ndarray:
    """`unwrap.m:12-24`: la fase con los múltiplos enteros de 2π que la acercan a la solución
    laplaciana, iterado hasta que Σ|cambio| < 1."""
    puw = desenvuelve_laplaciano(fase, voxel)
    out = fase.astype(np.float64)
    for _ in range(PASADAS_UNWRAP):
        viejo = out
        out = out + 2 * np.pi * np.round((puw - out) / (2 * np.pi))
        if np.abs(viejo - out).sum() < 1:
            break
    return out


# --- AJUSTE ----------------------------------------------------------------------------------

def nlme_tik(fase: np.ndarray, TE, peso: np.ndarray | None = None, *, lam: float = LAMBDA,
             mu: float = MU, max_iter: int = MAX_ITER, tol_update: float = TOL_UPDATE,
             delta_tol: float = DELTA_TOL, b0: np.ndarray | None = None,
             theta0: np.ndarray | None = None, voxel=(1.0, 1.0, 1.0),
             device: str | torch.device = "cpu", verboso: bool = False) -> dict:
    """`nlme_tik.m` entero. `fase` [..., nE] en radianes (envuelta vale), `TE` en ms, `peso`
    [..., nE] la magnitud en [0, 1] (se eleva al cuadrado, :63). Sin `b0`/`theta0`, el arranque
    de :89-103 con los ecos 1 y 2 desenvueltos (sólo si la fase es un volumen 3D por eco).
    Devuelve numpy float64: `b` (rad/ms), `theta` (rad), `lnoise`, `cnoise` e `iter`."""
    TE = [float(t) for t in TE]
    nE = len(TE)
    if peso is None:
        peso = np.ones_like(fase)
    if b0 is None or theta0 is None:
        u1, u2 = (desenvuelve(fase[..., i], voxel) for i in (0, 1))
        if b0 is None:
            b0 = (u2 - u1) / (TE[1] - TE[0])                        # :92
        if theta0 is None:
            theta0 = (TE[0] * u2 - TE[1] * u1) / (TE[0] - TE[1])    # :102
    dt = torch.float64
    phi = torch.as_tensor(fase, dtype=dt, device=device)
    W = torch.as_tensor(peso, dtype=dt, device=device) ** 2
    b = torch.as_tensor(b0, dtype=dt, device=device).clone()
    theta = torch.as_tensor(theta0, dtype=dt, device=device).clone()
    te = torch.tensor(TE, dtype=dt, device=device)

    # Arranque de z: la fase con los 2π del modelo (:106-114).
    modelo = b[..., None] * te + theta[..., None]
    z = phi.clone()
    for _ in range(PASADAS_ARRANQUE):
        z = z + 2 * math.pi * torch.round((modelo - z) / (2 * math.pi))
    s = torch.zeros_like(z)

    A1, A2 = sum(t * t for t in TE), sum(TE)                         # :119-123
    A4 = nE + lam / mu
    dA = A1 * A4 - A2 * A2
    t = 0
    for t in range(1, max_iter + 1):
        b_prev = b
        zs = z - s
        F1 = (zs * te).sum(-1)
        F2 = zs.sum(-1)
        b = (A4 * F1 - A2 * F2) / dA                                  # :139-140
        theta = (A1 * F2 - A2 * F1) / dA
        b_update = (100 * torch.linalg.vector_norm(b - b_prev)
                    / torch.linalg.vector_norm(b)).item()
        if verboso:
            print(f"Iter: {t}   Update: {b_update:.4g}", flush=True)
        if b_update < tol_update and t > ITER_MINIMAS:
            break
        if t < max_iter:
            rhs = mu * (s + b[..., None] * te + theta[..., None])       # :151-155
            z = rhs / mu
            delta, inn = math.inf, 0
            while delta > delta_tol and inn < NEWTON_MAX:                # :159-169
                inn += 1
                norm_old = torch.linalg.vector_norm(z)
                update = ((W * torch.sin(z - phi) + mu * z - rhs)
                          / (W * torch.cos(z - phi) + mu))
                z = z - update
                delta = (torch.linalg.vector_norm(update) / norm_old).item()
            s = s + b[..., None] * te + theta[..., None] - z           # :171-173

    y = theta[..., None] + b[..., None] * te                          # :181-189
    res = torch.angle(torch.exp(1j * (y - phi)))
    lnoise = torch.sqrt((res ** 2).mean(-1))
    cnoise = torch.sqrt((W * torch.abs(torch.exp(1j * y) - torch.exp(1j * phi)) ** 2).mean(-1))
    a = lambda x: x.cpu().numpy()
    return {"b": a(b), "theta": a(theta), "lnoise": a(lnoise), "cnoise": a(cnoise), "iter": t,
            "residuo_fase": a(res)}


# --- DESVIACIÓN DEL CAMPO --------------------------------------------------------------------

def var_b_unitaria(magnitud: np.ndarray, TE, theta_libre: bool = True) -> np.ndarray:
    """Var(b)/σ² del ajuste lineal pesado θ + b·TE_j con varianza de fase σ²/m_j² por eco, w = m²:
    con θ libre, Σw / (Σw·Σw·TE² − (Σw·TE)²); con θ fijo, 1/Σw·TE². En (rad/ms)² por unidad de σ²
    (σ en las unidades de m). Es la cota de Cramér-Rao del ajuste complejo con ruido chico."""
    te = np.asarray(TE, dtype=np.float64)
    w = magnitud.astype(np.float64) ** 2
    S0, S1, S2 = w.sum(-1), (w * te).sum(-1), (w * te * te).sum(-1)
    num, det = (S0, S0 * S2 - S1 * S1) if theta_libre else (np.ones_like(S2), S2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(det > 0, num / det, np.inf)


def sigma_residuo(magnitud: np.ndarray, residuo_fase: np.ndarray, parametros: int = 2) -> np.ndarray:
    """σ² por vóxel del residuo tangencial: Σ_j m_j²·sin²(r_j)/(nE − parametros), con r el
    residuo de fase del ajuste (2 parámetros con θ libre, 1 con θ fijo); su media en tejido sano
    estima el σ² del ruido complejo por componente (el ruido tangencial de m·e^{iφ} es m·sin r)."""
    nE = magnitud.shape[-1]
    return ((magnitud.astype(np.float64) ** 2 * np.sin(residuo_fase) ** 2).sum(-1)
            / (nE - parametros))


# --- RELAXOMETRÍA CON TV ---------------------------------------------------------------------
# Defaults de `Relaxometry/nlT2sTV.m` (:36-82) y los del script que la llama
# (`script_DICOM_Philips.m:104-108`: alpha1 = 1e-3, mu1 = 25·alpha1, la magnitud en [0, 1]).
ALPHA1_T2S = 1e-3
MU1_T2S = 25 * ALPHA1_T2S
MU2_T2S = 1.0          # :39
ITER_T2S = 50          # :52
TOL_T2S = 1.0          # :58, en %
DELTA_T2S = 1e-4       # :79
NEWTON_T2S = 20        # :181
Z2_INICIAL = 1e-4      # :108, `precond`
R2_INICIAL = 1e-2      # :98
PISO_R2 = 1e-3         # :136 y :195


def nlT2sTV(magnitud: np.ndarray, te_ms, *, alpha1: float = ALPHA1_T2S, mu1: float = MU1_T2S,
            mu2: float = MU2_T2S, max_iter: int = ITER_T2S, tol_update: float = TOL_T2S,
            delta_tol: float = DELTA_T2S, verboso: bool = False) -> dict:
    """`Relaxometry/nlT2sTV.m` por línea, en float32 como su `single`, con `weight` y `regweight`
    en uno (sus defaults, :62-76) y `precond` (:101-111): m_j = m0·exp(−r2·TE_j) con TV anisótropa
    sobre r2 (en 1/ms), por ADMM con el split z2 ≈ r2 resuelto por Newton. `magnitud` [..., nE] en
    [0, 1]. Devuelve `m0`, `r2`, `iter` y `update` (el último, en %). Ojo, como el original: el m0
    que sale es el de la última iteración que no cortó (el corte de :141 llega antes de :150)."""
    dt = torch.float32
    te = [float(t) for t in te_ms]
    W = 1.0                                                      # :86, weight = 1
    magn = torch.as_tensor(magnitud, dtype=dt) * W               # :88
    N = magn.shape[:3]
    zx, zy, zz = (torch.zeros(N, dtype=dt) for _ in range(3))
    sx, sy, sz = (torch.zeros(N, dtype=dt) for _ in range(3))
    r2 = torch.full(N, R2_INICIAL, dtype=dt)
    m0 = 1.2 * magn[..., 0]                                      # :99
    z2 = torch.full(N, Z2_INICIAL, dtype=dt)
    s2 = torch.zeros(N, dtype=dt)
    k = [torch.arange(n, dtype=torch.float64) for n in N]        # :116-126
    E = [(1 - torch.exp(2j * math.pi * ki / n)).to(torch.complex64) for ki, n in zip(k, N)]
    E1, E2, E3 = E[0][:, None, None], E[1][None, :, None], E[2][None, None, :]
    EE2 = (E1.conj() * E1 + E2.conj() * E2 + E3.conj() * E3).real
    eps = float(np.finfo(np.float32).eps)
    fft, ifft = torch.fft.fftn, torch.fft.ifftn
    t, r2_update = 0, math.inf
    for t in range(1, max_iter + 1):
        tx = E1.conj() * fft(zx - sx)                            # :131-136
        ty = E2.conj() * fft(zy - sy)
        tz = E3.conj() * fft(zz - sz)
        r2_prev = r2
        r2 = torch.clamp(torch.real(ifft((mu1 * (tx + ty + tz) + mu2 * fft(z2 - s2))
                                         / (eps + mu2 + mu1 * EE2))), PISO_R2, 2.0 / te[0])
        r2_update = (100 * torch.linalg.vector_norm(r2 - r2_prev)
                     / torch.linalg.vector_norm(r2)).item()
        if verboso:
            print(f"Iter: {t}   Update: {r2_update:.4g}", flush=True)
        if r2_update < tol_update:                               # :141
            break
        ll = alpha1 / mu1
        if t < max_iter:
            num = sum(magn[..., j] * torch.exp(-te[j] * z2) for j in range(len(te)))   # :150-156
            den = sum(W * torch.exp(-2 * te[j] * z2) for j in range(len(te)))
            m0 = torch.clamp(num / (den + eps), min=0.0)
            Fx = fft(r2)                                         # :162-169
            dx, dy, dz = (torch.real(ifft(Ei * Fx)) for Ei in (E1, E2, E3))
            zx = torch.clamp((dx + sx).abs() - ll, min=0) * torch.sign(dx + sx)
            zy = torch.clamp((dy + sy).abs() - ll, min=0) * torch.sign(dy + sy)
            zz = torch.clamp((dz + sz).abs() - ll, min=0) * torch.sign(dz + sz)
            sx, sy, sz = sx + dx - zx, sy + dy - zy, sz + dz - zz   # :172-174
            delta, inn = math.inf, 0                             # :179-197
            while delta > delta_tol and inn < NEWTON_T2S:
                inn += 1
                norm_old = torch.linalg.vector_norm(z2)
                up = torch.zeros(N, dtype=dt)
                down = torch.zeros(N, dtype=dt)
                for j, tj in enumerate(te):
                    e = torch.exp(-tj * z2)
                    up = up - tj * e * (W * m0 * e - magn[..., j])
                    down = down + tj * tj * e * (2 * W * m0 * e - magn[..., j])
                update = (m0 * up + mu2 * (z2 - s2 - r2)) / (m0 * down + mu2 + eps)
                z2 = torch.clamp(z2 - update, min=PISO_R2)
                delta = (torch.linalg.vector_norm(update) / norm_old).item()
            s2 = s2 + r2 - z2                                    # :200
    return {"m0": m0.numpy(), "r2": r2.numpy(), "iter": t, "update": r2_update}
