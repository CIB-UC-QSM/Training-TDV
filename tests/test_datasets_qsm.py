"""Pruebas en CPU de los módulos QSM de `datasets/` (`fit_multieco`, `challenge2016`, `shi2022`) y
de las herramientas reutilizables de `scripts/` (`evalua_qsm`, `pares_trazas_3d`, `poder_logrank`,
`congela_corrida`). Las verificaciones sobre datos in vivo se saltean si la carpeta opcional no
está presente en el clon.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.io
from scipy import ndimage

from datasets import challenge2016 as c2016
from datasets import shi2022 as shi
from datasets.fit_multieco import desenvuelve, nlT2sTV, nlme_tik, sigma_residuo, var_b_unitaria
from scripts import evalua_qsm, pares_trazas_3d, poder_logrank

REPO = Path(__file__).resolve().parents[1]
ENTORNO = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2",
           "MKL_NUM_THREADS": "2"}
TE = (4.0, 12.0, 20.0, 28.0)
SIGMA = 0.02


# --- AJUSTE MULTI-ECO Y RELAXOMETRÍA (datasets/fit_multieco.py) ------------------------------

def _fantoma_multieco(semilla=0):
    g = np.random.default_rng(semilla)
    forma = (24, 28, 32)
    x = np.meshgrid(*(np.arange(n) - n / 2 for n in forma), indexing="ij")
    r2 = sum((xi / 6.0) ** 2 for xi in x)
    b = 0.5 * np.exp(-r2) - 0.2 * np.exp(-sum(((xi - 3) / 4.0) ** 2 for xi in x))
    theta = 0.8 * np.sin(x[0] / 10.0) + 0.3
    m = np.stack([np.exp(-t / 30.0) * np.ones(forma) for t in TE], -1)
    S = m * np.exp(1j * (theta[..., None] + b[..., None] * np.asarray(TE)))
    S = S + SIGMA * (g.standard_normal(S.shape) + 1j * g.standard_normal(S.shape))
    return b, theta, np.abs(S), np.angle(S)


def _relaxometria():
    forma = (16, 18, 20)
    adentro = np.zeros(forma, bool)
    adentro[4:12, 5:13, 6:14] = True
    r2 = np.where(adentro, 0.06, 0.03)
    m0 = np.where(adentro, 0.5, 0.8)
    mag = m0[..., None] * np.exp(-r2[..., None] * np.asarray(TE))
    return m0, r2, mag


def test_desenvuelve_y_nlme_tik_recuperan_b_theta_y_sigma():
    b, theta, mag, fase = _fantoma_multieco(0)
    assert np.abs(b[..., None] * np.asarray(TE) + theta[..., None]).max() > 3 * np.pi
    sin_ruido = np.angle(np.exp(1j * (b * TE[1] + theta)))
    assert np.ptp(desenvuelve(sin_ruido) - (b * TE[1] + theta)) < 1e-6

    out = nlme_tik(fase, TE, mag / mag.max())
    err_b = out["b"] - b
    err_t = np.angle(np.exp(1j * (out["theta"] - theta)))
    assert np.abs(err_b).max() < 0.05 and np.abs(err_t).max() < 0.5
    pred = np.sqrt(SIGMA ** 2 * var_b_unitaria(mag, TE)).mean()
    rms = np.sqrt(np.mean(err_b ** 2))
    assert 0.85 < rms / pred < 1.15, (rms, pred)
    s2 = sigma_residuo(mag, out["residuo_fase"]).mean()
    assert 0.8 < np.sqrt(s2) / SIGMA < 1.2


def test_nlT2sTV_recupera_m0_r2_y_converge_al_loglineal_sin_tv():
    m0, r2, mag = _relaxometria()
    out = nlT2sTV(mag, TE)
    assert np.abs(out["m0"] / m0 - 1).max() < 0.03
    assert np.abs(out["r2"] / r2 - 1).max() < 0.05

    g = np.random.default_rng(2)
    ruidosa = np.abs(mag + 0.01 * (g.standard_normal(mag.shape) + 1j * g.standard_normal(mag.shape)))
    te = np.asarray(TE)
    A = np.stack([np.ones_like(te), -te], 1)
    c = np.linalg.lstsq(A, np.log(ruidosa).reshape(-1, len(te)).T, rcond=None)[0]
    m0_ll = np.exp(c[0]).reshape(m0.shape)
    sin_tv = nlT2sTV(ruidosa, TE, alpha1=1e-9, mu1=25e-9, max_iter=200, tol_update=1e-3)
    con_tv = nlT2sTV(ruidosa, TE)
    d_sin = np.abs(sin_tv["m0"] - m0_ll).mean()
    d_con = np.abs(con_tv["m0"] - m0_ll).mean()
    assert d_sin < 0.01 and d_sin < d_con


# --- KERNELS Y RUIDO DE CHALLENGE2016 Y SHI2022 ----------------------------------------------

def _dipolo_fansi_literal(N, res):
    rango = [np.arange(-np.floor(n / 2), np.ceil(n / 2)) for n in N]
    ky, kx, kz = np.meshgrid(rango[1], rango[0], rango[2])
    kx = kx / np.abs(kx).max() / res[0]
    ky = ky / np.abs(ky).max() / res[1]
    kz = kz / np.abs(kz).max() / res[2]
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[k2 == 0] = np.finfo(float).eps
    k = np.fft.ifftshift(1 / 3 - kz ** 2 / k2)
    k[0, 0, 0] = 0.0
    return k


def _dipolo_angulado_literal(N, res, h):
    res = np.asarray(res, dtype=float) / max(res)
    rango = [np.arange(-np.floor(n / 2), np.ceil(n / 2)) for n in N]
    ky, kx, kz = np.meshgrid(rango[1], rango[0], rango[2])
    kx = kx / np.abs(kx).max() / res[0]
    ky = ky / np.abs(ky).max() / res[1]
    kz = kz / np.abs(kz).max() / res[2]
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[k2 == 0] = np.finfo(float).eps
    k = np.fft.ifftshift(1 / 3 - (kx * h[0] + ky * h[1] + kz * h[2]) ** 2 / k2)
    k[0, 0, 0] = 0.0
    return k


@pytest.mark.parametrize("N", [(8, 10, 7), (9, 6, 12)])
def test_dipolo_fansi_y_angulado_coinciden_con_matlab(N):
    res = (1.0625, 0.9, 1.0714)
    kf = c2016.dipolo_fansi(N, res)
    assert kf.shape == N and kf.dtype == np.float32 and kf[0, 0, 0] == 0
    assert np.allclose(kf, _dipolo_fansi_literal(N, res), atol=1e-6)
    for h in ((0, 0, 1), (0.3, -0.2, 0.9327379)):
        ka = shi.dipolo_angulado(N, (1.0, 1.0, 1.0), h)
        assert ka.shape == N and ka.dtype == np.float32 and ka[0, 0, 0] == 0
        assert np.allclose(ka, _dipolo_angulado_literal(N, (1.0, 1.0, 1.0), h), atol=1e-6)
    assert np.allclose(shi.dipolo_angulado(N, (1, 1, 1), (0, 0, 1)),
                       c2016.dipolo_fansi(N, (1, 1, 1)), atol=1e-6)


def test_sigma_fondo_rayleigh():
    rng = np.random.default_rng(0)
    m = np.abs(0.02 * (rng.standard_normal(200_000) + 1j * rng.standard_normal(200_000)))
    assert c2016.sigma_fondo(m, np.ones(m.shape, bool)) == pytest.approx(0.02, rel=0.01)
    assert c2016.sigma_fondo(np.zeros(10), np.ones(10, bool)) is None


@pytest.mark.skipif(not (c2016.DIRECTORIO / "phs_tissue.mat").is_file(),
                    reason="sin datasets/qsm_challenge2016")
def test_carga_challenge2016_in_vivo():
    d = c2016.carga_challenge2016()
    forma = (160, 160, 160)
    for k in ("phase", "kernel", "K2", "W2", "Wy", "chi", "chi_sti"):
        assert d[k].shape == forma and d[k].dtype == np.float32, k
    M = d["mascara"]
    assert M.shape == forma and np.array_equal(d["mascara_eval"], M)
    assert d["sigma_n"] is None
    assert np.sqrt(d["W2"][M]).mean() == pytest.approx(1.0, rel=1e-5)
    r = c2016.ajuste_escala(d["phase"], c2016.campo_de(d["chi"], d["kernel"]), M)
    assert c2016.ESCALA_PPM[0] < r["a"] < c2016.ESCALA_PPM[1]
    assert r["correlacion"] > c2016.CORRELACION_MIN and r["residuo_pct"] < c2016.RESIDUO_MAX_PCT


@pytest.mark.skipif(not (shi.DIRECTORIO / "sujeto1.npz").is_file(),
                    reason="sin datasets/shi2022/sujeto1.npz")
def test_carga_shi2022_in_vivo_y_recorte():
    d = shi.carga_shi2022(shi.DIRECTORIO, 1)
    M = d["mascara"]
    assert d["phase"].shape == (210, 224, 160) and d["alineado"]
    assert np.sqrt(d["W2"][M]).mean() == pytest.approx(1.0, rel=1e-5)
    entero = c2016.ajuste_escala(d["phase"], c2016.campo_de(d["chi"], d["kernel"]), M)
    assert shi.ESCALA_PPM[0] < entero["a"] < shi.ESCALA_PPM[1]
    assert entero["correlacion"] > shi.CORRELACION_MIN

    corto = shi.carga_shi2022(shi.DIRECTORIO, 1, margen=16)
    assert corto["mascara"].sum() == M.sum() and corto["phase"].size < 0.85 * d["phase"].size
    r_corto = c2016.ajuste_escala(corto["phase"], c2016.campo_de(corto["chi"], corto["kernel"]),
                                  corto["mascara"])
    assert abs(r_corto["a"] - entero["a"]) < 0.02 * entero["a"]


# --- SCRIPTS DE EVALUACIÓN Y ANÁLISIS (scripts/) ---------------------------------------------

def _cosmos_sintetico(carpeta: Path, n: int = 20) -> Path:
    rng = np.random.default_rng(0)
    c = np.mgrid[:n, :n, :n] - (n - 1) / 2
    cabeza = (c[0] / 8) ** 2 + (c[1] / 7) ** 2 + (c[2] / 6) ** 2 <= 1
    mag = np.where(cabeza, 1.0, 0.01)
    chi = 0.15 * ndimage.gaussian_filter(rng.standard_normal((n,) * 3), 1.5) * cabeza
    D = c2016.dipolo_fansi((n,) * 3, (1.0, 1.0, 1.0))
    fase = np.real(np.fft.ifftn(D * np.fft.fftn(chi))) + 0.002 * rng.standard_normal((n,) * 3)
    carpeta.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(carpeta / "params.mat", {"phase_use": fase, "kernel": D, "magn_use": mag})
    scipy.io.savemat(carpeta / "chi_cosmos.mat", {"chi_cosmos": chi})
    scipy.io.savemat(carpeta / "msk.mat", {"msk": cabeza.astype(np.uint8)})
    return carpeta


def test_evalua_qsm_tv_lineal_y_nolineal_y_guarda_artefactos(tmp_path):
    cosmos = _cosmos_sintetico(tmp_path / "cosmos")
    salida = tmp_path / "eval"
    evalua_qsm.main(["reconstruye", "tv", "--sujeto", "cosmos", "--datos-dir", str(cosmos),
                     "--datos-modelo", "nolineal", "--alpha", "2e-4", "--mu", "0.003",
                     "--max-iter", "15", "--device", "cpu", "--salida", str(salida)])
    res = json.loads((salida / "resumen.json").read_text())
    assert res["mejor_nrmse_min_pct"] < res["corridas"][0]["nrmse_trayectoria_pct"][0]
    for archivo in ("lamina-final.png", "lamina-minimo.png", "figura.png"):
        assert (salida / archivo).is_file(), archivo


def test_pares_trazas_y_poder_logrank(tmp_path, capsys):
    a_dir, b_dir = tmp_path / "a", tmp_path / "b"
    a_dir.mkdir(), b_dir.mkdir()
    base = np.zeros((5, 14), dtype=np.float64)
    base[:, 5], base[:, 6], base[:, 11] = 100.0, 90.0, 4e-4
    otra = base.copy()
    otra[1, 5] += 1e-12             # diferencia sólo de ULP en ‖g‖
    otra[3, 0] = 1.5                # primera diferencia real en fila 4 (loss)
    np.save(a_dir / "traza.npy", base)
    np.save(b_dir / "traza.npy", otra)
    for d, p in ((a_dir, 31.2), (b_dir, 31.1)):
        (d / "history.json").write_text(json.dumps([{"iteration": 3, "efectiva": 3, "psnr": p}]))
        (d / "qsm.jsonl").write_text(json.dumps(
            {"iteration": 3, "nrmse_min_pct": 27.0, "nrmse_final_pct": 27.5}) + "\n")
    pares_trazas_3d.compara(a_dir, b_dir)
    out = capsys.readouterr().out
    assert "primera distinta, la 4: ['loss']" in out and "31.200 dB, 27.00/27.50 %" in out

    # poder_logrank: mayor hazard ratio y más semillas suben la potencia monótonamente.
    p_chico = poder_logrank.poder(3.2, 4800.0, 4800.0 * 1.35 ** (-1 / 3.2), 6, 4000, reps=400)
    p_grande = poder_logrank.poder(3.2, 4800.0, 4800.0 * 5.0 ** (-1 / 3.2), 12, 4000, reps=400)
    assert p_chico < 0.3 and p_grande > 0.8


def test_congela_corrida_en_repo_temporal(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "train3d.py").write_text("print('ok')\n")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "train3d.py"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "init"], check=True)
    (repo / "train3d.py").write_text("print('modificado')\n")

    r = subprocess.run([sys.executable, str(REPO / "scripts/congela_corrida.py"), "prueba", "--",
                        "--iterations", "10", "--ciego"],
                       cwd=repo, capture_output=True, text=True, check=True, env=ENTORNO)
    assert "1 archivos" in r.stdout
    assert (repo / "runs/prueba/codigo/train3d.py").read_text() == "print('modificado')\n"
    assert (repo / "runs/prueba/codigo.diff").stat().st_size > 0
    plan = (repo / "runs/prueba/plan.sh").read_text()
    assert "--out runs/prueba --iterations 10 --ciego" in plan
