"""Etapas 2 a 5 com sinais sintéticos de frequência conhecida."""
import numpy as np
import pytest

from rppg.config import ConfigEstimativa, ConfigSinal
from rppg.etapas.etapa2_extracao import combinar_canais, reamostrar_uniforme
from rppg.etapas.etapa3_preprocessamento import (lambda_para_corte, preprocessar, tendencia_media_movel,
                                                 tendencia_suavidade)
from rppg.etapas.etapa4_passa_faixa import filtrar_passa_faixa, resposta_frequencia
from rppg.etapas.etapa5_estimativa import estimar_frequencia_cardiaca, pico_dominante, snr_espectral

FS = 30.0


def senoide(freq, duracao=30.0, fs=FS, fase=0.0):
    t = np.arange(int(duracao * fs)) / fs
    return t, np.sin(2 * np.pi * freq * t + fase)


# ---------------------------------------------------------------- etapa 2

def test_reamostragem_preenche_lacunas_e_tempos_irregulares():
    t = np.sort(np.random.default_rng(0).uniform(0, 10, 250))
    x = 2 * t + 1
    x[40:60] = np.nan
    t_u, x_u = reamostrar_uniforme(t, x, 25)
    np.testing.assert_allclose(np.diff(t_u), 1 / 25)
    np.testing.assert_allclose(x_u, 2 * t_u + 1, atol=1e-9)


def test_reamostragem_sem_amostras_validas():
    with pytest.raises(ValueError):
        reamostrar_uniforme(np.arange(5.0), np.full(5, np.nan), 30)


def test_pos_cancela_variacao_comum_de_brilho():
    """Brilho oscilando a 0,3 Hz em todos os canais + pulso a 1,2 Hz só na direção da pele."""
    t, pulso = senoide(1.2)
    brilho = 1 + 0.05 * np.sin(2 * np.pi * 0.3 * t)
    rgb = np.outer(brilho, [180.0, 120.0, 100.0]) * (1 + 0.003 * np.outer(pulso, [0.33, 0.77, 0.53]))
    sinal = combinar_canais(rgb, FS, 'pos')
    freqs = np.fft.rfftfreq(len(sinal), 1 / FS)
    assert freqs[np.argmax(np.abs(np.fft.rfft(sinal)))] == pytest.approx(1.2, abs=0.05)


# ---------------------------------------------------------------- etapa 3

def test_media_movel_remove_tendencia_e_preserva_pulso():
    t, pulso = senoide(1.2)
    rampa = 0.5 * t / t[-1]
    tendencia = tendencia_media_movel(rampa + pulso, FS, janela_s=2.0, passadas=2)
    meio = slice(60, -60)
    np.testing.assert_allclose(tendencia[meio], rampa[meio], atol=0.05)


def test_suavidade_corte_aproximado():
    lam = lambda_para_corte(FS, 0.3)
    _, lento = senoide(0.05)
    _, pulso = senoide(1.2)
    tendencia = tendencia_suavidade(lento + pulso, lam)
    assert np.corrcoef(tendencia, lento)[0, 1] > 0.99


def test_preprocessamento_normaliza():
    t, pulso = senoide(1.0)
    p = preprocessar(t, 120 + 0.5 * pulso + 3 * t / t[-1], FS, ConfigSinal())
    assert p.normalizado.mean() == pytest.approx(0, abs=1e-9)
    assert p.normalizado.std() == pytest.approx(1)
    assert np.corrcoef(p.normalizado[60:-60], pulso[60:-60])[0, 1] > 0.98


# ---------------------------------------------------------------- etapa 4

def test_butterworth_meia_potencia_nos_cortes():
    h = resposta_frequencia(np.array([0.0, 0.7, 2.0, 4.0]), 0.7, 4.0, 'butterworth', 4)
    assert h[0] == 0
    assert h[1] == pytest.approx(1 / np.sqrt(2), abs=0.01)
    assert h[2] == pytest.approx(1, abs=0.01)
    assert h[3] == pytest.approx(1 / np.sqrt(2), abs=0.01)


@pytest.mark.parametrize('tipo', ['butterworth', 'ideal'])
def test_passa_faixa_seleciona_a_faixa(tipo):
    _, dentro = senoide(1.5)
    _, abaixo = senoide(0.15)
    _, acima = senoide(9.0)
    saida = filtrar_passa_faixa(dentro + abaixo + acima, FS, tipo=tipo)
    meio = slice(150, -150)
    assert np.sqrt(2) * saida[meio].std() == pytest.approx(1, abs=0.03)
    assert np.corrcoef(saida[meio], dentro[meio])[0, 1] > 0.995


def test_nyquist():
    with pytest.raises(ValueError, match='Nyquist|representável'):
        filtrar_passa_faixa(np.zeros(100), fs=6.0)


# ---------------------------------------------------------------- etapa 5

def test_interpolacao_parabolica_refina_o_pico():
    _, x = senoide(1.237, duracao=10)
    freqs = np.fft.rfftfreq(len(x), 1 / FS)       # resolução de 0,1 Hz
    potencia = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    assert pico_dominante(freqs, potencia, 0.7, 4.0) == pytest.approx(1.237, abs=0.003)


@pytest.mark.parametrize('bpm', [48, 72, 110, 180])
def test_estimativa_com_ruido(bpm):
    rng = np.random.default_rng(bpm)
    _, x = senoide(bpm / 60)
    x = x + rng.normal(0, 1.0, x.shape)          # SNR por amostra de −3 dB
    e = estimar_frequencia_cardiaca(filtrar_passa_faixa(x, FS), FS, ConfigEstimativa())
    assert e.bpm == pytest.approx(bpm, abs=1.0)
    assert np.median(np.abs(e.bpm_suavizado - bpm)) < 1.5
    assert len(e.tempos) == 21                   # (30 − 10)/1 + 1 janelas


def test_snr_maior_para_sinal_limpo():
    freqs = np.linspace(0, 15, 3001)
    pico = np.exp(-0.5 * ((freqs - 1.2) / 0.02) ** 2)
    assert snr_espectral(freqs, pico + 1e-4, 1.2, 0.7, 4.0) > snr_espectral(freqs, pico + 1e-2, 1.2, 0.7, 4.0)


def test_sinal_curto_usa_uma_janela():
    _, x = senoide(1.0, duracao=6)
    e = estimar_frequencia_cardiaca(x, FS, ConfigEstimativa(janela_s=10))
    assert len(e.tempos) == 1
    assert e.bpm == pytest.approx(60, abs=2)
