"""
Etapa 5 — Estimativa da frequência: FFT em janelas deslizantes e pico dominante.

Para cada janela (10 s, avançando 1 s):
  1. multiplica-se por uma janela de Hann, que reduz o vazamento de
     frequência (um cosseno que não cabe um número inteiro de vezes na janela
     espalha energia pelos vizinhos);
  2. completa-se com zeros até ter N_fft amostras. Isso não cria resolução
     nova (essa depende só da duração da janela, Δf = 1/T), mas interpola o
     espectro numa grade mais fina;
  3. o pico de |X(f)|² dentro de 0,7–4 Hz é refinado por interpolação
     parabólica (sobre o log da potência) e convertido: bpm = 60·f.

A série de bpm passa por uma mediana móvel (rejeita janelas isoladas ruins)
e a estimativa do vídeo inteiro é o pico da média dos espectros das janelas
(método de Welch): somar espectros é uma média, e o ruído de fundo, que muda de
janela para janela, cai enquanto o pico do pulso se reforça.

O SNR de cada janela (de Haan e Jeanne, 2013) é a razão entre a potência
perto do pico e do 1º harmônico e a potência no resto da faixa, em dB.
"""
import logging
from dataclasses import dataclass

import numpy as np

from ..pdi import filtro_mediana_1d

log = logging.getLogger(__name__)


@dataclass
class EstimativaFC:
    tempos: np.ndarray            # centro de cada janela (s, a partir do início do sinal)
    bpm_janelas: np.ndarray       # pico de cada janela
    bpm_suavizado: np.ndarray     # após a mediana móvel
    snr_janelas: np.ndarray       # dB
    freqs: np.ndarray             # Hz
    espectros: np.ndarray         # (n_janelas, n_freqs) potência normalizada por janela
    espectro_medio: np.ndarray
    bpm: float                    # estimativa do vídeo inteiro
    snr: float                    # SNR do espectro médio
    janela_s: float
    passo_s: float


def tamanho_fft(n, fs, resolucao_bpm):
    """Menor potência de 2 ≥ n que dá espaçamento de no máximo resolucao_bpm."""
    alvo = max(n, int(np.ceil(fs * 60 / resolucao_bpm)))
    return 1 << int(np.ceil(np.log2(alvo)))


def espectro_potencia(x, fs, n_fft):
    """|X(f)|² de x com janela de Hann e zero-padding até n_fft."""
    x = np.asarray(x, dtype=np.float64)
    x = (x - x.mean()) * np.hanning(len(x))
    return np.fft.rfftfreq(n_fft, d=1 / fs), np.abs(np.fft.rfft(x, n=n_fft)) ** 2


def pico_dominante(freqs, potencia, f_min, f_max):
    """
    Frequência do maior pico em [f_min, f_max], refinada por uma parábola
    ajustada ao log da potência nos 3 pontos em torno do máximo (com janela
    de Hann o pico em log é quase uma parábola, mais preciso que em escala linear).
    """
    faixa = np.flatnonzero((freqs >= f_min) & (freqs <= f_max))
    k = faixa[np.argmax(potencia[faixa])]
    if faixa[0] < k < faixa[-1]:
        a, b, c = np.log(np.maximum(potencia[k - 1:k + 2], 1e-300))
        denominador = a - 2 * b + c
        if denominador != 0:
            return freqs[k] + 0.5 * (a - c) / denominador * (freqs[1] - freqs[0])
    return freqs[k]


def snr_espectral(freqs, potencia, f0, f_min, f_max, largura=0.1):
    """SNR em dB: potência em f0 ± largura e 2f0 ± largura contra o resto de [f_min, f_max]."""
    faixa = (freqs >= f_min) & (freqs <= f_max)
    sinal = faixa & ((np.abs(freqs - f0) <= largura) | (np.abs(freqs - 2 * f0) <= largura))
    ruido = faixa & ~sinal
    p_sinal, p_ruido = potencia[sinal].sum(), potencia[ruido].sum()
    if p_sinal <= 0 or p_ruido <= 0:
        return float('nan')
    return float(10 * np.log10(p_sinal / p_ruido))


def estimar_frequencia_cardiaca(x, fs, config, f_min=0.7, f_max=4.0):
    """Aplica as janelas deslizantes ao sinal filtrado x e devolve EstimativaFC."""
    x = np.asarray(x, dtype=np.float64)
    n_janela = int(round(config.janela_s * fs))
    passo = max(int(round(config.passo_s * fs)), 1)
    if len(x) < n_janela:
        log.warning('Sinal de %.1f s é mais curto que a janela de %.1f s; usando uma janela só',
                    len(x) / fs, config.janela_s)
        n_janela = len(x)
    inicios = np.arange(0, len(x) - n_janela + 1, passo)

    n_fft = tamanho_fft(n_janela, fs, config.resolucao_bpm)
    faixa = None
    bpms, snrs, espectros = [], [], []
    for inicio in inicios:
        freqs, potencia = espectro_potencia(x[inicio:inicio + n_janela], fs, n_fft)
        if faixa is None:
            faixa = (freqs >= f_min) & (freqs <= f_max)
        potencia = potencia / max(potencia[faixa].sum(), 1e-20)
        f0 = pico_dominante(freqs, potencia, f_min, f_max)
        bpms.append(60 * f0)
        snrs.append(snr_espectral(freqs, potencia, f0, f_min, f_max, config.largura_snr_hz))
        espectros.append(potencia)

    espectros = np.array(espectros)
    medio = espectros.mean(axis=0)
    f_medio = pico_dominante(freqs, medio, f_min, f_max)
    bpms = np.array(bpms)
    return EstimativaFC(
        tempos=(inicios + n_janela / 2) / fs,
        bpm_janelas=bpms,
        bpm_suavizado=filtro_mediana_1d(bpms, config.mediana_bpm),
        snr_janelas=np.array(snrs),
        freqs=freqs,
        espectros=espectros,
        espectro_medio=medio,
        bpm=float(60 * f_medio),
        snr=snr_espectral(freqs, medio, f_medio, f_min, f_max, config.largura_snr_hz),
        janela_s=n_janela / fs,
        passo_s=passo / fs,
    )
