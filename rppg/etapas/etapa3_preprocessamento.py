"""
Etapa 3 — Pré-processamento do sinal: remover a tendência lenta e normalizar.

  1. Normalização relativa: x/μ − 1. O sinal passa a ser a variação
     percentual de cor, que não depende do tom de pele nem do brilho médio.
  2. Remoção de tendência: estima-se a variação lenta (luz, movimento lento) e
     ela é subtraída. Duas opções:
       - 'media_movel': filtro média 1D (correlação do TP com máscara 1×L)
         aplicado duas vezes. Duas caixas seguidas equivalem a uma máscara
         triangular (convolução de duas caixas), cujos lóbulos laterais são
         bem menores, então a subtração quase não distorce a faixa do pulso;
       - 'suavidade': smoothness priors (Tarvainen et al., 2002), o método
         usual em rPPG, resolvendo (I + λ²D₂ᵀD₂)·tendência = x.
  3. Normalização z-score: média 0 e desvio padrão 1.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from ..pdi import media_movel_1d


@dataclass
class SinalPreprocessado:
    tempos: np.ndarray
    fs: float
    bruto: np.ndarray          # saída da etapa 2
    relativo: np.ndarray       # x/μ − 1
    tendencia: np.ndarray      # estimada sobre o sinal relativo
    normalizado: np.ndarray    # (relativo − tendência), z-score


def normalizar_relativo(x):
    media = np.mean(x)
    return x / media - 1 if abs(media) > 1e-12 else x - media


def normalizar_zscore(x):
    desvio = np.std(x)
    return (x - np.mean(x)) / desvio if desvio > 0 else x - np.mean(x)


def tendencia_media_movel(x, fs, janela_s=2.0, passadas=2):
    """Média móvel de janela_s segundos aplicada `passadas` vezes."""
    tamanho = max(int(round(janela_s * fs)) | 1, 3)   # ímpar, para ficar centrada
    tendencia = np.asarray(x, dtype=np.float64)
    for _ in range(passadas):
        tendencia = media_movel_1d(tendencia, tamanho)
    return tendencia


def lambda_para_corte(fs, corte_hz):
    """
    λ dos smoothness priors para uma frequência de corte em Hz.

    A tendência é um passa-baixas com |H(ω)| = 1/(1 + λ²·(2 − 2cos ω)²), cujo
    ponto de meia potência fica em ω ≈ 1/√λ, logo λ ≈ (fs / 2π·f_c)².
    """
    return (fs / (2 * np.pi * corte_hz)) ** 2


def tendencia_suavidade(x, lam):
    """Smoothness priors: minimiza ‖x − z‖² + λ²‖D₂z‖², com D₂ a 2ª diferença."""
    n = len(x)
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    a = sparse.identity(n) + lam ** 2 * (d2.T @ d2)
    return spsolve(a.tocsc(), np.asarray(x, dtype=np.float64))


def preprocessar(tempos, x, fs, config):
    """Aplica as três operações conforme ConfigSinal."""
    relativo = normalizar_relativo(np.asarray(x, dtype=np.float64))
    if config.tendencia == 'media_movel':
        tendencia = tendencia_media_movel(relativo, fs, config.janela_tendencia_s, config.passadas_media)
    elif config.tendencia == 'suavidade':
        tendencia = tendencia_suavidade(relativo, lambda_para_corte(fs, config.corte_suavidade_hz))
    else:
        raise ValueError(f'Remoção de tendência desconhecida: {config.tendencia!r}')
    return SinalPreprocessado(tempos, fs, np.asarray(x), relativo, tendencia,
                              normalizar_zscore(relativo - tendencia))
