"""
Processamento de histograma (slides "Histograma" e "Equalização de Histograma").

A equalização redistribui os níveis de cinza para que o histograma fique o
mais uniforme possível:

    s = T(r) = round( (L−1)/(R·C) · Σ_{l=0..r} n_l )

Antes da detecção de rosto, ela realça o contraste de vídeos escuros ou
lavados, como no exemplo do InCar visto em aula.
"""
import numpy as np


def histograma(imagem, L=256):
    """n_l: quantas vezes cada nível l ∈ {0, ..., L−1} aparece na imagem."""
    return np.bincount(np.asarray(imagem).ravel(), minlength=L)[:L]


def transformacao_equalizacao(n_l):
    """Tabela s = T(r) da equalização a partir do histograma n_l."""
    L = len(n_l)
    acumulado = np.cumsum(n_l)
    return np.round((L - 1) * acumulado / acumulado[-1]).astype(np.int64)


def equalizar_histograma(imagem, L=256):
    """Equalização de histograma de uma imagem inteira em {0, ..., L−1}."""
    imagem = np.asarray(imagem)
    T = transformacao_equalizacao(histograma(imagem, L))
    return T[imagem].astype(imagem.dtype)
