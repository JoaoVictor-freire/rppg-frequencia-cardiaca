"""
Filtros espaciais (operações locais) construídos sobre a correlação do TP.

  - filtro média (box) e média móvel 1D: máscara com todos os coeficientes iguais;
  - filtro gaussiano 5×5 separável: binomial 1×5 seguida da binomial 5×1,
    como no exercício "box 1×3 seguido por box 3×1" dos slides;
  - filtro mediana: não é linear, logo não tem máscara correlacional.
"""
import numpy as np

from .correlation import Correlation


def filtro_media(imagem, tamanho=3, extensao='replicar'):
    """Filtro box tamanho×tamanho: cada pixel vira a média da vizinhança."""
    mascara = np.full((tamanho, tamanho), 1.0 / tamanho**2)
    return Correlation(extensao).apply(imagem, mascara)


def filtro_gaussiano(imagem, extensao='replicar'):
    """
    Gaussiano 5×5 aplicado de forma separável (linhas e depois colunas).

    A máscara binomial [1 4 6 4 1]/16 aproxima uma gaussiana com σ ≈ 1 e
    soma 1, então suaviza sem alterar o brilho médio.
    """
    corr = Correlation(extensao)
    linha = corr.load('binomial5')
    return corr.apply(corr.apply(imagem, linha), linha.T)


def media_movel_1d(sinal, tamanho, extensao='replicar'):
    """Média móvel centrada de um sinal 1D (a correlação 2D com uma imagem 1×N)."""
    mascara = np.full((1, tamanho), 1.0 / tamanho)
    return Correlation(extensao).apply(np.asarray(sinal, dtype=np.float64)[np.newaxis, :], mascara)[0]


def filtro_mediana(imagem, tamanho=3, extensao='zeros'):
    """
    Mediana tamanho×tamanho: ordena a vizinhança e escolhe o valor central.

    Insensível aos extremos, por isso remove ruído sal-e-pimenta sem borrar
    bordas. Para imagens binárias a mediana é a maioria dos vizinhos, que é o
    mesmo que limiarizar o filtro média em 0,5; esse atalho é usado quando a
    entrada é booleana, porque é bem mais rápido que ordenar.
    """
    if tamanho % 2 == 0:
        raise ValueError('O tamanho da mediana deve ser ímpar')

    if imagem.dtype == bool:
        return filtro_media(imagem.astype(np.float64), tamanho, extensao) > 0.5

    estendida = Correlation(extensao)._estender(np.asarray(imagem, dtype=np.float64), tamanho, tamanho)
    vizinhancas = np.lib.stride_tricks.sliding_window_view(estendida, (tamanho, tamanho), axis=(0, 1))
    return np.median(vizinhancas, axis=(-2, -1))


def filtro_mediana_1d(sinal, tamanho=5):
    """Mediana móvel de um sinal 1D (imagem 1×N com máscara 1×tamanho), bordas replicadas."""
    sinal = np.asarray(sinal, dtype=np.float64)
    if tamanho <= 1:
        return sinal.copy()
    if tamanho % 2 == 0:
        raise ValueError('O tamanho da mediana deve ser ímpar')
    estendido = Correlation('replicar')._estender(sinal[np.newaxis, :], 1, tamanho)[0]
    janelas = np.lib.stride_tricks.sliding_window_view(estendido, tamanho)
    return np.median(janelas, axis=1)
