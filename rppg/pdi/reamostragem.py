"""
Operações topológicas: reconstrução bilinear, mudança de escala e translação.

Reconstrução bilinear (slides "Reconstrução de imagens"): dados os 4 vizinhos
inteiros de (x, y), com i = ⌊x⌋ e j = ⌊y⌋,

    f(i, y)   = f(i, j)   + (y − j)·[f(i, j+1)   − f(i, j)]
    f(i+1, y) = f(i+1, j) + (y − j)·[f(i+1, j+1) − f(i+1, j)]
    f(x, y)   = f(i, y)   + (x − i)·[f(i+1, y)   − f(i, y)]

Todas as operações usam mapeamento reverso: para cada pixel da saída,
calcula-se de onde ele vem na entrada e reconstrói-se o valor lá.

A redução por eliminação de pixels gera aliasing (o mesmo fenômeno de
amostrar um sinal abaixo da taxa de Nyquist). Por isso `reduzir` passa um
gaussiano antes de descartar pixels, como um filtro anti-aliasing.
"""
import numpy as np

from .filtros import filtro_gaussiano


def amostrar_bilinear(imagem, x, y):
    """
    Valor da imagem nas coordenadas reais (x = linha, y = coluna).

    x e y são arrays de mesmo formato; coordenadas fora da imagem são presas à
    borda. Aceita imagens 2D ou com canais (h, w, c).
    """
    imagem = np.asarray(imagem, dtype=np.float64)
    h, w = imagem.shape[:2]
    x = np.clip(np.asarray(x, dtype=np.float64), 0, h - 1)
    y = np.clip(np.asarray(y, dtype=np.float64), 0, w - 1)

    # vizinho de cima/esquerda; no último pixel usa o par (h−2, h−1) com dx = 1
    i = np.clip(np.floor(x).astype(np.int64), 0, max(h - 2, 0))
    j = np.clip(np.floor(y).astype(np.int64), 0, max(w - 2, 0))
    i1, j1 = np.minimum(i + 1, h - 1), np.minimum(j + 1, w - 1)

    dx, dy = x - i, y - j
    if imagem.ndim == 3:
        dx, dy = dx[..., np.newaxis], dy[..., np.newaxis]

    f_iy = imagem[i, j] + dy * (imagem[i, j1] - imagem[i, j])
    f_i1y = imagem[i1, j] + dy * (imagem[i1, j1] - imagem[i1, j])
    return f_iy + dx * (f_i1y - f_iy)


def redimensionar_bilinear(imagem, altura, largura):
    """
    Muda a escala para altura×largura por reconstrução bilinear.

    O centro de cada pixel da saída é levado ao ponto correspondente da
    entrada, então ampliar e reduzir preservam o alinhamento da imagem.
    """
    h, w = np.shape(imagem)[:2]
    linhas = (np.arange(altura) + 0.5) * h / altura - 0.5
    colunas = (np.arange(largura) + 0.5) * w / largura - 0.5
    x, y = np.meshgrid(linhas, colunas, indexing='ij')
    return amostrar_bilinear(imagem, x, y)


def transladar(imagem, dx, dy):
    """Desloca a imagem dx pixels para baixo e dy para a direita (aceita frações)."""
    h, w = np.shape(imagem)[:2]
    x, y = np.meshgrid(np.arange(h) - dx, np.arange(w) - dy, indexing='ij')
    return amostrar_bilinear(imagem, x, y)


def reduzir(imagem):
    """Redução por fator 2: gaussiano (anti-aliasing) e depois 1 a cada 2 pixels."""
    return filtro_gaussiano(imagem)[::2, ::2]


def expandir(imagem, forma):
    """Ampliação até forma = (altura, largura) por interpolação bilinear."""
    return redimensionar_bilinear(imagem, forma[0], forma[1])
