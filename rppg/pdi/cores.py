"""
Sistema de cores YIQ (slides "Sistemas de cores").

  Y = 0.299R + 0.587G + 0.114B   luma: brilho percebido, usado pelas TVs P&B
  I = 0.596R − 0.274G − 0.322B   crominâncias: carregam a cor
  Q = 0.211R − 0.523G + 0.312B

No projeto, Y é a imagem em níveis de cinza entregue ao detector de rosto e
(I, Q) descrevem a cor da pele quase sem depender do brilho, o que torna a
segmentação de pele menos sensível a sombras e variações de iluminação.
"""
import numpy as np

RGB_PARA_YIQ = np.array([
    [0.299,  0.587,  0.114],
    [0.596, -0.274, -0.322],
    [0.211, -0.523,  0.312],
])

YIQ_PARA_RGB = np.array([
    [1.000,  0.956,  0.621],
    [1.000, -0.272, -0.647],
    [1.000, -1.106,  1.703],
])


def rgb_para_yiq(rgb):
    """Converte (..., 3) RGB em (..., 3) YIQ, na mesma escala da entrada."""
    return np.asarray(rgb, dtype=np.float64) @ RGB_PARA_YIQ.T


def yiq_para_rgb(yiq):
    """Converte (..., 3) YIQ de volta para RGB."""
    return np.asarray(yiq, dtype=np.float64) @ YIQ_PARA_RGB.T


def luminancia(rgb):
    """Componente Y (luma) de uma imagem RGB."""
    return np.asarray(rgb, dtype=np.float64) @ RGB_PARA_YIQ[0]
