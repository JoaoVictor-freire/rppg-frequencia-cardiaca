"""
Correlação 2D não normalizada, reaproveitada do trabalho prático anterior
(correlate_func/pipeline/correlation.py).

A máscara desliza sobre a imagem e, em cada posição, calcula-se a soma dos
produtos ponto a ponto entre a máscara e a região sob ela (produto interno de
Frobenius). Diferente da convolução, a máscara NÃO é rebatida.

O que mudou em relação à versão do TP:
  - o laço duplo percorria os PIXELS da saída (h·w iterações em Python). Aqui o
    laço percorre os COEFICIENTES da máscara (m·n iterações) e, em cada um,
    soma uma fatia deslocada da imagem inteira. A conta é a mesma, só que
    reordenada, e o resultado é idêntico (ver tests/test_correlation.py), mas
    rápido o bastante para processar vídeo;
  - além da extensão por zeros há a extensão por replicação da borda, que
    não cria degraus artificiais em sinais e pirâmides;
  - aceita imagens com canais (h, w, c): a mesma máscara vale para cada canal.
"""
import json
from functools import cache
from pathlib import Path

import numpy as np

FILTERS_PATH = Path(__file__).with_name('filters.json')
EXTENSOES = ('zeros', 'replicar', 'nenhuma')


@cache
def _filtros():
    with open(FILTERS_PATH) as f:
        return json.load(f)


def estender_bordas(imagem, m, n, extensao='zeros'):
    """
    Aumenta a imagem em m−1 linhas e n−1 colunas para uma máscara m×n caber em todo pixel.

    Para máscaras de tamanho ímpar o preenchimento é simétrico; para par,
    o pixel extra vai para baixo/direita (igual ao TP).
    extensao='zeros' preenche com zeros; 'replicar' repete o pixel da borda mais próximo.
    """
    topo, esq = (m - 1) // 2, (n - 1) // 2
    base, dir_ = m - 1 - topo, n - 1 - esq
    h, w = imagem.shape[:2]

    if extensao == 'zeros':
        estendida = np.zeros((h + topo + base, w + esq + dir_) + imagem.shape[2:])
        estendida[topo:topo + h, esq:esq + w] = imagem
        return estendida

    linhas = np.clip(np.arange(-topo, h + base), 0, h - 1)
    colunas = np.clip(np.arange(-esq, w + dir_), 0, w - 1)
    return imagem[linhas][:, colunas]


class Correlation:
    """
    Correlação 2D não normalizada entre uma imagem e uma máscara.

    extensao='zeros'    → bordas preenchidas com zeros; saída do tamanho da entrada.
    extensao='replicar' → bordas preenchidas repetindo o pixel mais próximo.
    extensao='nenhuma'  → sem preenchimento; saída só onde a máscara cabe inteira,
                          (h−m+1)×(w−n+1).
    """

    def __init__(self, extensao='zeros'):
        if extensao not in EXTENSOES:
            raise ValueError(f'extensao deve ser uma de {EXTENSOES}, não {extensao!r}')
        self.extensao = extensao

    @staticmethod
    def load(source):
        """
        Devolve um np.ndarray float64.

        source: np.ndarray → convertido para float64
                str        → nome de máscara buscado em filters.json
        """
        if isinstance(source, np.ndarray):
            return np.asarray(source, dtype=np.float64)
        try:
            return np.array(_filtros()[str(source)], dtype=np.float64)
        except KeyError:
            raise KeyError(f'máscara {source!r} não existe em {FILTERS_PATH.name}') from None

    def apply(self, image, kernel):
        """Aplica a correlação entre image (2D, ou 3D com canais no fim) e kernel (2D)."""
        img = self.load(image)
        mask = self.load(kernel)

        if mask.ndim != 2 or img.ndim not in (2, 3):
            raise ValueError('A máscara deve ser 2D e a imagem 2D ou 3D (h, w, canais)')

        h, w = img.shape[:2]
        m, n = mask.shape

        if self.extensao == 'nenhuma':
            out_h, out_w = h - m + 1, w - n + 1
            if out_h < 1 or out_w < 1:
                raise ValueError('Máscara maior que a imagem sem extensão de borda')
        else:
            img = estender_bordas(img, m, n, self.extensao)
            out_h, out_w = h, w

        output = np.zeros((out_h, out_w) + img.shape[2:])
        for u in range(m):
            for v in range(n):
                if mask[u, v] != 0:
                    output += mask[u, v] * img[u:u + out_h, v:v + out_w]
        return output
