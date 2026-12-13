"""
Métricas de concordância entre a estimativa e o aparelho de referência.

  MAE      erro absoluto médio, em bpm: quão perto a estimativa fica da real.
  RMSE     raiz do erro quadrático médio: pune mais os erros grandes.
  Pearson  coeficiente de correlação linear (slides "Correlação"):
               r = (a − μa)/‖a − μa‖ · (b − μb)/‖b − μb‖
           diz se a estimativa acompanha a variação da referência entre vídeos.
  Bland-Altman  para cada par, a média (x) e a diferença estimativa − referência (y).
           O viés é a diferença média; os limites de concordância, viés ± 1,96·DP,
           contêm cerca de 95% das diferenças se elas forem aproximadamente normais.
"""
from dataclasses import dataclass

import numpy as np


def _pares(estimado, referencia):
    estimado = np.asarray(estimado, dtype=np.float64)
    referencia = np.asarray(referencia, dtype=np.float64)
    if estimado.shape != referencia.shape or estimado.size == 0:
        raise ValueError('Estimativa e referência precisam ter o mesmo tamanho, não nulo')
    return estimado, referencia


def erro_absoluto_medio(estimado, referencia):
    estimado, referencia = _pares(estimado, referencia)
    return float(np.mean(np.abs(estimado - referencia)))


def raiz_erro_quadratico_medio(estimado, referencia):
    estimado, referencia = _pares(estimado, referencia)
    return float(np.sqrt(np.mean((estimado - referencia) ** 2)))


def correlacao_pearson(a, b):
    """r de Pearson; NaN se um dos vetores for constante (correlação indefinida)."""
    a, b = _pares(a, b)
    da, db = a - a.mean(), b - b.mean()
    na, nb = np.linalg.norm(da), np.linalg.norm(db)
    if na == 0 or nb == 0:
        return float('nan')
    return float(np.dot(da / na, db / nb))


@dataclass
class BlandAltman:
    medias: np.ndarray
    diferencas: np.ndarray
    vies: float
    desvio: float
    limite_inferior: float
    limite_superior: float


def bland_altman(estimado, referencia):
    estimado, referencia = _pares(estimado, referencia)
    diferencas = estimado - referencia
    vies = float(diferencas.mean())
    desvio = float(diferencas.std(ddof=1)) if len(diferencas) > 1 else 0.0
    return BlandAltman((estimado + referencia) / 2, diferencas, vies, desvio,
                       vies - 1.96 * desvio, vies + 1.96 * desvio)


def resumir(estimado, referencia, tolerancia_bpm=5.0):
    """Todas as métricas num dicionário (para JSON e tabelas)."""
    estimado, referencia = _pares(estimado, referencia)
    ba = bland_altman(estimado, referencia)
    return {
        'n': int(len(estimado)),
        'mae_bpm': erro_absoluto_medio(estimado, referencia),
        'rmse_bpm': raiz_erro_quadratico_medio(estimado, referencia),
        'pearson_r': correlacao_pearson(estimado, referencia),
        'vies_bpm': ba.vies,
        'limite_inferior_bpm': ba.limite_inferior,
        'limite_superior_bpm': ba.limite_superior,
        f'fracao_erro_ate_{tolerancia_bpm:g}bpm': float(np.mean(np.abs(estimado - referencia) <= tolerancia_bpm)),
    }
