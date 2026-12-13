"""
Amplificação Euleriana de Vídeo, variante de cor (Wu et al., 2012).

  1. Cada quadro vai para YIQ e é decomposto numa pirâmide laplaciana. O
     resíduo do topo, G_n, é uma versão muito reduzida e borrada do quadro:
     guarda a cor média de cada pedaço do rosto, sem textura nem ruído.
  2. A série temporal de cada pixel de G_n passa por um passa-faixa ideal
     (DFT ao longo do tempo, ×H(f), DFT inversa) na faixa do pulso.
  3. A variação filtrada é multiplicada por α e somada de volta. Como a
     reconstrução da pirâmide é linear, isso é o mesmo que somar
     expandir_ate_base(α·variação) ao quadro original (ver pdi/piramide.py).

O vídeo é lido duas vezes, uma para os passos 1 e 2 e outra para o 3, para não
guardar todos os quadros na memória: só os topos da pirâmide, que são pequenos.
"""
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ConfigEVM
from .etapas.etapa1_roi import DetectorRosto
from .etapas.etapa4_passa_faixa import resposta_frequencia, verificar_nyquist
from .pdi import expandir_ate_base, piramide_gaussiana, redimensionar_bilinear, rgb_para_yiq, yiq_para_rgb
from .video import EscritorVideo

log = logging.getLogger(__name__)


@dataclass
class ResultadoEVM:
    caminho: Path
    fps: float
    banda_hz: tuple
    tempos: np.ndarray
    verde_original: np.ndarray      # média do verde na testa, quadro a quadro
    verde_amplificado: np.ndarray


def _preparar(rgb, largura_max):
    """Quadro em float [0, 1], reduzido se for mais largo que largura_max."""
    quadro = rgb / 255.0
    h, w = quadro.shape[:2]
    if w > largura_max:
        quadro = redimensionar_bilinear(quadro, int(round(h * largura_max / w)), largura_max)
    return quadro


def filtro_temporal_ideal(serie, fs, f_baixa, f_alta):
    """Passa-faixa ideal ao longo do eixo 0 (tempo), para cada pixel e canal."""
    verificar_nyquist(fs, f_alta)
    espectro = np.fft.rfft(serie, axis=0)
    h = resposta_frequencia(np.fft.rfftfreq(len(serie), d=1 / fs), f_baixa, f_alta, tipo='ideal')
    return np.fft.irfft(espectro * h.reshape((-1,) + (1,) * (serie.ndim - 1)), n=len(serie), axis=0)


def _regiao_medida(quadro):
    """Testa do rosto detectado (ou o centro do quadro) para acompanhar a cor."""
    caixa = DetectorRosto().detectar(np.round(quadro * 255).astype(np.uint8))
    h, w = quadro.shape[:2]
    if caixa is None:
        return slice(h // 3, 2 * h // 3), slice(w // 3, 2 * w // 3)
    return (slice(caixa.y + int(0.08 * caixa.h), caixa.y + int(0.22 * caixa.h)),
            slice(caixa.x + int(0.3 * caixa.w), caixa.x + int(0.7 * caixa.w)))


def amplificar_video(fonte, caminho_saida, config=None, lado_a_lado=True):
    """Grava o vídeo amplificado (ao lado do original, se lado_a_lado) e devolve ResultadoEVM."""
    c = config or ConfigEVM()

    topos, formas, regiao = [], None, None
    for quadro in fonte:
        rgb = _preparar(quadro.rgb, c.largura_max)
        if regiao is None:
            regiao = _regiao_medida(rgb)
        piramide = piramide_gaussiana(rgb_para_yiq(rgb), c.niveis)
        formas = [g.shape[:2] for g in piramide[:-1]]
        topos.append(piramide[-1])
    if not topos:
        raise ValueError(f'A fonte {fonte.nome!r} não tem quadros')
    log.info('EVM: %d quadros, topo da pirâmide %s', len(topos), topos[0].shape[:2])

    variacao = filtro_temporal_ideal(np.array(topos), fonte.fps, c.f_baixa, c.f_alta)
    variacao *= np.array([c.alfa, c.alfa * c.atenuacao_crominancia, c.alfa * c.atenuacao_crominancia])

    tempos, verde_original, verde_amplificado = [], [], []
    with EscritorVideo(caminho_saida, fonte.fps) as escritor:
        for quadro, delta in zip(fonte, variacao):
            tempos.append(quadro.tempo)
            rgb = _preparar(quadro.rgb, c.largura_max)
            amplificado = np.clip(yiq_para_rgb(rgb_para_yiq(rgb) + expandir_ate_base(delta, formas)), 0, 1)
            verde_original.append(rgb[regiao][..., 1].mean())
            verde_amplificado.append(amplificado[regiao][..., 1].mean())
            saida = np.hstack([rgb, amplificado]) if lado_a_lado else amplificado
            escritor.escrever(np.round(saida * 255).astype(np.uint8))

    return ResultadoEVM(Path(caminho_saida), fonte.fps, (c.f_baixa, c.f_alta), np.array(tempos),
                        np.array(verde_original), np.array(verde_amplificado))
