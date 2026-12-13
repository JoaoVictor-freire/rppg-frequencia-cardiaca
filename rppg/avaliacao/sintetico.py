"""
Vídeos sintéticos com frequência cardíaca conhecida, para validar o pipeline.

Eles servem para conferir que o código faz o que deveria (o bpm verdadeiro é
conhecido exatamente), não para medir o desempenho do método: o desempenho
real só se mede com vídeos de pessoas e um aparelho de referência (UBFC-rPPG,
PURE ou gravações próprias).

Parte-se de um retrato (grace_hopper.jpg, imagem de amostra que acompanha o
matplotlib) e, a cada quadro:
  - a pele do rosto (uma elipse com borda suave sobre a caixa do Haar) escurece
    e clareia com a forma de um pulso PPG, mais no verde que no vermelho e no
    azul (proporção típica do sinal de pulso na pele, de Haan e van Leest, 2014);
  - a frequência cardíaca varia devagar em torno do valor médio;
  - a iluminação muda lentamente (tendência que a etapa 3 precisa remover);
  - a cabeça balança alguns pixels (translação com interpolação bilinear);
  - soma-se ruído gaussiano de sensor e o quadro é quantizado em 8 bits.
O vídeo é gravado junto com referencia.csv (tempo_s, bpm), no mesmo formato das
gravações próprias (ver datasets.py).
"""
import csv
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.cbook
import matplotlib.image
import numpy as np

from ..etapas.etapa1_roi import DetectorRosto
from ..pdi import filtro_gaussiano, redimensionar_bilinear, transladar
from ..video import EscritorVideo

# Amplitude relativa do pulso em R, G e B (normalizada pelo verde).
VETOR_PULSO = np.array([0.33, 0.77, 0.53]) / 0.77


@dataclass
class ConfigSintetico:
    duracao_s: float = 20.0
    fps: float = 30.0
    bpm_medio: float = 75.0
    variacao_bpm: float = 4.0          # amplitude da variação lenta da FC
    periodo_variacao_s: float = 25.0
    amplitude_pulso: float = 0.006     # fração do brilho da pele no canal verde
    deriva_luz: float = 0.05           # variação lenta relativa do brilho
    movimento_px: float = 1.0
    ruido: float = 2.0                 # desvio padrão do ruído, em níveis de 0 a 255
    escala: float = 0.6                # tamanho do retrato (o original tem 600×512)
    codec: str = 'MJPG'
    semente: int = 0


def imagem_base(escala=0.6):
    """Retrato de exemplo do matplotlib, em float RGB 0–255."""
    caminho = matplotlib.cbook.get_sample_data('grace_hopper.jpg', asfileobj=False)
    imagem = np.asarray(matplotlib.image.imread(caminho), dtype=np.float64)[..., :3]
    h, w = imagem.shape[:2]
    return redimensionar_bilinear(imagem, int(round(h * escala)), int(round(w * escala)))


def mascara_rosto(imagem):
    """Elipse de borda suave sobre o rosto detectado pelo Haar cascade."""
    caixa = DetectorRosto().detectar(np.clip(imagem, 0, 255).astype(np.uint8))
    if caixa is None:
        raise RuntimeError('Nenhum rosto encontrado na imagem base')
    h, w = imagem.shape[:2]
    linhas, colunas = np.mgrid[0:h, 0:w]
    cy, cx = caixa.y + 0.52 * caixa.h, caixa.x + 0.5 * caixa.w
    elipse = ((colunas - cx) / (0.40 * caixa.w)) ** 2 + ((linhas - cy) / (0.56 * caixa.h)) ** 2 <= 1
    mascara = elipse.astype(np.float64)
    for _ in range(3):
        mascara = filtro_gaussiano(mascara)
    return mascara


def forma_pulso(fase):
    """Onda PPG aproximada por 3 harmônicos (subida rápida, incisura dicrótica), pico a pico ≈ 2."""
    onda = np.cos(fase) + 0.40 * np.cos(2 * fase - 0.6) + 0.15 * np.cos(3 * fase - 1.2)
    return 2 * onda / (onda.max() - onda.min()) if np.ptp(onda) > 0 else onda


def curva_bpm(t, cfg):
    return cfg.bpm_medio + cfg.variacao_bpm * np.sin(2 * np.pi * t / cfg.periodo_variacao_s)


def gerar_video_sintetico(pasta, cfg=None, imagem=None, mascara=None):
    """Grava pasta/video.avi e pasta/referencia.csv. Devolve o caminho do vídeo."""
    cfg = cfg or ConfigSintetico()
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.semente)

    imagem = imagem_base(cfg.escala) if imagem is None else imagem
    mascara = mascara_rosto(imagem) if mascara is None else mascara

    n = int(round(cfg.duracao_s * cfg.fps))
    t = np.arange(n) / cfg.fps
    bpm = curva_bpm(t, cfg)
    fase = 2 * np.pi * np.cumsum(bpm / 60) / cfg.fps + rng.uniform(0, 2 * np.pi)
    pulso = forma_pulso(fase)
    luz = 1 + cfg.deriva_luz * (t / cfg.duracao_s - 0.5 + 0.5 * np.sin(2 * np.pi * t / 17))
    dx = cfg.movimento_px * np.sin(2 * np.pi * 0.13 * t)
    dy = 0.6 * cfg.movimento_px * np.sin(2 * np.pi * 0.21 * t + 1)

    variacao_pele = mascara[..., np.newaxis] * VETOR_PULSO
    caminho_video = pasta / 'video.avi'
    with EscritorVideo(caminho_video, cfg.fps, cfg.codec) as escritor:
        for k in range(n):
            quadro = imagem * luz[k] * (1 - cfg.amplitude_pulso * pulso[k] * variacao_pele)
            quadro = transladar(quadro, dy[k], dx[k])
            quadro += rng.normal(0, cfg.ruido, quadro.shape)
            escritor.escrever(np.clip(np.round(quadro), 0, 255).astype(np.uint8))

    with open(pasta / 'referencia.csv', 'w', newline='') as f:
        escritor_csv = csv.writer(f)
        escritor_csv.writerow(['tempo_s', 'bpm'])
        passo = max(int(round(cfg.fps / 10)), 1)
        escritor_csv.writerows([f'{ti:.3f}', f'{bi:.3f}'] for ti, bi in zip(t[::passo], bpm[::passo]))
    return caminho_video


def gerar_dataset_sintetico(raiz, bpms=(52, 64, 75, 88, 102, 118, 135), cfg=None):
    """Um vídeo por frequência média, em raiz/sintetico_XXXbpm/."""
    cfg = cfg or ConfigSintetico()
    imagem = imagem_base(cfg.escala)
    mascara = mascara_rosto(imagem)
    caminhos = []
    for i, bpm in enumerate(bpms):
        cfg_video = replace(cfg, bpm_medio=float(bpm), semente=cfg.semente + i)
        caminhos.append(gerar_video_sintetico(Path(raiz) / f'sintetico_{int(bpm):03d}bpm', cfg_video,
                                              imagem, mascara))
    return caminhos
