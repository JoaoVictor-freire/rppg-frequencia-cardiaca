"""
Leitura de vídeos com frequência cardíaca de referência (ground truth).

Formatos aceitos:

  ubfc     UBFC-rPPG (Bobbia et al., 2019), um diretório por voluntário:
             DATASET_2: vid.avi + ground_truth.txt (3 linhas: sinal PPG,
                        FC em bpm e tempo em s, valores separados por espaço);
             DATASET_1: vid.avi + gtdump.xmp (CSV: tempo em ms, FC, SpO2, PPG).
  pure     PURE (Stricker et al., 2014), uma pasta de PNGs por sessão
           (Image<timestamp ns>.png) e um JSON com "/FullPackage" (leituras do
           oxímetro: Timestamp e Value.pulseRate) e "/Image" (Timestamp de cada quadro).
  proprio  gravações do grupo, uma pasta por gravação contendo o vídeo
           (mp4, mov, avi...) e referencia.csv com colunas tempo_s,bpm, lidas no
           oxímetro ou smartwatch. Uma única linha basta se só houver um valor.

Os datasets públicos exigem cadastro e aceite de licença e não podem ser
redistribuídos; por isso ficam fora do repositório (pasta data/).
"""
import csv
import json
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from ..video import ArquivoVideo, SequenciaImagens

EXTENSOES_VIDEO = ('.mp4', '.avi', '.mov', '.mkv', '.m4v', '.webm')
BPM_VALIDO = (30.0, 250.0)   # leituras fora disso são falhas do oxímetro


@dataclass
class Referencia:
    """Leituras de frequência cardíaca do aparelho, no relógio do vídeo."""
    tempos: np.ndarray
    bpm: np.ndarray

    def __post_init__(self):
        tempos = np.atleast_1d(np.asarray(self.tempos, dtype=np.float64))
        bpm = np.atleast_1d(np.asarray(self.bpm, dtype=np.float64))
        validas = (bpm >= BPM_VALIDO[0]) & (bpm <= BPM_VALIDO[1])
        if not validas.any():
            raise ValueError('Referência sem leituras de bpm válidas')
        ordem = np.argsort(tempos[validas])
        self.tempos, self.bpm = tempos[validas][ordem], bpm[validas][ordem]

    def media(self, t0=-np.inf, t1=np.inf):
        """Média das leituras em [t0, t1]; sem leituras no intervalo, interpola no centro."""
        dentro = (self.tempos >= t0) & (self.tempos <= t1)
        if dentro.any():
            return float(self.bpm[dentro].mean())
        centro = (t0 + t1) / 2 if np.isfinite(t0) and np.isfinite(t1) else self.tempos.mean()
        return float(np.interp(centro, self.tempos, self.bpm))

    def por_janelas(self, centros, largura):
        """
        Referência de cada janela de estimativa (média das leituras dentro dela).

        A referência do vídeo inteiro deve ser a média destes valores, não a de
        todas as leituras: a estimativa do vídeo vem do espectro médio das
        janelas, que dá mais peso ao meio do vídeo (coberto por mais janelas).
        """
        return np.array([self.media(c - largura / 2, c + largura / 2) for c in centros])


@dataclass
class Gravacao:
    nome: str
    abrir: object            # função sem argumentos que devolve uma FonteVideo
    referencia: Referencia


def _ler_ground_truth_ubfc(pasta):
    if (pasta / 'ground_truth.txt').is_file():
        linhas = (pasta / 'ground_truth.txt').read_text().split('\n')
        valores = [np.array(l.split(), dtype=np.float64) for l in linhas if l.strip()]
        return Referencia(valores[2], valores[1])
    dados = np.loadtxt(pasta / 'gtdump.xmp', delimiter=',')
    return Referencia(dados[:, 0] / 1000.0, dados[:, 1])


def carregar_ubfc(raiz):
    gravacoes = []
    for video in sorted(Path(raiz).rglob('vid.avi')):
        pasta = video.parent
        if (pasta / 'ground_truth.txt').is_file() or (pasta / 'gtdump.xmp').is_file():
            gravacoes.append(Gravacao(pasta.name, partial(ArquivoVideo, video), _ler_ground_truth_ubfc(pasta)))
    return gravacoes


def _pasta_imagens_pure(arquivo_json):
    nome = arquivo_json.stem
    for candidata in (arquivo_json.parent / nome, arquivo_json.parent / nome / nome, arquivo_json.parent):
        if candidata.is_dir() and any(candidata.glob('*.png')):
            return candidata
    return None


def carregar_pure(raiz):
    gravacoes = []
    for arquivo_json in sorted(Path(raiz).rglob('*.json')):
        pasta = _pasta_imagens_pure(arquivo_json)
        if pasta is None:
            continue
        dados = json.loads(arquivo_json.read_text())
        if '/FullPackage' not in dados:
            continue
        imagens = sorted(pasta.glob('*.png'), key=lambda p: int(re.sub(r'\D', '', p.stem) or 0))
        tempos_img = np.array([int(re.sub(r'\D', '', p.stem)) for p in imagens], dtype=np.float64) / 1e9
        origem = tempos_img[0]
        pacotes = dados['/FullPackage']
        referencia = Referencia([p['Timestamp'] / 1e9 - origem for p in pacotes],
                                [p['Value']['pulseRate'] for p in pacotes])
        abrir = partial(SequenciaImagens, imagens, tempos_img - origem, nome=arquivo_json.stem)
        gravacoes.append(Gravacao(arquivo_json.stem, abrir, referencia))
    return gravacoes


def ler_referencia_csv(caminho):
    with open(caminho, newline='') as f:
        linhas = list(csv.DictReader(f))
    if not linhas:
        raise ValueError(f'{caminho} está vazio')
    return Referencia([float(l.get('tempo_s') or 0) for l in linhas], [float(l['bpm']) for l in linhas])


def carregar_proprio(raiz):
    gravacoes = []
    for pasta in sorted(p for p in Path(raiz).iterdir() if p.is_dir()):
        videos = sorted(p for p in pasta.iterdir() if p.suffix.lower() in EXTENSOES_VIDEO)
        if videos and (pasta / 'referencia.csv').is_file():
            gravacoes.append(Gravacao(pasta.name, partial(ArquivoVideo, videos[0]),
                                      ler_referencia_csv(pasta / 'referencia.csv')))
    return gravacoes


CARREGADORES = {'ubfc': carregar_ubfc, 'pure': carregar_pure, 'proprio': carregar_proprio}


def carregar_dataset(tipo, raiz):
    if tipo not in CARREGADORES:
        raise ValueError(f'Dataset desconhecido {tipo!r}; opções: {list(CARREGADORES)}')
    if not Path(raiz).is_dir():
        raise FileNotFoundError(f'Pasta não encontrada: {raiz}')
    gravacoes = CARREGADORES[tipo](raiz)
    if not gravacoes:
        raise FileNotFoundError(f'Nenhuma gravação no formato {tipo!r} em {raiz}')
    return gravacoes
