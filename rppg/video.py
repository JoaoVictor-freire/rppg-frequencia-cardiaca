"""
Leitura e escrita de vídeo.

Uma FonteVideo é qualquer coisa que produza quadros RGB com o instante de cada
um. Há duas: arquivos de vídeo (lidos pelo OpenCV) e sequências de imagens,
formato do dataset PURE. As duas podem ser percorridas mais de uma vez, o que
a Amplificação Euleriana usa para ler o vídeo em duas passadas sem guardá-lo
na memória.
"""
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

EXTENSOES_IMAGEM = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


@dataclass(frozen=True)
class Quadro:
    indice: int           # posição na fonte (0, 1, 2, ...)
    tempo: float          # segundos no relógio do vídeo original (o mesmo da referência)
    rgb: np.ndarray       # (h, w, 3) uint8


class FonteVideo(ABC):
    nome: str
    fps: float

    @abstractmethod
    def __iter__(self):
        """Gera objetos Quadro em ordem."""

    @property
    def n_quadros(self):
        """Número de quadros, se conhecido de antemão."""
        return None


class ArquivoVideo(FonteVideo):
    """
    Vídeo em arquivo (mp4, avi, mov...).

    inicio_s e duracao_s recortam um trecho. O instante de cada quadro é
    índice/fps contado desde o início do arquivo, mesmo num trecho recortado,
    para continuar alinhado com a referência do oxímetro. Não se usam os
    metadados de tempo do OpenCV porque eles variam entre codecs.
    """

    def __init__(self, caminho, inicio_s=0.0, duracao_s=None):
        self.caminho = Path(caminho)
        if not self.caminho.is_file():
            raise FileNotFoundError(f'Vídeo não encontrado: {self.caminho}')
        captura = self._abrir()
        self.fps = captura.get(cv2.CAP_PROP_FPS) or 0.0
        total = int(captura.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        captura.release()
        if self.fps <= 0:
            log.warning('%s não informa o fps; usando 30', self.caminho.name)
            self.fps = 30.0

        self.nome = self.caminho.stem
        self.primeiro = int(round(inicio_s * self.fps))
        limites = [total] if total > 0 else []
        if duracao_s is not None:
            limites.append(self.primeiro + int(round(duracao_s * self.fps)))
        self.ultimo = min(limites, default=None)   # None: lê até o fim do arquivo

    def _abrir(self):
        captura = cv2.VideoCapture(str(self.caminho))
        if not captura.isOpened():
            raise ValueError(f'O OpenCV não conseguiu abrir {self.caminho}')
        return captura

    @property
    def n_quadros(self):
        return None if self.ultimo is None else max(self.ultimo - self.primeiro, 0)

    def __iter__(self):
        captura = self._abrir()
        try:
            if self.primeiro:
                captura.set(cv2.CAP_PROP_POS_FRAMES, self.primeiro)
            indice = self.primeiro
            while self.ultimo is None or indice < self.ultimo:
                ok, bgr = captura.read()
                if not ok:
                    break
                yield Quadro(indice - self.primeiro, indice / self.fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                indice += 1
        finally:
            captura.release()


class SequenciaImagens(FonteVideo):
    """
    Pasta de imagens, uma por quadro (formato do PURE).

    tempos: instante de cada imagem em segundos. Sem ele, assume-se fps fixo.
    """

    def __init__(self, arquivos, tempos=None, fps=None, nome=None):
        self.arquivos = [Path(a) for a in arquivos]
        if not self.arquivos:
            raise ValueError('Sequência de imagens vazia')
        if tempos is None:
            self.fps = fps or 30.0
            self.tempos = np.arange(len(self.arquivos)) / self.fps
        else:
            self.tempos = np.asarray(tempos, dtype=np.float64) - tempos[0]
            self.fps = fps or 1.0 / np.median(np.diff(self.tempos))
        self.nome = nome or self.arquivos[0].parent.name

    @classmethod
    def da_pasta(cls, pasta, **kwargs):
        arquivos = sorted(p for p in Path(pasta).iterdir() if p.suffix.lower() in EXTENSOES_IMAGEM)
        return cls(arquivos, **kwargs)

    @property
    def n_quadros(self):
        return len(self.arquivos)

    def __iter__(self):
        for indice, (arquivo, tempo) in enumerate(zip(self.arquivos, self.tempos)):
            bgr = cv2.imread(str(arquivo), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f'Imagem ilegível: {arquivo}')
            yield Quadro(indice, float(tempo), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def abrir_video(caminho, inicio_s=0.0, duracao_s=None):
    """ArquivoVideo (recortado, se pedido) para arquivos; SequenciaImagens inteira para pastas."""
    caminho = Path(caminho)
    if caminho.is_dir():
        return SequenciaImagens.da_pasta(caminho)
    return ArquivoVideo(caminho, inicio_s, duracao_s)


class EscritorVideo:
    """Grava quadros RGB uint8 num arquivo de vídeo. Use com `with`."""

    def __init__(self, caminho, fps, codec='mp4v'):
        self.caminho = Path(caminho)
        self.caminho.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.codec = codec
        self._escritor = None

    def escrever(self, rgb):
        if self._escritor is None:
            h, w = rgb.shape[:2]
            self._escritor = cv2.VideoWriter(str(self.caminho), cv2.VideoWriter_fourcc(*self.codec),
                                             self.fps, (w, h))
            if not self._escritor.isOpened():
                raise ValueError(f'Codec {self.codec!r} indisponível para {self.caminho}')
        self._escritor.write(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self._escritor is not None:
            self._escritor.release()
