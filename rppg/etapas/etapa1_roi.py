"""
Etapa 1 — Detecção do rosto e escolha das regiões de interesse (ROI).

  1. O quadro vira níveis de cinza pela luma Y do sistema YIQ, é reduzido com
     filtro anti-aliasing e tem o histograma equalizado.
  2. O Haar cascade do OpenCV (usado só para localizar o rosto) devolve uma
     caixa. Ele roda a cada N quadros e a caixa é suavizada por média
     exponencial: uma caixa que treme muda os pixels da média a cada quadro e
     isso vira ruído no sinal.
  3. Dentro da caixa, testa e bochechas são recortadas em posições relativas.
  4. A segmentação de pele limiariza a distância de cada pixel à cor da pele
     no plano de crominância (I, Q) e descarta pixels escuros ou saturados.
     A cor de referência é medida no próprio rosto, então o limiar se adapta
     ao tom de pele e à iluminação. Um filtro mediana limpa a máscara.

No modo dedo (dedo sobre a câmera com a lanterna acesa) não há rosto: a ROI é
o centro do quadro, sem os pixels saturados.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import REGIAO_REFERENCIA_PELE, ConfigROI
from ..pdi import equalizar_histograma, filtro_mediana, luminancia, redimensionar_bilinear, reduzir, rgb_para_yiq

CASCADE_PADRAO = 'haarcascade_frontalface_default.xml'


def media_exponencial(anterior, novo, peso):
    """Suavização exponencial: o valor novo entra com peso `peso` (o primeiro entra inteiro)."""
    return novo if anterior is None else (1 - peso) * anterior + peso * novo


def faixa_luma(yiq, luma_min, luma_max):
    """Pixels nem escuros demais (sombra, cabelo) nem saturados (brilho especular)."""
    return (yiq[..., 0] >= luma_min) & (yiq[..., 0] <= luma_max)


@dataclass(frozen=True)
class Caixa:
    """Retângulo em pixels: canto superior esquerdo (x, y), largura w e altura h."""
    x: int
    y: int
    w: int
    h: int

    @property
    def area(self):
        return self.w * self.h

    def recortar(self, imagem):
        return imagem[self.y:self.y + self.h, self.x:self.x + self.w]

    def limitar(self, altura, largura):
        """Recorta a caixa para que caiba numa imagem altura×largura."""
        x0, y0 = max(self.x, 0), max(self.y, 0)
        x1, y1 = min(self.x + self.w, largura), min(self.y + self.h, altura)
        return Caixa(x0, y0, max(x1 - x0, 0), max(y1 - y0, 0))

    def sub_caixa(self, fracoes):
        """Sub-retângulo dado em frações (x0, y0, x1, y1) desta caixa, em coordenadas locais."""
        x0, y0, x1, y1 = fracoes
        cx0, cy0 = int(round(x0 * self.w)), int(round(y0 * self.h))
        cx1, cy1 = int(round(x1 * self.w)), int(round(y1 * self.h))
        return Caixa(cx0, cy0, cx1 - cx0, cy1 - cy0)

    def deslocar(self, dx, dy):
        return Caixa(self.x + dx, self.y + dy, self.w, self.h)


class DetectorRosto:
    """Haar cascade sobre a luma equalizada e reduzida do quadro."""

    def __init__(self, largura_deteccao=480, equalizar=True, fator_escala=1.1, min_vizinhos=5,
                 arquivo_cascade=None):
        caminho = arquivo_cascade or cv2.data.haarcascades + CASCADE_PADRAO
        self.cascade = cv2.CascadeClassifier(str(caminho))
        if self.cascade.empty():
            raise FileNotFoundError(f'Haar cascade não encontrado: {caminho}')
        self.largura_deteccao = largura_deteccao
        self.equalizar = equalizar
        self.fator_escala = fator_escala
        self.min_vizinhos = min_vizinhos

    def preparar(self, rgb):
        """Luma reduzida (e equalizada) em uint8, e o fator de escala até o quadro original."""
        cinza = luminancia(rgb)
        while cinza.shape[1] >= 2 * self.largura_deteccao:
            cinza = reduzir(cinza)
        if cinza.shape[1] > self.largura_deteccao:
            fator = self.largura_deteccao / cinza.shape[1]
            cinza = redimensionar_bilinear(cinza, int(round(cinza.shape[0] * fator)), self.largura_deteccao)
        cinza = np.clip(np.round(cinza), 0, 255).astype(np.uint8)
        if self.equalizar:
            cinza = equalizar_histograma(cinza)
        return cinza, rgb.shape[1] / cinza.shape[1]

    def detectar(self, rgb):
        """Caixa do maior rosto do quadro, ou None."""
        cinza, escala = self.preparar(rgb)
        lado_min = max(int(0.12 * min(cinza.shape)), 24)
        rostos = self.cascade.detectMultiScale(cinza, scaleFactor=self.fator_escala,
                                               minNeighbors=self.min_vizinhos, minSize=(lado_min, lado_min))
        if len(rostos) == 0:
            return None
        x, y, w, h = max(rostos, key=lambda r: r[2] * r[3])
        return Caixa(*(int(round(v * escala)) for v in (x, y, w, h)))


class RastreadorRosto:
    """
    Detecção periódica com suavização exponencial da caixa.

    Enquanto não há rosto, tenta detectar em todo quadro. Se o detector falhar
    depois, a última caixa é mantida (piscadas, leve rotação da cabeça).
    """

    def __init__(self, detector, intervalo=5, suavizacao=0.3):
        self.detector = detector
        self.intervalo = max(int(intervalo), 1)
        self.suavizacao = suavizacao
        self._caixa = None
        self._contador = 0

    def atualizar(self, rgb):
        if self._caixa is None or self._contador % self.intervalo == 0:
            nova = self.detector.detectar(rgb)
            if nova is not None:
                nova = np.array([nova.x, nova.y, nova.w, nova.h], dtype=np.float64)
                self._caixa = media_exponencial(self._caixa, nova, self.suavizacao)
        self._contador += 1
        if self._caixa is None:
            return None
        return Caixa(*(int(round(v)) for v in self._caixa))


class SegmentadorPele:
    """
    Máscara de pele por limiarização no plano de crominância (I, Q).

    A cor de referência é a mediana de (I, Q) num trecho central do rosto, e a
    escala é o desvio absoluto mediano (MAD), que não se deixa levar por pixels
    de narina ou barba. Um pixel é pele se

        ((I − Ī)/σ_I)² + ((Q − Q̄)/σ_Q)² ≤ k²   e   luma_min ≤ Y ≤ luma_max.
    """

    def __init__(self, k=3.0, luma_min=0.12, luma_max=0.96, tamanho_mediana=5,
                 regiao_referencia=REGIAO_REFERENCIA_PELE, atualizacao=0.2):
        self.k = k
        self.luma_min = luma_min
        self.luma_max = luma_max
        self.tamanho_mediana = tamanho_mediana
        self.regiao_referencia = regiao_referencia
        self.atualizacao = atualizacao
        self.centro = None   # (Ī, Q̄)
        self.escala = None   # (σ_I, σ_Q)

    def atualizar_modelo(self, yiq_rosto):
        h, w = yiq_rosto.shape[:2]
        referencia = Caixa(0, 0, w, h).sub_caixa(self.regiao_referencia).recortar(yiq_rosto)
        amostras = referencia[faixa_luma(referencia, self.luma_min, self.luma_max)][:, 1:]
        if len(amostras) < 20:
            return
        centro = np.median(amostras, axis=0)
        escala = np.maximum(1.4826 * np.median(np.abs(amostras - centro), axis=0), 0.003)
        self.centro = media_exponencial(self.centro, centro, self.atualizacao)
        self.escala = media_exponencial(self.escala, escala, self.atualizacao)

    def segmentar(self, yiq_rosto):
        mascara = faixa_luma(yiq_rosto, self.luma_min, self.luma_max)
        if self.centro is not None:
            distancia = (((yiq_rosto[..., 1:] - self.centro) / self.escala) ** 2).sum(axis=-1)
            mascara &= distancia <= self.k ** 2
        if self.tamanho_mediana > 1:
            mascara = filtro_mediana(mascara, self.tamanho_mediana, extensao='replicar')
        return mascara


@dataclass
class RoiQuadro:
    """Resultado da etapa 1 para um quadro."""
    caixa: Caixa                                   # rosto (ou o quadro inteiro, no modo dedo)
    regioes: dict = field(default_factory=dict)    # nome → Caixa em coordenadas do quadro
    mascaras: dict = field(default_factory=dict)   # nome → máscara booleana do tamanho da região
    mascara_pele: np.ndarray | None = None         # máscara sobre a caixa inteira


class ExtratorROI:
    """Junta rastreamento do rosto, regiões relativas e segmentação de pele."""

    def __init__(self, config=None, detector=None):
        self.config = c = config or ConfigROI()
        self.regioes = c.regioes_ativas
        self.rastreador = self.pele = None
        if c.modo == 'rosto':
            detector = detector or DetectorRosto(c.largura_deteccao, c.equalizar_histograma)
            self.rastreador = RastreadorRosto(detector, c.intervalo_deteccao, c.suavizacao_caixa)
            if c.segmentar_pele:
                self.pele = SegmentadorPele(c.k_pele, c.luma_min, c.luma_max, c.tamanho_mediana)

    def processar(self, rgb):
        """RoiQuadro do quadro rgb (uint8), ou None se não houver rosto."""
        altura, largura = rgb.shape[:2]
        if self.rastreador is None:
            caixa = Caixa(0, 0, largura, altura)
        else:
            caixa = self.rastreador.atualizar(rgb)
            if caixa is None:
                return None
            caixa = caixa.limitar(altura, largura)
            if caixa.area == 0:
                return None

        yiq = rgb_para_yiq(caixa.recortar(rgb) / 255.0)
        if self.pele is not None:
            self.pele.atualizar_modelo(yiq)
            mascara_pele = self.pele.segmentar(yiq)
        else:
            mascara_pele = faixa_luma(yiq, self.config.luma_min, self.config.luma_max)

        roi = RoiQuadro(caixa, mascara_pele=mascara_pele)
        for nome, fracoes in self.regioes.items():
            local = caixa.sub_caixa(fracoes)
            roi.regioes[nome] = local.deslocar(caixa.x, caixa.y)
            roi.mascaras[nome] = local.recortar(mascara_pele)
        return roi
