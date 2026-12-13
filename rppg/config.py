"""
Parâmetros do pipeline, agrupados por etapa.

Os valores padrão seguem a descrição do projeto (passa-faixa de 0,7 a 4 Hz,
FFT em janelas deslizantes) e o que é usual na literatura de rPPG. Todos podem
ser alterados pela linha de comando (ver rppg/cli.py).
"""
from dataclasses import asdict, dataclass, field
from typing import Literal

# Regiões de interesse em frações da caixa do rosto: (x0, y0, x1, y1), com x na
# horizontal e y na vertical. Testa e bochechas têm pele fina e muito
# vascularizada, sem barba, sobrancelha ou boca no meio.
REGIOES_ROSTO = {
    'testa':        (0.30, 0.06, 0.70, 0.22),
    'bochecha_esq': (0.14, 0.50, 0.36, 0.72),
    'bochecha_dir': (0.64, 0.50, 0.86, 0.72),
}

# Trecho central do rosto (nariz e bochechas) de onde se estima a cor da pele.
REGIAO_REFERENCIA_PELE = (0.30, 0.45, 0.70, 0.65)

# No modo dedo o quadro inteiro é pele; usa-se só o centro, longe das bordas
# da lente, onde a luz da lanterna é mais uniforme.
REGIAO_DEDO = {'dedo': (0.20, 0.20, 0.80, 0.80)}

# Nome da série que soma os pixels de todas as regiões.
REGIAO_TODAS = 'todas'


@dataclass
class ConfigROI:
    """Etapa 1: detecção do rosto, regiões de interesse e segmentação de pele."""
    modo: Literal['rosto', 'dedo'] = 'rosto'
    intervalo_deteccao: int = 5          # roda o Haar cascade a cada N quadros
    suavizacao_caixa: float = 0.3        # peso da nova detecção na média exponencial da caixa
    largura_deteccao: int = 480          # o quadro é reduzido a esta largura antes do Haar
    equalizar_histograma: bool = True
    segmentar_pele: bool = True
    k_pele: float = 3.0                  # tolerância em desvios (MAD) de I e Q em torno da pele
    luma_min: float = 0.12               # descarta sombras, sobrancelhas e cabelo (fração de 255)
    luma_max: float = 0.96               # descarta brilho especular e pixels saturados
    tamanho_mediana: int = 5             # limpeza da máscara de pele (ruído sal-e-pimenta)
    regioes: dict = field(default_factory=lambda: dict(REGIOES_ROSTO))

    @property
    def regioes_ativas(self):
        """Regiões usadas de fato: as do rosto, ou o centro do quadro no modo dedo."""
        return REGIAO_DEDO if self.modo == 'dedo' else self.regioes


@dataclass
class ConfigSinal:
    """Etapas 2 e 3: combinação dos canais, remoção de tendência e normalização."""
    metodo: Literal['verde', 'pos'] = 'verde'
    regiao: str = REGIAO_TODAS           # junta os pixels de todas as regiões
    tendencia: Literal['media_movel', 'suavidade'] = 'media_movel'
    janela_tendencia_s: float = 2.0      # largura da média móvel
    passadas_media: int = 2              # 2 passadas = máscara triangular, lóbulos laterais menores
    corte_suavidade_hz: float = 0.3      # para tendencia='suavidade' (Tarvainen et al., 2002)


@dataclass
class ConfigFiltro:
    """Etapa 4: passa-faixa aplicado no domínio da frequência."""
    f_baixa: float = 0.7                 # 42 bpm
    f_alta: float = 4.0                  # 240 bpm
    tipo: Literal['butterworth', 'ideal'] = 'butterworth'
    ordem: int = 4


@dataclass
class ConfigEstimativa:
    """Etapa 5: FFT em janelas deslizantes e escolha do pico dominante."""
    janela_s: float = 10.0
    passo_s: float = 1.0
    resolucao_bpm: float = 0.5           # espaçamento da grade de frequências (zero-padding)
    mediana_bpm: int = 5                 # mediana móvel na série de bpm (1 desliga)
    largura_snr_hz: float = 0.1          # meia-largura da faixa do pico no cálculo do SNR


@dataclass
class ConfigPipeline:
    roi: ConfigROI = field(default_factory=ConfigROI)
    sinal: ConfigSinal = field(default_factory=ConfigSinal)
    filtro: ConfigFiltro = field(default_factory=ConfigFiltro)
    estimativa: ConfigEstimativa = field(default_factory=ConfigEstimativa)

    def como_dict(self):
        return asdict(self)


@dataclass
class ConfigEVM:
    """Amplificação Euleriana de cor (Wu et al., 2012)."""
    alfa: float = 50.0                   # ganho aplicado à variação filtrada
    niveis: int = 4                      # profundidade da pirâmide
    f_baixa: float = 0.8                 # Hz
    f_alta: float = 2.0                  # Hz
    atenuacao_crominancia: float = 1.0   # ganho extra em I e Q (1 = mesmo que Y)
    largura_max: int = 640               # reduz o vídeo antes de processar
