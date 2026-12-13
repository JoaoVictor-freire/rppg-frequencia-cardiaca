"""Pipeline de ponta a ponta: vídeo sintético (arquivo) e fontes em memória (modo dedo, EVM)."""
import numpy as np
import pytest

from rppg.avaliacao.sintetico import ConfigSintetico, gerar_video_sintetico
from rppg.config import ConfigEVM, ConfigPipeline
from rppg.evm import amplificar_video
from rppg.pipeline import PipelineRPPG
from rppg.video import ArquivoVideo, EscritorVideo, FonteVideo, Quadro, abrir_video


class FonteMemoria(FonteVideo):
    """Quadros gerados por uma função f(t) → rgb uint8."""

    def __init__(self, gerar, duracao_s=12.0, fps=30.0):
        self.nome, self.fps, self.gerar = 'memoria', fps, gerar
        self.n = int(duracao_s * fps)

    @property
    def n_quadros(self):
        return self.n

    def __iter__(self):
        for k in range(self.n):
            yield Quadro(k, k / self.fps, self.gerar(k / self.fps))


def quadro_pulsando(bpm, forma=(48, 64), base=(200.0, 90.0, 70.0), amplitude=0.01):
    rng = np.random.default_rng(0)

    def gerar(t):
        pulso = 1 - amplitude * np.sin(2 * np.pi * bpm / 60 * t)
        quadro = np.array(base) * pulso + rng.normal(0, 2, forma + (3,))
        return np.clip(np.round(quadro), 0, 255).astype(np.uint8)
    return gerar


@pytest.mark.lento
def test_video_sintetico_de_ponta_a_ponta(tmp_path):
    cfg = ConfigSintetico(duracao_s=15, bpm_medio=84, variacao_bpm=0, escala=0.5)
    video = gerar_video_sintetico(tmp_path, cfg)
    resultado = PipelineRPPG().processar_video(abrir_video(video))
    assert resultado.tracos.cobertura() > 0.95
    assert resultado.bpm == pytest.approx(84, abs=1.5)
    assert set(resultado.tracos.regioes) == {'testa', 'bochecha_esq', 'bochecha_dir', 'todas'}


def test_modo_dedo():
    config = ConfigPipeline()
    config.roi.modo = 'dedo'
    resultado = PipelineRPPG(config).processar_video(FonteMemoria(quadro_pulsando(96)))
    assert resultado.bpm == pytest.approx(96, abs=1.5)


def test_regiao_invalida_falha_antes_de_ler_o_video():
    config = ConfigPipeline()
    config.sinal.regiao = 'nariz'
    with pytest.raises(ValueError, match='nariz'):
        PipelineRPPG(config)


def test_trecho_recortado_mantem_o_relogio_do_video(tmp_path):
    """Com --inicio 2, o primeiro quadro está em t = 2 s, alinhado com a referência do oxímetro."""
    with EscritorVideo(tmp_path / 'v.avi', 10, 'MJPG') as escritor:
        for _ in range(50):
            escritor.escrever(np.zeros((16, 16, 3), np.uint8))
    quadros = list(ArquivoVideo(tmp_path / 'v.avi', inicio_s=2.0, duracao_s=1.0))
    assert len(quadros) == 10
    assert quadros[0].indice == 0
    assert quadros[0].tempo == pytest.approx(2.0)
    assert quadros[-1].tempo == pytest.approx(2.9)


def test_sem_rosto_gera_erro_claro():
    fonte = FonteMemoria(lambda t: np.zeros((48, 64, 3), np.uint8), duracao_s=1)
    with pytest.raises(ValueError, match='rosto'):
        PipelineRPPG().processar_video(fonte)


def test_amplificacao_euleriana(tmp_path):
    fonte = FonteMemoria(quadro_pulsando(72, forma=(64, 64), amplitude=0.002), duracao_s=8)
    cfg = ConfigEVM(alfa=40, niveis=3, f_baixa=1.0, f_alta=1.4)
    resultado = amplificar_video(fonte, tmp_path / 'evm.mp4', cfg)
    assert resultado.caminho.is_file()
    assert resultado.verde_amplificado.std() > 10 * resultado.verde_original.std()
