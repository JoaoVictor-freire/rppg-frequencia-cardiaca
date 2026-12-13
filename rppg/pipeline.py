"""
Pipeline completo: vídeo → bpm.

As etapas 1 e 2 percorrem o vídeo quadro a quadro e produzem as médias RGB
por região (TracosRGB). As etapas 3 a 5 trabalham só com essa série, então os
traços podem ser salvos em disco e reprocessados com outros parâmetros sem
ler o vídeo de novo (a avaliação em datasets usa isso como cache).
"""
import logging
from dataclasses import dataclass

import numpy as np

from .config import REGIAO_TODAS, ConfigPipeline
from .etapas.etapa1_roi import ExtratorROI
from .etapas.etapa2_extracao import TracosRGB, combinar_canais, extrair_tracos, reamostrar_uniforme
from .etapas.etapa3_preprocessamento import SinalPreprocessado, preprocessar
from .etapas.etapa4_passa_faixa import filtrar
from .etapas.etapa5_estimativa import EstimativaFC, estimar_frequencia_cardiaca

log = logging.getLogger(__name__)


@dataclass
class ResultadoRPPG:
    tracos: TracosRGB                   # etapas 1 e 2
    regiao: str
    metodo: str
    tempos: np.ndarray                  # grade uniforme (s)
    fs: float
    rgb: np.ndarray                     # (T, 3) médias reamostradas da região
    preprocessado: SinalPreprocessado   # etapa 3
    filtrado: np.ndarray                # etapa 4
    estimativa: EstimativaFC            # etapa 5

    @property
    def bpm(self):
        return self.estimativa.bpm

    @property
    def tempos_janelas(self):
        """Centro de cada janela no relógio do vídeo (s)."""
        return self.tempos[0] + self.estimativa.tempos

    def resumo(self):
        e = self.estimativa
        return {
            'video': self.tracos.nome,
            'bpm': round(e.bpm, 2),
            'bpm_mediana_janelas': round(float(np.median(e.bpm_suavizado)), 2),
            'snr_db': round(e.snr, 2),
            'metodo': self.metodo,
            'regiao': self.regiao,
            'fps': round(self.fs, 3),
            'duracao_s': round(len(self.tempos) / self.fs, 2),
            'cobertura_roi': round(self.tracos.cobertura(self.regiao), 4),
            'janelas': {
                'tempo_s': np.round(self.tempos_janelas, 3).tolist(),
                'bpm': np.round(e.bpm_suavizado, 2).tolist(),
                'bpm_bruto': np.round(e.bpm_janelas, 2).tolist(),
                'snr_db': np.round(e.snr_janelas, 2).tolist(),
            },
        }


class PipelineRPPG:
    def __init__(self, config=None):
        self.config = config or ConfigPipeline()
        validas = [*self.config.roi.regioes_ativas, REGIAO_TODAS]
        if self.config.sinal.regiao not in validas:
            raise ValueError(f'Região {self.config.sinal.regiao!r} não existe; opções: {", ".join(validas)}')

    def extrair_tracos(self, fonte, observador=None):
        """Etapas 1 e 2 sobre todos os quadros da fonte."""
        extrator = ExtratorROI(self.config.roi)
        tracos = extrair_tracos(fonte, extrator, observador)
        log.info('%s: %d quadros, ROI em %.0f%% deles', fonte.nome, len(tracos.tempos),
                 100 * tracos.cobertura())
        return tracos

    def processar_tracos(self, tracos, regiao=None):
        """Etapas 3 a 5 sobre a série de uma região."""
        cs, cf = self.config.sinal, self.config.filtro
        regiao = regiao or cs.regiao
        if regiao not in tracos.medias:
            raise ValueError(f'Região {regiao!r} não existe; opções: {", ".join(tracos.regioes)}')

        fs = tracos.fps
        tempos, rgb = reamostrar_uniforme(tracos.tempos, tracos.medias[regiao], fs)
        bruto = combinar_canais(rgb, fs, cs.metodo)
        preprocessado = preprocessar(tempos, bruto, fs, cs)
        filtrado = filtrar(preprocessado.normalizado, fs, cf)
        estimativa = estimar_frequencia_cardiaca(filtrado, fs, self.config.estimativa, cf.f_baixa, cf.f_alta)
        return ResultadoRPPG(tracos, regiao, cs.metodo, tempos, fs, rgb, preprocessado, filtrado, estimativa)

    def processar_video(self, fonte, observador=None):
        return self.processar_tracos(self.extrair_tracos(fonte, observador))

    def comparar_regioes(self, tracos):
        """Resultado de cada região isolada e de todas juntas, para ver onde o sinal é mais forte."""
        resultados = {}
        for regiao in tracos.regioes:
            if tracos.cobertura(regiao) > 0:
                resultados[regiao] = self.processar_tracos(tracos, regiao)
        return resultados
