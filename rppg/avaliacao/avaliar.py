"""
Avaliação do pipeline num conjunto de gravações com referência.

Dois níveis de comparação:
  - por vídeo: um bpm estimado (espectro médio) contra a média da referência
    no mesmo trecho. É o nível pedido para o Pearson "entre vídeos";
  - por janela: cada estimativa de 10 s contra a média da referência naquela
    janela, o que mede também se o método acompanha variações dentro do vídeo.

Os traços RGB extraídos (etapas 1 e 2, a parte lenta) ficam em cache, então
dá para testar outros parâmetros das etapas 3 a 5 sem reler os vídeos.
"""
import csv
import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..etapas.etapa2_extracao import TracosRGB
from .metricas import resumir

log = logging.getLogger(__name__)


@dataclass
class ResultadoAvaliacao:
    por_video: list = field(default_factory=list)    # dicts: video, bpm_referencia, bpm_estimado, ...
    por_janela: list = field(default_factory=list)   # dicts: video, tempo_s, bpm_referencia, bpm_estimado
    resultados: dict = field(default_factory=dict)   # video → ResultadoRPPG (para figuras)

    def metricas(self, nivel='video'):
        linhas = self.por_video if nivel == 'video' else self.por_janela
        if not linhas:
            return {}
        return resumir([l['bpm_estimado'] for l in linhas], [l['bpm_referencia'] for l in linhas])


def assinatura_roi(config_roi):
    """Identifica a configuração das etapas 1 e 2: traços de outra configuração não servem."""
    return hashlib.sha1(json.dumps(asdict(config_roi), sort_keys=True).encode()).hexdigest()[:8]


def tracos_com_cache(gravacao, pipeline, pasta_cache=None, observador=None):
    """Extrai os traços da gravação ou os lê do cache, se já existirem com a mesma configuração de ROI."""
    arquivo = None
    if pasta_cache:
        arquivo = Path(pasta_cache) / f'{gravacao.nome}_{assinatura_roi(pipeline.config.roi)}.npz'
    if arquivo is not None and arquivo.is_file():
        return TracosRGB.carregar(arquivo)
    tracos = pipeline.extrair_tracos(gravacao.abrir(), observador)
    tracos.nome = gravacao.nome
    if arquivo is not None:
        tracos.salvar(arquivo)
    return tracos


def avaliar(gravacoes, pipeline, pasta_cache=None, observador=None):
    """Roda o pipeline em cada gravação e compara com a referência."""
    resultado = ResultadoAvaliacao()
    for i, gravacao in enumerate(gravacoes, 1):
        log.info('[%d/%d] %s', i, len(gravacoes), gravacao.nome)
        try:
            r = pipeline.processar_tracos(tracos_com_cache(gravacao, pipeline, pasta_cache, observador))
        except ValueError as erro:
            log.warning('%s ignorado: %s', gravacao.nome, erro)
            continue

        e = r.estimativa
        resultado.resultados[gravacao.nome] = r
        referencia_janelas = gravacao.referencia.por_janelas(r.tempos_janelas, e.janela_s)
        referencia_video = float(referencia_janelas.mean())
        resultado.por_video.append({
            'video': gravacao.nome,
            'bpm_referencia': referencia_video,
            'bpm_estimado': e.bpm,
            'erro_bpm': e.bpm - referencia_video,
            'snr_db': e.snr,
            'cobertura_roi': r.tracos.cobertura(r.regiao),
        })
        for t, ref, bpm in zip(r.tempos_janelas, referencia_janelas, e.bpm_suavizado):
            resultado.por_janela.append({
                'video': gravacao.nome,
                'tempo_s': float(t),
                'bpm_referencia': float(ref),
                'bpm_estimado': float(bpm),
            })
    return resultado


def _salvar_csv(linhas, caminho):
    with open(caminho, 'w', newline='') as f:
        escritor = csv.DictWriter(f, fieldnames=list(linhas[0]))
        escritor.writeheader()
        for linha in linhas:
            escritor.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in linha.items()})


def salvar_avaliacao(resultado, pasta, config=None):
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    if resultado.por_video:
        _salvar_csv(resultado.por_video, pasta / 'resultados_por_video.csv')
        _salvar_csv(resultado.por_janela, pasta / 'resultados_por_janela.csv')
    conteudo = {'por_video': resultado.metricas('video'), 'por_janela': resultado.metricas('janela')}
    if config is not None:
        conteudo['config'] = config.como_dict()
    (pasta / 'metricas.json').write_text(json.dumps(conteudo, indent=2, ensure_ascii=False))
