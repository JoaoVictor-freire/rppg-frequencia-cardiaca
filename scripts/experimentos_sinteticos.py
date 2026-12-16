"""
Experimentos com vídeos sintéticos: opções do pipeline e riscos da descrição.

  1. Opções: combinação de canais, remoção de tendência, tipo de filtro e
     segmentação de pele, sobre o dataset sintético padrão.
  2. Riscos: compressão do vídeo, movimento da cabeça, ruído do sensor e
     amplitude do pulso (pele escura ou maquiagem reduzem a amplitude).

Os números servem para comparar as opções entre si em condições controladas;
não são o desempenho do método em pessoas reais.

Uso: python scripts/experimentos_sinteticos.py   (gera data/experimentos/ e
output/experimentos/resultados.md; leva alguns minutos na primeira vez)
"""
import logging
import sys
from dataclasses import replace
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from rppg.avaliacao.avaliar import avaliar  # noqa: E402
from rppg.avaliacao.datasets import carregar_dataset  # noqa: E402
from rppg.avaliacao.sintetico import ConfigSintetico, gerar_dataset_sintetico  # noqa: E402
from rppg.config import ConfigPipeline  # noqa: E402
from rppg.pipeline import PipelineRPPG  # noqa: E402

DADOS = RAIZ / 'data' / 'experimentos'
SAIDA = RAIZ / 'output' / 'experimentos'
BPMS = (52, 64, 75, 88, 102, 118, 135)
BPMS_RISCOS = (64, 88, 118)


def config(**alteracoes):
    """ConfigPipeline padrão com alterações secao__campo=valor, ex.: config(sinal__metodo='pos')."""
    cfg = ConfigPipeline()
    for chave, valor in alteracoes.items():
        secao, campo = chave.split('__')
        setattr(getattr(cfg, secao), campo, valor)
    return cfg


def dataset(nome, cfg_sintetico, bpms):
    pasta = DADOS / nome
    if not pasta.is_dir():
        logging.info('Gerando %s', nome)
        gerar_dataset_sintetico(pasta, bpms, cfg_sintetico)
    return carregar_dataset('proprio', pasta)


def linha(rotulo, gravacoes, cfg, pasta_cache):
    r = avaliar(gravacoes, PipelineRPPG(cfg), pasta_cache)
    v, j = r.metricas('video'), r.metricas('janela')
    return (f'| {rotulo} | {v["mae_bpm"]:.2f} | {j["mae_bpm"]:.2f} | {j["rmse_bpm"]:.2f} | '
            f'{j["pearson_r"]:.3f} | {j["fracao_erro_ate_5bpm"]:.0%} |')


CABECALHO = ('| Configuração | MAE vídeo (bpm) | MAE janela (bpm) | RMSE janela (bpm) | Pearson r (janela) '
             '| janelas com erro ≤ 5 bpm |\n|---|---|---|---|---|---|')


def main():
    logging.basicConfig(level=logging.WARNING, format='%(message)s')
    base = ConfigSintetico()
    linhas = ['## 1. Opções do pipeline (7 vídeos, 52–135 bpm)', '', CABECALHO]

    gravacoes = dataset('padrao', base, BPMS)
    cache = SAIDA / 'cache' / 'padrao'
    for rotulo, cfg in [
        ('padrão: verde, média móvel, Butterworth, com pele', config()),
        ('POS no lugar do verde', config(sinal__metodo='pos')),
        ('smoothness priors no lugar da média móvel', config(sinal__tendencia='suavidade')),
        ('filtro ideal no lugar do Butterworth', config(filtro__tipo='ideal')),
        ('sem segmentação de pele', config(roi__segmentar_pele=False)),
        ('só a testa', config(sinal__regiao='testa')),
        ('só a bochecha esquerda', config(sinal__regiao='bochecha_esq')),
    ]:
        linhas.append(linha(rotulo, gravacoes, cfg, cache))
        print(linhas[-1])

    linhas += ['', '## 2. Riscos (3 vídeos: 64, 88 e 118 bpm; verde × POS)', '', CABECALHO]
    for nome, pasta, cfg_sintetico in [
        ('sem perdas (FFV1)', 'ffv1', replace(base, codec='FFV1')),
        ('MJPEG (padrão)', 'mjpeg', base),
        ('MPEG-4 (mp4v)', 'mp4v', replace(base, codec='mp4v')),
        ('movimento de 4 px', 'movimento_4px', replace(base, movimento_px=4.0)),
        ('ruído 4× maior', 'ruido_4x', replace(base, ruido=8.0)),
        ('pulso 3× mais fraco', 'pulso_fraco', replace(base, amplitude_pulso=0.002)),
        ('pulso 3× mais fraco + MPEG-4', 'pulso_fraco_mp4v', replace(base, amplitude_pulso=0.002, codec='mp4v')),
    ]:
        gravacoes = dataset(pasta, cfg_sintetico, BPMS_RISCOS)
        for metodo in ('verde', 'pos'):
            linhas.append(linha(f'{nome}, {metodo}', gravacoes, config(sinal__metodo=metodo),
                                SAIDA / 'cache' / pasta))
            print(linhas[-1])

    SAIDA.mkdir(parents=True, exist_ok=True)
    (SAIDA / 'resultados.md').write_text('\n'.join(linhas) + '\n')
    print(f'\nTabela em {SAIDA / "resultados.md"}')


if __name__ == '__main__':
    main()
