"""
Linha de comando.

  python main.py estimar VIDEO        frequência cardíaca de um vídeo + figuras de cada etapa
  python main.py avaliar ...          MAE, Pearson e Bland-Altman num dataset com referência
  python main.py amplificar VIDEO     Amplificação Euleriana (vídeo com o pulso visível)
  python main.py sintetico            gera vídeos sintéticos com bpm conhecido

Use `python main.py <comando> -h` para ver as opções de cada um.
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path


from .avaliacao import datasets
from .avaliacao.avaliar import avaliar, salvar_avaliacao
from .avaliacao.metricas import resumir
from .config import ConfigEVM, ConfigPipeline
from .pipeline import PipelineRPPG
from .video import ArquivoVideo, abrir_video

log = logging.getLogger('rppg')

SAIDA_PADRAO = Path('output')
NOMES_NIVEL = {'video': 'vídeo', 'janela': 'janela'}


class Observador:
    """Mostra o progresso da leitura e guarda um quadro com ROI para a figura da etapa 1."""

    def __init__(self, fonte, segundo_amostra=2.0):
        self.total = fonte.n_quadros
        self.indice_amostra = int(segundo_amostra * fonte.fps)
        self.amostra = None
        self._proximo_aviso = 0.1

    def __call__(self, quadro, roi):
        if roi is not None and (self.amostra is None or quadro.indice == self.indice_amostra):
            self.amostra = (quadro, roi)
        if self.total and (quadro.indice + 1) / self.total >= self._proximo_aviso:
            log.info('  %3.0f%% dos quadros', 100 * self._proximo_aviso)
            self._proximo_aviso += 0.1


# ---------------------------------------------------------------- opções comuns

def _opcoes_pipeline(parser):
    g = parser.add_argument_group('pipeline')
    g.add_argument('--modo', choices=['rosto', 'dedo'], default='rosto',
                   help='rosto (padrão) ou dedo sobre a câmera com a lanterna acesa')
    g.add_argument('--metodo', choices=['verde', 'pos'], default='verde', help='combinação dos canais (etapa 2)')
    g.add_argument('--regiao', default=None, help='testa, bochecha_esq, bochecha_dir ou todas (padrão)')
    g.add_argument('--sem-pele', action='store_true', help='não segmenta a pele (usa os retângulos inteiros)')
    g.add_argument('--tendencia', choices=['media_movel', 'suavidade'], default='media_movel', help='etapa 3')
    g.add_argument('--filtro', choices=['butterworth', 'ideal'], default='butterworth', help='etapa 4')
    g.add_argument('--banda', nargs=2, type=float, metavar=('F_BAIXA', 'F_ALTA'), default=(0.7, 4.0),
                   help='faixa do passa-faixa em Hz (padrão 0.7 4.0)')
    g.add_argument('--janela', type=float, default=10.0, help='duração da janela da FFT em s (etapa 5)')
    g.add_argument('--passo', type=float, default=1.0, help='avanço da janela em s')


def _config(args):
    cfg = ConfigPipeline()
    cfg.roi.modo = args.modo
    cfg.roi.segmentar_pele = not args.sem_pele
    cfg.sinal.metodo = args.metodo
    cfg.sinal.tendencia = args.tendencia
    cfg.sinal.regiao = args.regiao or ('dedo' if args.modo == 'dedo' else 'todas')
    cfg.filtro.tipo = args.filtro
    cfg.filtro.f_baixa, cfg.filtro.f_alta = args.banda
    cfg.estimativa.janela_s = args.janela
    cfg.estimativa.passo_s = args.passo
    return cfg


# ---------------------------------------------------------------- comandos

def comando_estimar(args):
    from . import visualizacao as vis

    fonte = abrir_video(args.video, **({} if Path(args.video).is_dir() else
                                       {'inicio_s': args.inicio, 'duracao_s': args.duracao}))
    saida = Path(args.saida or SAIDA_PADRAO / fonte.nome)
    pipeline = PipelineRPPG(_config(args))
    referencia = datasets.ler_referencia_csv(args.referencia) if args.referencia else None

    log.info('Lendo %s (%.2f quadros/s)', fonte.nome, fonte.fps)
    inicio = time.perf_counter()
    observador = Observador(fonte)
    tracos = pipeline.extrair_tracos(fonte, observador)
    tracos.salvar(saida / 'tracos.npz')
    resultado = pipeline.processar_tracos(tracos)
    log.info('Processado em %.1f s', time.perf_counter() - inicio)

    resumo = resultado.resumo()
    if referencia is not None:
        e = resultado.estimativa
        ref_janelas = referencia.por_janelas(resultado.tempos_janelas, e.janela_s)
        resumo['referencia'] = {
            'bpm': float(ref_janelas.mean()),
            'erro_bpm': resultado.bpm - float(ref_janelas.mean()),
            'por_janela': resumir(e.bpm_suavizado, ref_janelas) if len(ref_janelas) > 1 else None,
        }
    resumo['config'] = pipeline.config.como_dict()
    saida.mkdir(parents=True, exist_ok=True)
    (saida / 'resultado.json').write_text(json.dumps(resumo, indent=2, ensure_ascii=False))

    if not args.sem_figuras:
        if observador.amostra is not None:
            quadro, roi = observador.amostra
            vis.figura_roi(quadro.rgb, roi, saida / 'etapa1_roi.png')
        vis.figura_extracao(resultado, saida / 'etapa2_extracao.png')
        vis.figura_preprocessamento(resultado, saida / 'etapa3_preprocessamento.png')
        vis.figura_passa_faixa(resultado, pipeline.config.filtro, saida / 'etapa4_passa_faixa.png')
        vis.figura_estimativa(resultado, saida / 'etapa5_estimativa.png', referencia)
        if len(tracos.regioes) > 2:
            vis.figura_regioes(pipeline.comparar_regioes(tracos), saida / 'regioes_snr.png')

    print(f'\nFrequência cardíaca estimada: {resultado.bpm:.1f} bpm  (SNR {resultado.estimativa.snr:.1f} dB)')
    if referencia is not None:
        print(f'Referência: {resumo["referencia"]["bpm"]:.1f} bpm  (erro {resumo["referencia"]["erro_bpm"]:+.1f} bpm)')
    print(f'Resultados em {saida}/')


def comando_avaliar(args):
    from . import visualizacao as vis

    gravacoes = datasets.carregar_dataset(args.dataset, args.caminho)
    saida = Path(args.saida or SAIDA_PADRAO / f'avaliacao_{args.dataset}')
    pipeline = PipelineRPPG(_config(args))
    log.info('%d gravações encontradas em %s', len(gravacoes), args.caminho)

    cache = None if args.sem_cache else saida / 'cache'
    resultado = avaliar(gravacoes, pipeline, cache)
    if not resultado.por_video:
        raise SystemExit('Nenhuma gravação pôde ser processada')
    salvar_avaliacao(resultado, saida, pipeline.config)

    for nivel, linhas in (('video', resultado.por_video), ('janela', resultado.por_janela)):
        est = [l['bpm_estimado'] for l in linhas]
        ref = [l['bpm_referencia'] for l in linhas]
        rotulo = NOMES_NIVEL[nivel]
        vis.figura_bland_altman(est, ref, saida / f'bland_altman_{nivel}.png', f'Bland-Altman por {rotulo}')
        vis.figura_dispersao(est, ref, saida / f'dispersao_{nivel}.png', f'Estimado × referência por {rotulo}')
    if not args.sem_figuras:
        por_nome = {g.nome: g for g in gravacoes}
        for nome, r in resultado.resultados.items():
            vis.figura_estimativa(r, saida / 'videos' / f'{nome}.png', por_nome[nome].referencia)

    print(f'\n{"vídeo":<28}{"referência":>12}{"estimado":>10}{"erro":>8}{"SNR":>8}')
    for l in resultado.por_video:
        print(f'{l["video"]:<28}{l["bpm_referencia"]:>12.1f}{l["bpm_estimado"]:>10.1f}'
              f'{l["erro_bpm"]:>+8.1f}{l["snr_db"]:>8.1f}')
    for nivel in ('video', 'janela'):
        m = resultado.metricas(nivel)
        print(f'\nPor {NOMES_NIVEL[nivel]} (n = {m["n"]}): MAE {m["mae_bpm"]:.2f} bpm · RMSE {m["rmse_bpm"]:.2f} bpm · '
              f'Pearson r {m["pearson_r"]:.3f} · viés {m["vies_bpm"]:+.2f} '
              f'[{m["limite_inferior_bpm"]:+.2f}, {m["limite_superior_bpm"]:+.2f}] bpm')
    print(f'\nResultados em {saida}/')


def comando_amplificar(args):
    from . import visualizacao as vis
    from .evm import amplificar_video

    cfg = ConfigEVM(alfa=args.alfa, niveis=args.niveis, largura_max=args.largura,
                    inicio_s=args.inicio, duracao_s=args.duracao)
    fonte = ArquivoVideo(args.video, cfg.inicio_s, cfg.duracao_s)
    saida = Path(args.saida or SAIDA_PADRAO / fonte.nome)

    if args.banda:
        cfg.f_baixa, cfg.f_alta = args.banda
    else:
        log.info('Estimando a frequência cardíaca para centrar a faixa do filtro temporal')
        bpm = PipelineRPPG().processar_video(fonte).bpm
        cfg.f_baixa, cfg.f_alta = max(bpm / 60 - 0.25, 0.5), bpm / 60 + 0.25
        log.info('  %.1f bpm → faixa %.2f–%.2f Hz', bpm, cfg.f_baixa, cfg.f_alta)

    resultado = amplificar_video(fonte, saida / 'amplificado.mp4', cfg)
    vis.figura_evm(resultado, saida / 'amplificacao.png')
    print(f'\nVídeo amplificado (original | amplificado): {resultado.caminho}')


def comando_sintetico(args):
    from .avaliacao.sintetico import ConfigSintetico, gerar_dataset_sintetico

    cfg = ConfigSintetico(duracao_s=args.duracao, codec=args.codec, ruido=args.ruido,
                          amplitude_pulso=args.amplitude, movimento_px=args.movimento)
    caminhos = gerar_dataset_sintetico(args.saida, args.bpms, cfg)
    print(f'{len(caminhos)} vídeos em {args.saida}/ (formato "proprio")')


# ---------------------------------------------------------------- argparse

def criar_parser():
    parser = argparse.ArgumentParser(prog='rppg', description='Frequência cardíaca por vídeo (rPPG)')
    parser.add_argument('-v', '--verboso', action='store_true', help='mostra mensagens de depuração')
    sub = parser.add_subparsers(dest='comando', required=True)

    p = sub.add_parser('estimar', help='estima a frequência cardíaca de um vídeo')
    p.add_argument('video', help='arquivo de vídeo ou pasta de imagens')
    p.add_argument('--referencia', help='CSV tempo_s,bpm do oxímetro/smartwatch, para comparar')
    p.add_argument('--inicio', type=float, default=0.0, help='início do trecho, em s')
    p.add_argument('--duracao', type=float, default=None, help='duração do trecho, em s')
    p.add_argument('--saida', help='pasta de saída (padrão output/<nome do vídeo>)')
    p.add_argument('--sem-figuras', action='store_true')
    _opcoes_pipeline(p)
    p.set_defaults(funcao=comando_estimar)

    p = sub.add_parser('avaliar', help='MAE, Pearson e Bland-Altman num dataset')
    p.add_argument('--dataset', choices=list(datasets.CARREGADORES), required=True)
    p.add_argument('--caminho', required=True, help='pasta raiz do dataset')
    p.add_argument('--saida', help='pasta de saída (padrão output/avaliacao_<dataset>)')
    p.add_argument('--sem-cache', action='store_true', help='reextrai os traços mesmo se já houver cache')
    p.add_argument('--sem-figuras', action='store_true', help='não gera a figura de cada vídeo')
    _opcoes_pipeline(p)
    p.set_defaults(funcao=comando_avaliar)

    p = sub.add_parser('amplificar', help='Amplificação Euleriana de cor')
    p.add_argument('video')
    p.add_argument('--alfa', type=float, default=50.0, help='ganho (padrão 50)')
    p.add_argument('--niveis', type=int, default=4, help='níveis da pirâmide (padrão 4)')
    p.add_argument('--banda', nargs=2, type=float, metavar=('F_BAIXA', 'F_ALTA'),
                   help='faixa do filtro temporal em Hz (padrão: bpm estimado ± 15 bpm)')
    p.add_argument('--inicio', type=float, default=0.0)
    p.add_argument('--duracao', type=float, default=15.0, help='trecho processado em s (padrão 15)')
    p.add_argument('--largura', type=int, default=640, help='largura máxima do processamento (padrão 640)')
    p.add_argument('--saida')
    p.set_defaults(funcao=comando_amplificar)

    p = sub.add_parser('sintetico', help='gera vídeos sintéticos com bpm conhecido')
    p.add_argument('--saida', default='data/sintetico')
    p.add_argument('--bpms', nargs='+', type=float, default=[52, 64, 75, 88, 102, 118, 135])
    p.add_argument('--duracao', type=float, default=20.0)
    p.add_argument('--codec', default='MJPG', help='MJPG (padrão), FFV1 (sem perdas), mp4v...')
    p.add_argument('--ruido', type=float, default=2.0, help='desvio do ruído do sensor (níveis 0–255)')
    p.add_argument('--amplitude', type=float, default=0.006, help='amplitude do pulso (fração do brilho)')
    p.add_argument('--movimento', type=float, default=1.0, help='amplitude do balanço da cabeça (px)')
    p.set_defaults(funcao=comando_sintetico)
    return parser


def main(argv=None):
    args = criar_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verboso else logging.INFO,
                        format='%(message)s', stream=sys.stderr)
    try:
        args.funcao(args)
    except (FileNotFoundError, ValueError, KeyError) as erro:
        log.error('Erro: %s', erro)
        return 1
    return 0
