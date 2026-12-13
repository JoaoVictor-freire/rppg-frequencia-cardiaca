"""
Figuras de cada etapa, no mesmo espírito do TP anterior: uma imagem por etapa
mostrando o que entrou, o que saiu e os resultados intermediários.

Usa matplotlib.figure.Figure diretamente (sem pyplot), então nenhuma janela é
aberta e não há estado global: cada função monta e grava a sua figura.
"""
import functools
from pathlib import Path

import matplotlib
import matplotlib.patches as patches
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from .avaliacao.metricas import bland_altman, correlacao_pearson, erro_absoluto_medio
from .etapas.etapa4_passa_faixa import resposta_frequencia
from .etapas.etapa5_estimativa import espectro_potencia, tamanho_fft
from .pdi import equalizar_histograma, histograma, luminancia

# Paleta: superfície, tinta de texto e séries categóricas em ordem fixa.
SUPERFICIE = '#fcfcfb'
TEXTO = '#0b0b0b'
TEXTO_SECUNDARIO = '#52514e'
GRADE = '#e4e3df'
EIXO = '#c3c2b7'
NEUTRO = '#8a8984'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
CANAIS = {'R': '#e34948', 'G': '#008300', 'B': '#2a78d6'}
MAPA_SEQUENCIAL = LinearSegmentedColormap.from_list(
    'azul', [SUPERFICIE, '#cde2fb', '#86b6ef', '#3987e5', '#256abf', '#184f95', '#0d366b'])

ESTILO = {
    'figure.facecolor': SUPERFICIE, 'axes.facecolor': SUPERFICIE, 'savefig.facecolor': SUPERFICIE,
    'text.color': TEXTO, 'axes.labelcolor': TEXTO_SECUNDARIO, 'axes.edgecolor': EIXO,
    'xtick.color': TEXTO_SECUNDARIO, 'ytick.color': TEXTO_SECUNDARIO,
    'axes.grid': True, 'grid.color': GRADE, 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.labelsize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'legend.frameon': False,
    'lines.linewidth': 1.5, 'font.size': 9, 'axes.titlelocation': 'left',
}


def _com_estilo(funcao):
    """Aplica ESTILO durante toda a função (o matplotlib lê o estilo ao criar cada elemento)."""
    @functools.wraps(funcao)
    def envoltorio(*args, **kwargs):
        with matplotlib.rc_context(ESTILO):
            return funcao(*args, **kwargs)
    return envoltorio


def _figura(largura, altura, linhas=1, colunas=1, **kwargs):
    fig = Figure(figsize=(largura, altura), layout='constrained')
    return fig, fig.subplots(linhas, colunas, squeeze=False, **kwargs)


def _salvar(fig, caminho):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=130)
    return caminho


def _legenda(ax):
    """Legenda acima do gráfico, à direita, para não cobrir os dados."""
    n = len(ax.get_legend_handles_labels()[0])
    ax.legend(loc='lower right', bbox_to_anchor=(1, 1), ncol=n, borderaxespad=0.2)


def _sem_eixos(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for lado in ax.spines.values():
        lado.set_visible(False)


# ---------------------------------------------------------------- etapa 1

def _rotular_regiao(ax, nome, caixa, rosto, cor):
    """
    Rótulo por fora da região, para os das duas bochechas não se sobreporem:
    acima das regiões da metade de cima do rosto e abaixo das outras; alinhado
    à direita na metade esquerda do rosto, à esquerda na direita e centrado no meio.
    """
    acima = caixa.y + caixa.h / 2 < rosto.y + rosto.h / 2
    deslocamento = (caixa.x + caixa.w / 2 - (rosto.x + rosto.w / 2)) / rosto.w
    if deslocamento < -0.1:
        x, ha = caixa.x + caixa.w, 'right'
    elif deslocamento > 0.1:
        x, ha = caixa.x, 'left'
    else:
        x, ha = caixa.x + caixa.w / 2, 'center'
    ax.text(x, caixa.y - 4 if acima else caixa.y + caixa.h + 4, nome, color=TEXTO, fontsize=8,
            ha=ha, va='bottom' if acima else 'top',
            bbox={'facecolor': SUPERFICIE, 'edgecolor': cor, 'boxstyle': 'round,pad=0.2'})


@_com_estilo
def figura_roi(rgb, roi, caminho):
    """Quadro com caixa e ROIs, máscara de pele, ROI final, luma antes/depois da equalização."""
    fig, ax = _figura(13, 7.5, 2, 3)

    ax[0, 0].imshow(rgb)
    c = roi.caixa
    ax[0, 0].add_patch(patches.Rectangle((c.x, c.y), c.w, c.h, fill=False, edgecolor='white', lw=1.5, ls='--'))
    for cor, (nome, caixa) in zip(SERIES, roi.regioes.items()):
        ax[0, 0].add_patch(patches.Rectangle((caixa.x, caixa.y), caixa.w, caixa.h, fill=False, edgecolor=cor, lw=2))
        _rotular_regiao(ax[0, 0], nome, caixa, c, cor)
    ax[0, 0].set_title('Haar cascade (tracejado) e regiões de interesse')

    recorte = c.recortar(rgb).astype(np.float64) / 255
    pele = roi.mascara_pele
    ax[0, 1].imshow(np.where(pele[..., np.newaxis], recorte, 0.25 * recorte + 0.75))
    ax[0, 1].set_title(f'Máscara de pele: {100 * pele.mean():.0f}% da caixa')

    final = np.full_like(recorte, 1.0)
    for nome, caixa in roi.regioes.items():
        local = (slice(caixa.y - c.y, caixa.y - c.y + caixa.h), slice(caixa.x - c.x, caixa.x - c.x + caixa.w))
        final[local][roi.mascaras[nome]] = recorte[local][roi.mascaras[nome]]
    n_pixels = sum(int(m.sum()) for m in roi.mascaras.values())
    ax[0, 2].imshow(final)
    ax[0, 2].set_title(f'ROI final: regiões ∩ pele ({n_pixels} pixels)')

    cinza = np.clip(np.round(luminancia(rgb)), 0, 255).astype(np.uint8)
    equalizada = equalizar_histograma(cinza)
    ax[1, 0].imshow(cinza, cmap='gray', vmin=0, vmax=255)
    ax[1, 0].set_title('Luma Y (sistema YIQ)')
    ax[1, 1].imshow(equalizada, cmap='gray', vmin=0, vmax=255)
    ax[1, 1].set_title('Luma equalizada (entrada do Haar)')
    for a in [*ax[0], ax[1, 0], ax[1, 1]]:
        _sem_eixos(a)

    niveis = np.arange(256)
    ax[1, 2].plot(niveis, np.cumsum(histograma(cinza)) / cinza.size, color=SERIES[0], label='original')
    ax[1, 2].plot(niveis, np.cumsum(histograma(equalizada)) / cinza.size, color=SERIES[1], label='equalizada')
    ax[1, 2].set(xlim=(0, 255), ylim=(0, 1.02), xlabel='nível de cinza l', ylabel='Σ P(l) até l',
                 title='Histograma acumulado')
    _legenda(ax[1, 2])
    fig.suptitle('Etapa 1 — detecção do rosto e regiões de interesse', fontweight='bold')
    return _salvar(fig, caminho)


# ---------------------------------------------------------------- etapa 2

@_com_estilo
def figura_extracao(resultado, caminho):
    """Médias R, G e B da ROI ao longo do tempo (uma linha por canal)."""
    t, rgb = resultado.tempos, resultado.rgb
    fig, ax = _figura(11, 6.5, 3, 1, sharex=True)
    for i, canal in enumerate('RGB'):
        ax[i, 0].plot(t, rgb[:, i], color=CANAIS[canal], lw=1)
        ax[i, 0].set_ylabel(f'média {canal} (0–255)')
    ax[0, 0].set_title(f'Média espacial dos pixels de pele ({resultado.regiao}), reamostrada a {resultado.fs:.1f} Hz')
    ax[-1, 0].set_xlabel('tempo (s)')
    ax[-1, 0].set_xlim(t[0], t[-1])
    fig.suptitle('Etapa 2 — extração do sinal (série temporal por canal)', fontweight='bold')
    return _salvar(fig, caminho)


# ---------------------------------------------------------------- etapa 3

@_com_estilo
def figura_preprocessamento(resultado, caminho):
    p = resultado.preprocessado
    fig, ax = _figura(11, 5.5, 2, 1, sharex=True)
    ax[0, 0].plot(p.tempos, 100 * p.relativo, color=SERIES[0], lw=1, label='sinal relativo (x/μ − 1)')
    ax[0, 0].plot(p.tempos, 100 * p.tendencia, color=SERIES[1], lw=2, label='tendência estimada')
    ax[0, 0].set(ylabel='variação (%)', title=f'Sinal {resultado.metodo} e tendência lenta')
    _legenda(ax[0, 0])
    ax[1, 0].plot(p.tempos, p.normalizado, color=SERIES[0], lw=1)
    ax[1, 0].set(xlabel='tempo (s)', ylabel='z-score', title='Sem tendência e normalizado (média 0, desvio 1)',
                 xlim=(p.tempos[0], p.tempos[-1]))
    fig.suptitle('Etapa 3 — remoção de tendência e normalização', fontweight='bold')
    return _salvar(fig, caminho)


# ---------------------------------------------------------------- etapa 4

@_com_estilo
def figura_passa_faixa(resultado, config_filtro, caminho):
    p, fs = resultado.preprocessado, resultado.fs
    n_fft = tamanho_fft(len(p.normalizado), fs, 0.5)
    freqs, antes = espectro_potencia(p.normalizado, fs, n_fft)
    _, depois = espectro_potencia(resultado.filtrado, fs, n_fft)
    visivel = freqs <= min(fs / 2, 8)

    fig, ax = _figura(11, 8, 3, 1)
    for cor, tipo in zip(SERIES, ('butterworth', 'ideal')):
        h = resposta_frequencia(freqs[visivel], config_filtro.f_baixa, config_filtro.f_alta, tipo, config_filtro.ordem)
        ax[0, 0].plot(freqs[visivel], h, color=cor, label=tipo + (' (usado)' if tipo == config_filtro.tipo else ''))
    ax[0, 0].axhline(1 / np.sqrt(2), color=NEUTRO, lw=0.8, ls=':')
    ax[0, 0].text(freqs[visivel][-1], 1 / np.sqrt(2), ' 1/√2', color=TEXTO_SECUNDARIO, fontsize=8, va='center')
    ax[0, 0].set(ylabel='|H(f)|', title=f'Função de transferência ({config_filtro.f_baixa}–{config_filtro.f_alta} Hz)')
    _legenda(ax[0, 0])

    escala = antes[visivel].max()
    ax[1, 0].semilogy(freqs[visivel], antes[visivel] / escala, color=NEUTRO, lw=1, label='antes do filtro')
    ax[1, 0].semilogy(freqs[visivel], np.maximum(depois[visivel] / escala, 1e-8), color=SERIES[0], label='depois do filtro')
    ax[1, 0].set(xlabel='frequência (Hz)', ylabel='potência relativa', title='Espectro do sinal inteiro',
                 ylim=(1e-6, 2))
    _legenda(ax[1, 0])
    for a in ax[:2, 0]:
        a.set_xlim(0, freqs[visivel][-1])

    trecho = p.tempos <= p.tempos[0] + 10
    ax[2, 0].plot(p.tempos[trecho], p.normalizado[trecho], color=NEUTRO, lw=1, label='antes')
    ax[2, 0].plot(p.tempos[trecho], resultado.filtrado[trecho], color=SERIES[0], label='depois')
    ax[2, 0].set(xlabel='tempo (s)', ylabel='z-score', title='Primeiros 10 s no tempo',
                 xlim=(p.tempos[0], p.tempos[trecho][-1]))
    _legenda(ax[2, 0])
    fig.suptitle('Etapa 4 — filtro passa-faixa no domínio da frequência', fontweight='bold')
    return _salvar(fig, caminho)


# ---------------------------------------------------------------- etapa 5

@_com_estilo
def figura_estimativa(resultado, caminho, referencia=None):
    e = resultado.estimativa
    faixa = (e.freqs >= 0.6) & (e.freqs <= 4.2)
    bpm_eixo = 60 * e.freqs[faixa]
    t = resultado.tempos_janelas

    fig, ax = _figura(11, 9, 3, 1)
    passo = np.median(np.diff(t)) if len(t) > 1 else e.janela_s
    ax[0, 0].imshow(e.espectros[:, faixa].T, origin='lower', aspect='auto', cmap=MAPA_SEQUENCIAL,
                    extent=(t[0] - passo / 2, t[-1] + passo / 2, bpm_eixo[0], bpm_eixo[-1]))
    ax[0, 0].plot(t, e.bpm_janelas, color=SERIES[1], lw=1.5, label='pico de cada janela')
    ax[0, 0].grid(False)
    ax[0, 0].set(ylabel='bpm', title=f'Espectrograma: janelas de {e.janela_s:g} s a cada {e.passo_s:g} s')
    _legenda(ax[0, 0])

    ax[1, 0].plot(t, e.bpm_janelas, 'o', color=NEUTRO, ms=3, label='pico da janela')
    ax[1, 0].plot(t, e.bpm_suavizado, color=SERIES[0], lw=2, label='estimativa (mediana móvel)')
    if referencia is not None:
        ax[1, 0].plot(t, referencia.por_janelas(t, e.janela_s), color=SERIES[1], lw=2, label='referência')
    ax[1, 0].set(xlabel='tempo (s)', ylabel='bpm', title='Frequência cardíaca ao longo do vídeo')
    _legenda(ax[1, 0])
    if len(t) > 1:
        ax[1, 0].set_xlim(t[0], t[-1])

    ax[2, 0].plot(bpm_eixo, e.espectro_medio[faixa] / e.espectro_medio[faixa].max(), color=SERIES[0])
    ax[2, 0].axvline(e.bpm, color=NEUTRO, lw=0.8, ls='--')
    ax[2, 0].annotate(f'{e.bpm:.1f} bpm (SNR {e.snr:.1f} dB)', (e.bpm, 1), xytext=(6, -4),
                      textcoords='offset points', va='top', color=TEXTO, fontsize=9)
    ax[2, 0].set(xlabel='bpm', ylabel='potência relativa', title='Espectro médio das janelas (Welch)',
                 xlim=(bpm_eixo[0], bpm_eixo[-1]))
    fig.suptitle('Etapa 5 — FFT em janelas deslizantes e pico dominante', fontweight='bold')
    return _salvar(fig, caminho)


@_com_estilo
def figura_regioes(resultados, caminho):
    """SNR do espectro médio de cada região (barras horizontais, valor rotulado)."""
    nomes = list(resultados)
    snr = [resultados[n].estimativa.snr for n in nomes]
    fig, ax = _figura(7, 0.6 * len(nomes) + 1.2)
    a = ax[0, 0]
    y = np.arange(len(nomes))
    a.set_axisbelow(True)
    a.barh(y, snr, height=0.6, color=SERIES[0])
    for yi, n, s in zip(y, nomes, snr):
        a.text(s, yi, f'  {s:.1f} dB · {resultados[n].bpm:.1f} bpm', va='center',
               ha='left' if s >= 0 else 'right', color=TEXTO, fontsize=8)
    a.axvline(0, color=EIXO, lw=0.8)
    a.set_yticks(y, nomes)
    a.invert_yaxis()
    a.grid(axis='y', visible=False)
    a.set(xlabel='SNR (dB)', title='Qualidade do sinal por região de interesse')
    a.margins(x=0.35)
    return _salvar(fig, caminho)


# ---------------------------------------------------------------- avaliação

@_com_estilo
def figura_bland_altman(estimado, referencia, caminho, titulo='Bland-Altman'):
    ba = bland_altman(estimado, referencia)
    fig, ax = _figura(7, 5)
    a = ax[0, 0]
    a.plot(ba.medias, ba.diferencas, 'o', color=SERIES[0], ms=5, alpha=0.8,
           markeredgecolor=SUPERFICIE, markeredgewidth=1)
    for valor, rotulo, estilo in ((ba.vies, f'viés {ba.vies:+.2f}', '-'),
                                 (ba.limite_superior, f'+1,96 DP {ba.limite_superior:+.2f}', '--'),
                                 (ba.limite_inferior, f'−1,96 DP {ba.limite_inferior:+.2f}', '--')):
        a.axhline(valor, color=NEUTRO, lw=1, ls=estilo)
        a.text(1.0, valor, f' {rotulo}', transform=a.get_yaxis_transform(), va='center',
               color=TEXTO_SECUNDARIO, fontsize=8)
    a.set(xlabel='média (estimado + referência)/2 (bpm)', ylabel='estimado − referência (bpm)',
          title=f'{titulo} (n = {len(ba.diferencas)})')
    return _salvar(fig, caminho)


@_com_estilo
def figura_dispersao(estimado, referencia, caminho, titulo='Estimado × referência'):
    estimado, referencia = np.asarray(estimado), np.asarray(referencia)
    fig, ax = _figura(5.5, 5.5)
    a = ax[0, 0]
    limites = (min(estimado.min(), referencia.min()) - 5, max(estimado.max(), referencia.max()) + 5)
    a.plot(limites, limites, color=NEUTRO, lw=1, ls='--')
    a.text(limites[1], limites[1], 'y = x ', ha='right', va='bottom', color=TEXTO_SECUNDARIO, fontsize=8)
    a.plot(referencia, estimado, 'o', color=SERIES[0], ms=5, alpha=0.8,
           markeredgecolor=SUPERFICIE, markeredgewidth=1)
    r = correlacao_pearson(estimado, referencia)
    a.set(xlim=limites, ylim=limites, aspect='equal', xlabel='referência (bpm)', ylabel='estimado (bpm)',
          title=f'{titulo}\nMAE = {erro_absoluto_medio(estimado, referencia):.2f} bpm · Pearson r = {r:.3f}')
    return _salvar(fig, caminho)


# ---------------------------------------------------------------- EVM

@_com_estilo
def figura_evm(resultado, caminho):
    """Variação do verde na testa antes e depois da amplificação (eixos próprios: escalas diferentes)."""
    fig, ax = _figura(11, 5, 2, 1, sharex=True)
    for a, serie, titulo in ((ax[0, 0], resultado.verde_original, 'Vídeo original'),
                             (ax[1, 0], resultado.verde_amplificado, 'Vídeo amplificado')):
        a.plot(resultado.tempos, 100 * (serie / serie.mean() - 1), color=CANAIS['G'], lw=1)
        a.set(ylabel='variação do verde (%)', title=titulo)
    ax[1, 0].set(xlabel='tempo (s)', xlim=(resultado.tempos[0], resultado.tempos[-1]))
    f0, f1 = resultado.banda_hz
    fig.suptitle(f'Amplificação Euleriana — faixa {f0:.2f}–{f1:.2f} Hz ({60 * f0:.0f}–{60 * f1:.0f} bpm)',
                 fontweight='bold')
    return _salvar(fig, caminho)
