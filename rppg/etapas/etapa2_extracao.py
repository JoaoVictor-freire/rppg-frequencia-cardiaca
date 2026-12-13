"""
Etapa 2 — Extração do sinal.

Em cada quadro calcula-se a média de R, G e B sobre os pixels de pele de cada
região. Somar milhares de pixels é uma média de imagens: o ruído de cada pixel
é independente e cai com a raiz do número de pixels, enquanto a variação de
cor causada pelo sangue é a mesma em toda a região e permanece.

O canal verde é o sinal principal (a hemoglobina absorve mais no verde). O
método POS (Wang et al., 2017) combina os três canais e fica como alternativa
para comparação.

As médias são reamostradas numa grade de tempo uniforme por interpolação
linear (a mesma ideia do `reamostrar_sinal` do TP anterior), o que também
preenche quadros em que o rosto não foi encontrado.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import REGIAO_TODAS


@dataclass
class TracosRGB:
    """Médias RGB por quadro e por região: a série temporal bruta."""
    tempos: np.ndarray                             # (T,) segundos
    fps: float
    medias: dict = field(default_factory=dict)     # região → (T, 3), NaN se não houve ROI
    pixels: dict = field(default_factory=dict)     # região → (T,) pixels de pele usados
    nome: str = ''

    @property
    def regioes(self):
        return list(self.medias)

    def cobertura(self, regiao=REGIAO_TODAS):
        """Fração dos quadros em que a região teve pixels de pele."""
        return float(np.isfinite(self.medias[regiao][:, 0]).mean())

    def salvar(self, caminho):
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        arrays = {'tempos': self.tempos, 'fps': self.fps, 'nome': self.nome}
        arrays |= {f'medias__{r}': v for r, v in self.medias.items()}
        arrays |= {f'pixels__{r}': v for r, v in self.pixels.items()}
        np.savez_compressed(caminho, **arrays)

    @classmethod
    def carregar(cls, caminho):
        with np.load(caminho) as dados:
            medias = {k.split('__', 1)[1]: dados[k] for k in dados.files if k.startswith('medias__')}
            pixels = {k.split('__', 1)[1]: dados[k] for k in dados.files if k.startswith('pixels__')}
            return cls(dados['tempos'], float(dados['fps']), medias, pixels, str(dados['nome']))


def extrair_tracos(fonte, extrator, observador=None):
    """
    Percorre a fonte de vídeo e devolve as médias RGB de cada região.

    observador(quadro, roi), se dado, é chamado a cada quadro (progresso,
    captura de um quadro para as figuras etc.).
    """
    nomes = list(extrator.regioes)
    tempos, somas, contagens = [], [], []      # por quadro: (regiões, 3) e (regiões,)

    for quadro in fonte:
        roi = extrator.processar(quadro.rgb)
        if observador is not None:
            observador(quadro, roi)
        soma, n = np.zeros((len(nomes), 3)), np.zeros(len(nomes))
        if roi is not None:
            for k, nome in enumerate(nomes):
                pixels = roi.regioes[nome].recortar(quadro.rgb)[roi.mascaras[nome]]
                soma[k], n[k] = pixels.sum(axis=0), len(pixels)
        tempos.append(quadro.tempo)
        somas.append(soma)
        contagens.append(n)

    if not tempos:
        raise ValueError(f'A fonte {fonte.nome!r} não tem quadros')

    # 'todas' soma os pixels de todas as regiões (média ponderada pelo tamanho de cada uma)
    somas, contagens = np.array(somas), np.array(contagens)
    somas = np.concatenate([somas, somas.sum(axis=1, keepdims=True)], axis=1)
    contagens = np.concatenate([contagens, contagens.sum(axis=1, keepdims=True)], axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        medias = somas / contagens[..., np.newaxis]   # NaN onde não houve pixels
    nomes.append(REGIAO_TODAS)
    return TracosRGB(np.array(tempos), fonte.fps,
                     {nome: medias[:, k] for k, nome in enumerate(nomes)},
                     {nome: contagens[:, k].astype(np.int64) for k, nome in enumerate(nomes)},
                     fonte.nome)


def reamostrar_uniforme(tempos, valores, fs):
    """
    Interpola linearmente as amostras válidas numa grade de passo 1/fs.

    valores: (T,) ou (T, C). A grade vai da primeira à última amostra válida;
    lacunas (NaN) e instantes irregulares são preenchidos por interpolação.
    """
    valores = np.asarray(valores, dtype=np.float64)
    matriz = valores.reshape(len(valores), -1)
    validas = np.all(np.isfinite(matriz), axis=1)
    if validas.sum() < 2:
        raise ValueError('Menos de duas amostras válidas: o rosto não foi encontrado no vídeo')

    t_validos = tempos[validas]
    n = int(np.floor((t_validos[-1] - t_validos[0]) * fs + 1e-9)) + 1
    t_uniforme = t_validos[0] + np.arange(n) / fs
    colunas = [np.interp(t_uniforme, t_validos, matriz[validas, c]) for c in range(matriz.shape[1])]
    return t_uniforme, np.stack(colunas, axis=1).reshape((n,) + valores.shape[1:])


def metodo_pos(rgb, fs, janela_s=1.6):
    """
    Plane-Orthogonal-to-Skin (Wang et al., 2017).

    Em janelas de 1,6 s, normaliza cada canal pela média (variação relativa),
    projeta no plano ortogonal ao tom de pele e soma as duas projeções com
    pesos que cancelam a componente comum (movimento, luz). As janelas são
    sobrepostas e somadas (overlap-add).
    """
    l = int(np.ceil(janela_s * fs))
    n = len(rgb)
    if n < l:
        raise ValueError('Sinal mais curto que a janela do POS')
    janelas = np.lib.stride_tricks.sliding_window_view(rgb, l, axis=0)   # (n−l+1, 3, l)
    cn = janelas / janelas.mean(axis=2, keepdims=True)
    s1 = cn[:, 1] - cn[:, 2]
    s2 = -2 * cn[:, 0] + cn[:, 1] + cn[:, 2]
    alfa = s1.std(axis=1, keepdims=True) / np.maximum(s2.std(axis=1, keepdims=True), 1e-12)
    h = s1 + alfa * s2
    h -= h.mean(axis=1, keepdims=True)

    saida = np.zeros(n)
    for k in range(l):
        saida[k:k + len(h)] += h[:, k]
    return saida


def combinar_canais(rgb, fs, metodo='verde'):
    """Série 1D a partir das médias (T, 3): canal verde ou POS."""
    if metodo == 'verde':
        return rgb[:, 1].copy()
    if metodo == 'pos':
        return metodo_pos(rgb, fs)
    raise ValueError(f'Método desconhecido: {metodo!r}')
