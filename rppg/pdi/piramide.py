"""
Pirâmides gaussiana e laplaciana (base da Amplificação Euleriana).

Pirâmide gaussiana: G₀ é a imagem; G_{k+1} = reduzir(G_k). Cada nível é uma
versão passa-baixas da anterior com metade da resolução.

Pirâmide laplaciana: L_k = G_k − expandir(G_{k+1}) guarda os detalhes que se
perdem de um nível para o outro (uma faixa de frequências espaciais), e o
último nível é o resíduo passa-baixas G_n. A imagem volta exatamente por

    G_k = L_k + expandir(G_{k+1}),   de k = n−1 até 0.
"""
from .reamostragem import expandir, reduzir


def piramide_gaussiana(imagem, niveis):
    """[G₀, G₁, ..., G_niveis]."""
    piramide = [imagem]
    for _ in range(niveis):
        piramide.append(reduzir(piramide[-1]))
    return piramide


def piramide_laplaciana(imagem, niveis):
    """[L₀, L₁, ..., L_{niveis−1}, G_niveis]."""
    gauss = piramide_gaussiana(imagem, niveis)
    laplaciana = [g - expandir(g_menor, g.shape[:2]) for g, g_menor in zip(gauss[:-1], gauss[1:])]
    return laplaciana + [gauss[-1]]


def reconstruir_laplaciana(piramide):
    """Inverte piramide_laplaciana somando os detalhes do topo para a base."""
    imagem = piramide[-1]
    for detalhe in reversed(piramide[:-1]):
        imagem = detalhe + expandir(imagem, detalhe.shape[:2])
    return imagem


def expandir_ate_base(topo, formas):
    """
    Leva o topo da pirâmide de volta à resolução original, nível a nível.

    formas: (altura, largura) de G₀, ..., G_{n−1}. Como a reconstrução é
    linear, alterar só o resíduo G_n por Δ altera a imagem reconstruída por
    expandir_ate_base(Δ): é isso que a Amplificação Euleriana de cor usa.
    """
    for forma in reversed(formas):
        topo = expandir(topo, forma)
    return topo
