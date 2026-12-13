"""Blocos de PDI conferidos com os exemplos numéricos dos slides."""
import numpy as np
import pytest

from rppg.pdi import (amostrar_bilinear, equalizar_histograma, expandir_ate_base, filtro_gaussiano,
                      filtro_mediana, filtro_mediana_1d, piramide_gaussiana, piramide_laplaciana,
                      reconstruir_laplaciana, reduzir, rgb_para_yiq, yiq_para_rgb)
from rppg.pdi.histograma import transformacao_equalizacao


@pytest.mark.parametrize('rgb, yiq', [
    ((25, 25, 25), (25, 0, 0)),
    ((100, 0, 0), (29.9, 59.6, 21.1)),
    ((0, 100, 0), (58.7, -27.4, -52.3)),
    ((100, 50, 25), (62.1, 37.85, 2.75)),
])
def test_rgb_para_yiq_exemplos_dos_slides(rgb, yiq):
    np.testing.assert_allclose(rgb_para_yiq(np.array(rgb, dtype=float)), yiq, atol=0.01)


def test_yiq_ida_e_volta():
    rgb = np.random.default_rng(0).uniform(0, 1, (8, 8, 3))
    np.testing.assert_allclose(yiq_para_rgb(rgb_para_yiq(rgb)), rgb, atol=5e-3)


def test_equalizacao_exemplo_dos_slides():
    """Imagem 64×64, L = 8: os níveis 0..7 vão para 1, 3, 5, 6, 6, 7, 7, 7."""
    n_l = np.array([790, 1023, 850, 656, 329, 245, 122, 81])
    np.testing.assert_array_equal(transformacao_equalizacao(n_l), [1, 3, 5, 6, 6, 7, 7, 7])
    imagem = np.repeat(np.arange(8), n_l).reshape(64, 64)
    np.testing.assert_array_equal(np.bincount(equalizar_histograma(imagem, L=8).ravel(), minlength=8),
                                  [0, 790, 0, 1023, 0, 850, 985, 448])


def test_mediana_exemplo_dos_slides():
    f = np.array([[16, 20, 10], [4, 4, 4], [2, 8, 5]], dtype=float)
    g = filtro_mediana(f, 3, extensao='zeros')
    assert g[1, 1] == 5      # 2, 4, 4, 4, [5], 8, 10, 16, 20
    assert g[0, 0] == 0      # cinco zeros da extensão na vizinhança


def test_mediana_binaria_igual_a_generica():
    mascara = np.random.default_rng(1).uniform(size=(30, 40)) > 0.4
    rapida = filtro_mediana(mascara, 5, extensao='replicar')
    generica = filtro_mediana(mascara.astype(float), 5, extensao='replicar') > 0.5
    np.testing.assert_array_equal(rapida, generica)


def test_mediana_1d_remove_impulso():
    sinal = np.full(20, 70.0)
    sinal[7] = 140
    np.testing.assert_array_equal(filtro_mediana_1d(sinal, 5), np.full(20, 70.0))


def test_bilinear_exemplo_dos_slides():
    """f(10.5, 15.2) = 21 com f(10,15)=10, f(10,16)=20, f(11,15)=30, f(11,16)=30."""
    f = np.zeros((12, 17))
    f[10, 15], f[10, 16], f[11, 15], f[11, 16] = 10, 20, 30, 30
    assert amostrar_bilinear(f, np.array(10.5), np.array(15.2)) == pytest.approx(21)


def test_gaussiano_preserva_imagem_constante():
    np.testing.assert_allclose(filtro_gaussiano(np.full((9, 11), 7.0)), 7.0)


def test_reduzir_evita_aliasing():
    """Tabuleiro de 1 pixel: decimar direto dá uma imagem lisa errada; com gaussiano, cinza médio."""
    tabuleiro = (np.indices((32, 32)).sum(axis=0) % 2).astype(float)
    assert np.all(tabuleiro[::2, ::2] == 0)                  # aliasing: o padrão vira "preto"
    np.testing.assert_allclose(reduzir(tabuleiro)[2:-2, 2:-2], 0.5, atol=0.05)


@pytest.mark.parametrize('forma', [(64, 48), (61, 47, 3)])
def test_piramide_laplaciana_reconstroi(forma):
    imagem = np.random.default_rng(2).uniform(size=forma)
    piramide = piramide_laplaciana(imagem, 3)
    assert len(piramide) == 4
    np.testing.assert_allclose(reconstruir_laplaciana(piramide), imagem, atol=1e-10)


def test_alterar_topo_equivale_a_expandir():
    """Base da Amplificação Euleriana: reconstruir com G_n + Δ = imagem + expandir_ate_base(Δ)."""
    imagem = np.random.default_rng(3).uniform(size=(40, 36))
    piramide = piramide_laplaciana(imagem, 2)
    delta = np.random.default_rng(4).normal(size=piramide[-1].shape)
    alterada = piramide[:-1] + [piramide[-1] + delta]
    formas = [g.shape for g in piramide_gaussiana(imagem, 2)[:-1]]
    np.testing.assert_allclose(reconstruir_laplaciana(alterada), imagem + expandir_ate_base(delta, formas),
                               atol=1e-10)
