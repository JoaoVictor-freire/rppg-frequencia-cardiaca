"""A correlação vetorizada deve dar exatamente o mesmo que a do TP, o scipy e o OpenCV."""
import cv2
import numpy as np
import pytest
from scipy.signal import correlate2d

from rppg.pdi import Correlation


def correlacao_tp(img, mask):
    """Algoritmo original do TP (correlate_func): laço duplo sobre os pixels, extensão por zeros."""
    m, n = mask.shape
    top, left = (m - 1) // 2, (n - 1) // 2
    h, w = img.shape
    padded = np.zeros((h + m - 1, w + n - 1))
    padded[top:top + h, left:left + w] = img
    output = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            output[i, j] = np.sum(padded[i:i + m, j:j + n] * mask)
    return output


@pytest.fixture
def imagem():
    return np.random.default_rng(0).uniform(0, 255, (23, 31))


@pytest.mark.parametrize('forma', [(3, 3), (5, 5), (4, 2), (1, 7)])
def test_igual_ao_tp(imagem, forma):
    mascara = np.random.default_rng(1).normal(size=forma)
    np.testing.assert_allclose(Correlation('zeros').apply(imagem, mascara), correlacao_tp(imagem, mascara))


@pytest.mark.parametrize('nome', ['mean', 'gauss', 'sobel_x', 'sobel_y'])
def test_igual_ao_scipy(imagem, nome):
    corr = Correlation('zeros')
    esperado = correlate2d(imagem, corr.load(nome), mode='same', boundary='fill', fillvalue=0)
    np.testing.assert_allclose(corr.apply(imagem, nome), esperado, atol=1e-9)


def test_sem_extensao_igual_ao_valid(imagem):
    mascara = Correlation.load('sobel_x')
    np.testing.assert_allclose(Correlation('nenhuma').apply(imagem, mascara),
                               correlate2d(imagem, mascara, mode='valid'))


@pytest.mark.parametrize('nome', ['gauss', 'sobel_y'])
def test_replicar_igual_ao_opencv(imagem, nome):
    corr = Correlation('replicar')
    esperado = cv2.filter2D(imagem, cv2.CV_64F, corr.load(nome), borderType=cv2.BORDER_REPLICATE)
    np.testing.assert_allclose(corr.apply(imagem, nome), esperado, atol=1e-9)


def test_imagem_colorida_canal_a_canal():
    rgb = np.random.default_rng(2).uniform(size=(10, 12, 3))
    corr = Correlation('replicar')
    saida = corr.apply(rgb, 'gauss')
    for c in range(3):
        np.testing.assert_allclose(saida[..., c], corr.apply(rgb[..., c], 'gauss'))


def test_exemplo_dos_slides_sem_extensao():
    """s ∘ h com s = (4,1,3,8,...) e h = (3,7,5), sem extensão por zeros."""
    s = np.array([[4, 1, 3, 8, 4, 0, 3, 8, 0, 7, 7, 7, 1, 2]])
    h = np.array([[3, 7, 5]])
    np.testing.assert_array_equal(Correlation('nenhuma').apply(s, h)[0],
                                  [34, 64, 85, 52, 27, 61, 65, 59, 84, 105, 75, 38])


def test_exemplo_dos_slides_com_zeros():
    """Correlação com h = (1, 0, −1) detecta o degrau de 1 para 100."""
    s = np.array([[1, 1, 1, 1, 100, 100, 100, 100]])
    np.testing.assert_array_equal(Correlation('zeros').apply(s, np.array([[1, 0, -1]]))[0],
                                  [-1, 0, 0, -99, -99, 0, 0, 100])


def test_erros():
    with pytest.raises(ValueError):
        Correlation('espelhar')
    with pytest.raises(KeyError):
        Correlation.load('inexistente')
    with pytest.raises(ValueError):
        Correlation('nenhuma').apply(np.ones((2, 2)), np.ones((3, 3)))
