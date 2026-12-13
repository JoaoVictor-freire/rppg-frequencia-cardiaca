"""Métricas e leitores de dataset (com estruturas de pasta falsas, no formato de cada dataset)."""
import json

import cv2
import numpy as np
import pytest

from rppg.avaliacao.datasets import Referencia, carregar_dataset, ler_referencia_csv
from rppg.avaliacao.metricas import (bland_altman, correlacao_pearson, erro_absoluto_medio,
                                     raiz_erro_quadratico_medio, resumir)


# ---------------------------------------------------------------- métricas

def test_pearson_exemplo_dos_slides():
    """(4, 1, 3) contra a máscara (3, 7, 5): r = −6/6,11 = −0,98."""
    assert correlacao_pearson([4, 1, 3], [3, 7, 5]) == pytest.approx(-0.98, abs=0.005)


def test_pearson_igual_ao_numpy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=50), rng.normal(size=50)
    assert correlacao_pearson(a, b) == pytest.approx(np.corrcoef(a, b)[0, 1])
    assert correlacao_pearson(a, 3 * a + 2) == pytest.approx(1)


def test_pearson_constante_e_indefinido():
    assert np.isnan(correlacao_pearson([1, 1, 1], [1, 2, 3]))


def test_mae_rmse_bland_altman():
    est, ref = np.array([70, 82, 95, 60.0]), np.array([72, 80, 95, 64.0])
    assert erro_absoluto_medio(est, ref) == pytest.approx(2.0)
    assert raiz_erro_quadratico_medio(est, ref) == pytest.approx(np.sqrt(6))
    ba = bland_altman(est, ref)
    assert ba.vies == pytest.approx(-1.0)
    assert ba.limite_superior - ba.vies == pytest.approx(1.96 * np.std([-2, 2, 0, -4], ddof=1))
    m = resumir(est, ref)
    assert m['n'] == 4 and m['fracao_erro_ate_5bpm'] == 1.0


def test_tamanhos_diferentes():
    with pytest.raises(ValueError):
        erro_absoluto_medio([1, 2], [1, 2, 3])


# ---------------------------------------------------------------- referência

def test_referencia_descarta_leituras_invalidas_e_interpola():
    ref = Referencia([0, 1, 2, 3], [0, 70, 80, 300])      # 0 e 300: falhas do oxímetro
    np.testing.assert_array_equal(ref.bpm, [70, 80])
    assert ref.media(1.4, 1.6) == pytest.approx(75)       # sem leitura no intervalo: interpola
    np.testing.assert_allclose(ref.por_janelas([1, 2], 0.5), [70, 80])


# ---------------------------------------------------------------- leitores

def _video_falso(caminho, n=10):
    escritor = cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*'MJPG'), 30, (32, 24))
    for _ in range(n):
        escritor.write(np.full((24, 32, 3), 128, np.uint8))
    escritor.release()


def test_ubfc_dataset2(tmp_path):
    pasta = tmp_path / 'DATASET_2' / 'subject1'
    pasta.mkdir(parents=True)
    _video_falso(pasta / 'vid.avi')
    (pasta / 'ground_truth.txt').write_text('0.1 0.2 0.3\n 7.0e+01   7.2e+01  7.4e+01\n0 0.5 1.0\n')
    [g] = carregar_dataset('ubfc', tmp_path)
    assert g.nome == 'subject1'
    np.testing.assert_allclose(g.referencia.bpm, [70, 72, 74])
    assert sum(1 for _ in g.abrir()) == 10


def test_ubfc_dataset1(tmp_path):
    pasta = tmp_path / 'DATASET_1' / '5-gt'
    pasta.mkdir(parents=True)
    _video_falso(pasta / 'vid.avi')
    (pasta / 'gtdump.xmp').write_text('0,75,98,512\n500,77,98,530\n')
    [g] = carregar_dataset('ubfc', tmp_path)
    np.testing.assert_allclose(g.referencia.tempos, [0, 0.5])
    np.testing.assert_allclose(g.referencia.bpm, [75, 77])


def test_pure(tmp_path):
    sessao = tmp_path / '01-01'
    (sessao / '01-01').mkdir(parents=True)
    t0 = 1_392_643_993_642_815_000
    for k in range(4):
        cv2.imwrite(str(sessao / '01-01' / f'Image{t0 + k * 33_333_333}.png'), np.zeros((8, 8, 3), np.uint8))
    pacotes = [{'Timestamp': t0 + k * 16_666_666, 'Value': {'pulseRate': 60 + k, 'waveform': 0}} for k in range(8)]
    (sessao / '01-01.json').write_text(json.dumps({'/FullPackage': pacotes, '/Image': []}))
    [g] = carregar_dataset('pure', tmp_path)
    fonte = g.abrir()
    assert fonte.fps == pytest.approx(30, abs=0.01)
    assert [q.tempo for q in fonte] == pytest.approx([0, 1 / 30, 2 / 30, 3 / 30], abs=1e-6)
    assert g.referencia.bpm[0] == 60


def test_proprio(tmp_path):
    pasta = tmp_path / 'voluntario_a'
    pasta.mkdir()
    _video_falso(pasta / 'gravacao.avi')
    (pasta / 'referencia.csv').write_text('tempo_s,bpm\n0,71\n')
    [g] = carregar_dataset('proprio', tmp_path)
    assert g.referencia.media() == 71


def test_csv_sem_coluna_bpm(tmp_path):
    (tmp_path / 'ref.csv').write_text('tempo,fc\n0,70\n')
    with pytest.raises(ValueError, match='bpm'):
        ler_referencia_csv(tmp_path / 'ref.csv')


def test_pasta_sem_gravacoes(tmp_path):
    with pytest.raises(FileNotFoundError):
        carregar_dataset('proprio', tmp_path)
