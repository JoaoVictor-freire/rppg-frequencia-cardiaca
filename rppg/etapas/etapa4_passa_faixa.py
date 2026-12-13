"""
Etapa 4 — Filtro passa-faixa de 0,7 a 4 Hz (≈ 42 a 240 bpm).

O filtro é aplicado no domínio da frequência, como nos slides: calcula-se a
DFT do sinal, multiplica-se ponto a ponto pela função de transferência H(f) e
volta-se ao tempo pela DFT inversa (teorema da convolução: isso equivale a
convoluir com a resposta ao impulso do filtro).

  - 'ideal': H = 1 dentro da faixa e 0 fora. Corte abrupto, mas com
    oscilações (ringing) no tempo;
  - 'butterworth': corte suave, |H(f_c)| = 1/√2 nas duas frequências de corte
        H(f) = 1/√(1 + (f_b/f)^{2n}) · 1/√(1 + (f/f_a)^{2n}).

Como H é real, não há distorção de fase: picos do pulso não se deslocam.
A DFT supõe o sinal periódico, então o fim encostaria no começo e criaria um
degrau. Para evitar isso o sinal é estendido por espelhamento antes da DFT.
"""
import numpy as np


def verificar_nyquist(fs, f_alta):
    """Teorema de Shannon-Nyquist: só há informação até fs/2."""
    if f_alta >= fs / 2:
        raise ValueError(f'Com {fs:.1f} quadros/s a maior frequência representável é {fs / 2:.2f} Hz; '
                         f'o passa-faixa até {f_alta} Hz exige fs > {2 * f_alta} Hz')


def resposta_frequencia(freqs, f_baixa, f_alta, tipo='butterworth', ordem=4):
    """Função de transferência H(f) do passa-faixa (real e não negativa)."""
    f = np.abs(np.asarray(freqs, dtype=np.float64))
    if tipo == 'ideal':
        return ((f >= f_baixa) & (f <= f_alta)).astype(np.float64)
    if tipo == 'butterworth':
        with np.errstate(divide='ignore'):
            passa_altas = 1 / np.sqrt(1 + (f_baixa / f) ** (2 * ordem))
        passa_baixas = 1 / np.sqrt(1 + (f / f_alta) ** (2 * ordem))
        return passa_altas * passa_baixas
    raise ValueError(f'Tipo de filtro desconhecido: {tipo!r}')


def filtrar_passa_faixa(x, fs, f_baixa=0.7, f_alta=4.0, tipo='butterworth', ordem=4):
    """Filtra x (amostrado a fs Hz) por DFT → ×H(f) → DFT inversa."""
    verificar_nyquist(fs, f_alta)
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    margem = n - 1
    estendido = np.pad(x, margem, mode='reflect')

    espectro = np.fft.rfft(estendido)
    freqs = np.fft.rfftfreq(len(estendido), d=1 / fs)
    filtrado = np.fft.irfft(espectro * resposta_frequencia(freqs, f_baixa, f_alta, tipo, ordem),
                            n=len(estendido))
    return filtrado[margem:margem + n]


def filtrar(x, fs, config):
    """filtrar_passa_faixa com os parâmetros de ConfigFiltro."""
    return filtrar_passa_faixa(x, fs, config.f_baixa, config.f_alta, config.tipo, config.ordem)
