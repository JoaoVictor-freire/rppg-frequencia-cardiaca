# rPPG: frequência cardíaca por vídeo

Projeto final de **Processamento Digital de Imagens** (UFPB, 2026.2), tema 2.

A frequência cardíaca costuma ser medida com contato: oxímetro, cinta no peito ou smartwatch. A **fotopletismografia remota (rPPG)** estima o pulso sem tocar na pessoa, a partir das pequenas variações de cor da pele que o sangue causa a cada batimento e que uma câmera comum consegue captar. Isso é útil em telemedicina, no monitoramento de neonatos e na triagem remota.

- **Entrada:** vídeo do rosto, ou do dedo sobre a câmera com a lanterna do celular acesa.
- **Saída:** frequência cardíaca em **bpm**, a série de bpm ao longo do vídeo e uma figura por etapa do pipeline.
- **Opcional:** vídeo com o pulso amplificado (**Amplificação Euleriana**), em que a variação de cor fica visível a olho nu.
- **Avaliação:** MAE, RMSE, correlação de Pearson e gráfico de Bland-Altman contra um oxímetro ou smartwatch (UBFC-rPPG, PURE ou gravações próprias).

> **Sobre os números deste README:** as figuras e tabelas vêm de **vídeos sintéticos** com bpm conhecido, gerados pelo próprio projeto para conferir a implementação. Eles **não** medem o desempenho em pessoas reais; para isso use os datasets ou gravações descritos em [data/README.md](data/README.md).

---

## Visão geral

```
vídeo (rosto ou dedo)
  │  quadro a quadro
  ▼
Etapa 1  ROI            luma Y (YIQ) ─► redução com anti-aliasing ─► equalização de histograma ─► Haar cascade
                        caixa suavizada ─► testa + bochechas ─► pele: limiar em (I, Q) + luma ─► filtro mediana
Etapa 2  extração       média de R, G, B nos pixels de pele ─► reamostragem uniforme ─► canal verde (ou POS)
  │                                                               └─► cache em disco (tracos.npz)
  ▼  sobre a série temporal
Etapa 3  pré-process.   x/μ − 1 ─► tendência (média móvel 2×) subtraída ─► z-score
Etapa 4  passa-faixa    DFT ─► × H(f) Butterworth 0,7–4 Hz ─► DFT inversa
Etapa 5  estimativa     janelas de 10 s a cada 1 s ─► Hann ─► zero-padding ─► FFT ─► pico ─► bpm
                        mediana móvel na série de bpm · espectro médio (Welch) ─► bpm do vídeo
  │
  ▼
bpm + SNR + figuras  ──►  avaliação: MAE, RMSE, Pearson, Bland-Altman

Opcional  EVM           pirâmide laplaciana em YIQ ─► passa-faixa ideal por pixel no tempo ─► ×α ─► reconstrução
```

As etapas 1 e 2 leem o vídeo e são a parte lenta. As etapas 3 a 5 trabalham só com a série temporal; por isso os traços extraídos ficam em cache e dá para testar outros parâmetros sem reler os vídeos.

---

## Estrutura

```
Trabalho_final_pdi/
├── main.py                         # python main.py {estimar, avaliar, amplificar, sintetico}
├── rppg/
│   ├── cli.py                      # linha de comando (argparse)
│   ├── config.py                   # parâmetros de cada etapa (dataclasses)
│   ├── video.py                    # leitura de vídeo/sequência de imagens e escrita de vídeo
│   ├── pipeline.py                 # PipelineRPPG: encadeia as 5 etapas
│   ├── evm.py                      # Amplificação Euleriana de cor
│   ├── visualizacao.py             # uma figura por etapa + figuras de avaliação
│   ├── pdi/                        # blocos de PDI (conceitos dos slides)
│   │   ├── correlation.py          # correlação 2D do TP anterior, vetorizada
│   │   ├── filters.json            # máscaras: mean, gauss, binomial5, sobel_x, sobel_y
│   │   ├── filtros.py              # média, gaussiano separável, mediana, média móvel 1D
│   │   ├── cores.py                # RGB ↔ YIQ
│   │   ├── histograma.py           # histograma e equalização
│   │   ├── reamostragem.py         # reconstrução bilinear, escala, translação, reduzir/expandir
│   │   └── piramide.py             # pirâmides gaussiana e laplaciana
│   ├── etapas/
│   │   ├── etapa1_roi.py           # rosto (Haar), regiões, segmentação de pele
│   │   ├── etapa2_extracao.py      # médias RGB, reamostragem, verde/POS
│   │   ├── etapa3_preprocessamento.py
│   │   ├── etapa4_passa_faixa.py
│   │   └── etapa5_estimativa.py
│   └── avaliacao/
│       ├── datasets.py             # leitores UBFC-rPPG, PURE e gravações próprias
│       ├── metricas.py             # MAE, RMSE, Pearson, Bland-Altman
│       ├── avaliar.py              # avaliação em lote, com cache dos traços
│       └── sintetico.py            # vídeos sintéticos com bpm conhecido
├── scripts/experimentos_sinteticos.py
├── tests/                          # pytest (65 testes)
├── docs/figuras/                   # figuras usadas neste README
├── data/README.md                  # formatos dos datasets e protocolo de gravação
├── pyproject.toml · poetry.toml · poetry.lock
└── output/                         # gerado (fora do git)
```

---

## Como usar

### 1. Instalar

É preciso ter Python ≥ 3.12 e [Poetry](https://python-poetry.org/).

```bash
poetry install
```

O ambiente virtual fica em `.venv/`. As dependências são `numpy`, `scipy`, `matplotlib` e `opencv-python`, este **na versão 4.x**: o OpenCV 5 tirou o `CascadeClassifier` (Haar) do pacote principal.

### 2. Estimar a frequência cardíaca de um vídeo

```bash
poetry run python main.py estimar meu_video.mp4
poetry run python main.py estimar meu_video.mp4 --referencia oximetro.csv   # compara com o aparelho
poetry run python main.py estimar dedo.mp4 --modo dedo                      # dedo + lanterna
```

O comando imprime o bpm e grava em `output/<nome do vídeo>/`:

| Arquivo | Conteúdo |
|---|---|
| `resultado.json` | bpm do vídeo, SNR, bpm de cada janela e a configuração usada (e erro, se houver referência) |
| `tracos.npz` | médias RGB por quadro e por região (saída das etapas 1 e 2) |
| `etapa1_roi.png` … `etapa5_estimativa.png` | uma figura por etapa |
| `regioes_snr.png` | qualidade do sinal em cada região (testa, bochechas, todas) |

Opções principais: `--metodo verde|pos`, `--regiao testa|bochecha_esq|bochecha_dir|todas`, `--sem-pele`, `--tendencia media_movel|suavidade`, `--filtro butterworth|ideal`, `--banda 0.7 4.0`, `--janela 10`, `--passo 1`, `--inicio`, `--duracao`. A lista completa sai com `python main.py estimar -h`.

### 3. Avaliar num dataset (MAE, Pearson, Bland-Altman)

```bash
poetry run python main.py avaliar --dataset ubfc    --caminho data/UBFC
poetry run python main.py avaliar --dataset pure    --caminho data/PURE
poetry run python main.py avaliar --dataset proprio --caminho data/proprio
```

O comando grava em `output/avaliacao_<dataset>/`: `resultados_por_video.csv`, `resultados_por_janela.csv`, `metricas.json`, os gráficos `bland_altman_{video,janela}.png` e `dispersao_{video,janela}.png`, e uma figura por vídeo em `videos/`. A comparação é feita em dois níveis:

- **por vídeo:** um bpm por vídeo contra a média da referência nas mesmas janelas. É o Pearson "entre vídeos" pedido na descrição;
- **por janela:** cada estimativa de 10 s contra a média da referência naquela janela, o que mede também se o método acompanha a variação dentro do vídeo.

### 4. Amplificação Euleriana

```bash
poetry run python main.py amplificar meu_video.mp4                      # faixa centrada no bpm estimado
poetry run python main.py amplificar meu_video.mp4 --alfa 80 --banda 0.8 2.0 --duracao 10
```

Gera `output/<nome>/amplificado.mp4`, com o original e o amplificado lado a lado, e `amplificacao.png`.

### 5. Vídeos sintéticos e testes

```bash
poetry run python main.py sintetico                              # 7 vídeos em data/sintetico/
poetry run python main.py avaliar --dataset proprio --caminho data/sintetico
poetry run python scripts/experimentos_sinteticos.py             # tabelas da seção "Validação"
poetry run pytest                                                # 65 testes (~10 s)
```

---

## As etapas em detalhe

Todas as figuras abaixo são do vídeo sintético de 75 bpm (`data/sintetico/sintetico_075bpm`).

### Etapa 1: detecção do rosto e regiões de interesse ([etapa1_roi.py](rppg/etapas/etapa1_roi.py))

1. **Níveis de cinza pela luma Y** do sistema YIQ (`Y = 0,299R + 0,587G + 0,114B`).
2. **Redução com anti-aliasing**: o quadro é reduzido até ~480 px de largura com um gaussiano antes de descartar pixels. Reduzir só eliminando pixels gera aliasing, o mesmo fenômeno da amostragem abaixo de Nyquist.
3. **Equalização de histograma** (`s = round((L−1)/(RC)·Σ n_l)`), que realça o contraste em vídeos escuros ou lavados.
4. **Haar cascade** do OpenCV, usado só para localizar o rosto, como permite a descrição. Ele roda a cada 5 quadros, e a caixa passa por uma **média exponencial**, porque uma caixa que treme muda os pixels da média e vira ruído no sinal.
5. **Testa e bochechas** em posições relativas à caixa. É onde a pele é fina e vascularizada, sem barba, sobrancelha ou boca.
6. **Segmentação de pele por limiarização no plano de crominância (I, Q)**. A cor de referência é a mediana de (I, Q) no centro do rosto, e a escala é o MAD, então o limiar se adapta ao tom de pele de cada pessoa e à iluminação. Pixels muito escuros (sombra, sobrancelha) ou saturados (brilho especular) saem por um limiar na luma. Um **filtro mediana 5×5** remove o ruído sal-e-pimenta da máscara. Para máscaras binárias a mediana é a maioria dos vizinhos, o que equivale a limiarizar o filtro média em 0,5; o código usa esse atalho.

![Etapa 1](docs/figuras/etapa1_roi.png)

### Etapa 2: extração do sinal ([etapa2_extracao.py](rppg/etapas/etapa2_extracao.py))

Em cada quadro calcula-se a **média de R, G e B** sobre os pixels de pele de cada região. É uma média de milhares de pixels: o ruído de cada um é independente e cai com √N, enquanto a variação de cor do pulso é comum a todos e permanece. Os instantes são levados a uma **grade uniforme por interpolação linear**, que também preenche quadros sem rosto. O sinal é o **canal verde**, onde a hemoglobina absorve mais. O método **POS** (Wang et al., 2017), que combina os três canais, fica como alternativa.

![Etapa 2](docs/figuras/etapa2_extracao.png)

### Etapa 3: pré-processamento ([etapa3_preprocessamento.py](rppg/etapas/etapa3_preprocessamento.py))

1. **`x/μ − 1`**: o sinal vira variação relativa, que não depende do tom de pele nem do brilho médio.
2. **Remoção da tendência lenta** (luz, movimento lento): o **filtro média 1D**, que é a correlação do TP com uma máscara 1×L de 2 s, é aplicado **duas vezes** e subtraído. Duas caixas seguidas equivalem a uma máscara triangular (convolução de duas caixas), cujos lóbulos laterais são bem menores (|H| ≤ 0,05 contra 0,22 de uma caixa), então a faixa do pulso quase não é distorcida. A alternativa `--tendencia suavidade` usa os *smoothness priors* de Tarvainen et al. (2002).
3. **z-score** (média 0, desvio 1).

![Etapa 3](docs/figuras/etapa3_preprocessamento.png)

### Etapa 4: filtro passa-faixa de 0,7 a 4 Hz ([etapa4_passa_faixa.py](rppg/etapas/etapa4_passa_faixa.py))

O filtro é aplicado **no domínio da frequência**: DFT do sinal, **multiplicação ponto a ponto pela função de transferência H(f)** e DFT inversa. Pelo teorema da convolução, isso equivale a convoluir com a resposta ao impulso do filtro. Há duas formas de H:

- **Butterworth** (padrão): corte suave, com |H(f_c)| = 1/√2 nos dois cortes, como nos filtros não ideais dos slides;
- **ideal**: corte abrupto, mas que oscila no tempo (*ringing*).

Como H é real, não há distorção de fase. A DFT supõe o sinal periódico e o fim encostaria no começo, criando um degrau; por isso o sinal é **estendido por espelhamento** antes da DFT. O código também confere o **teorema de Nyquist**: com fs quadros/s só existe informação até fs/2, e a faixa de até 4 Hz exige mais de 8 quadros/s.

![Etapa 4](docs/figuras/etapa4_passa_faixa.png)

### Etapa 5: estimativa da frequência ([etapa5_estimativa.py](rppg/etapas/etapa5_estimativa.py))

Em **janelas de 10 s que avançam 1 s**:

1. **Janela de Hann** para reduzir o **vazamento de frequência**: um cosseno que não cabe um número inteiro de vezes na janela espalha energia pelos vizinhos;
2. **zero-padding** até um espaçamento de 0,5 bpm. Ele não cria resolução (que continua Δf = 1/T = 0,1 Hz), só interpola o espectro;
3. **pico dominante** em 0,7–4 Hz, refinado por uma parábola sobre o log da potência, e `bpm = 60·f`.

A série de bpm passa por uma **mediana móvel** de 5 janelas, que rejeita janelas isoladas ruins. O bpm do vídeo inteiro é o pico da **média dos espectros das janelas** (método de Welch): o ruído de fundo muda de janela para janela e cai na média, enquanto o pico do pulso se reforça. O **SNR** (de Haan e Jeanne, 2013) compara a potência perto do pico e do 1º harmônico com o resto da faixa.

![Etapa 5](docs/figuras/etapa5_estimativa.png)

A combinação das regiões dá um SNR maior que qualquer região sozinha. Neste vídeo sintético a testa é a pior região, porque a aba do quepe cobre parte dela e o balanço da cabeça move essa borda para dentro e para fora da ROI. É um exemplo do risco de movimento e de por que vale juntar as regiões.

<img src="docs/figuras/regioes_snr.png" width="560">

### Opcional: Amplificação Euleriana ([evm.py](rppg/evm.py))

Variante de cor de Wu et al. (2012):

1. cada quadro vai para **YIQ** e é decomposto numa **pirâmide laplaciana** ([piramide.py](rppg/pdi/piramide.py)), construída com redução gaussiana e expansão por **interpolação bilinear**;
2. o resíduo do topo (G₄, ~40×30 px) guarda a cor média de cada pedaço do rosto. A série temporal de **cada pixel** dele passa por um **passa-faixa ideal** (DFT no tempo), por padrão centrado no bpm estimado ±15 bpm;
3. a variação é multiplicada por **α = 50** e a pirâmide é reconstruída. Como a reconstrução é linear, basta somar ao quadro a variação expandida, então o vídeo é lido duas vezes e não precisa caber na memória.

| Diástole e sístole no vídeo amplificado | Cor da testa antes e depois |
|---|---|
| ![quadros](docs/figuras/evm_quadros.png) | ![EVM](docs/figuras/amplificacao.png) |

---

## Conceitos da disciplina usados

| Conceito (slides) | Onde |
|---|---|
| Sistemas de cores: RGB, **YIQ** (luma e crominâncias) | `pdi/cores.py`: luma para o Haar; (I, Q) para a pele; EVM em YIQ |
| Canais/bandas de uma imagem RGB | etapa 2: média por canal, canal verde |
| Amostragem, quantização, **Nyquist**, **aliasing** | etapa 4 (`verificar_nyquist`), `reduzir` com anti-aliasing, quadros/s do vídeo |
| Operações pontuais: **limiarização** | máscara de pele, luma mínima e máxima |
| **Histograma** e **equalização de histograma** | `pdi/histograma.py`, antes do Haar |
| Operações locais: **correlação**, filtros **média**, **gaussiano** e **mediana** | `pdi/correlation.py` e `pdi/filtros.py`: pirâmides, tendência, limpeza da máscara, série de bpm |
| Máscaras separáveis (1×n seguida de n×1) | gaussiano 5×5 = binomial 1×5 + 5×1 |
| **Convolução** de máscaras e resposta ao impulso | média móvel 2× = máscara triangular |
| Média de imagens (redução de ruído) | média espacial na ROI, média dos espectros (Welch) |
| Operações topológicas: **interpolação bilinear**, mapeamento reverso, translação, zoom | `pdi/reamostragem.py`: pirâmides, redução para o Haar, movimento nos vídeos sintéticos |
| **DFT/FFT**, frequências em Hz, resolução Δf = 1/T | etapas 4 e 5 |
| **Vazamento de frequência** | janela de Hann (etapa 5) |
| **Filtros no domínio da frequência**: ideal e não ideal, |H(f_c)| = 1/√2 | etapa 4 e filtro temporal da EVM |
| **Teorema da convolução** | etapa 4: ×H(f) na frequência = convolução no tempo |
| **Coeficiente de correlação de Pearson** | `avaliacao/metricas.py`, pela fórmula dos slides |
| Exemplo do ECG (frequência cardíaca ≈ componente de frequência dominante) | ideia central da etapa 5 |

Os testes em `tests/` conferem várias funções com os **exemplos numéricos dos slides**: as conversões RGB→YIQ, a equalização do histograma 64×64 com L = 8, a mediana 3×3, a reconstrução bilinear f(10,5; 15,2) = 21, as correlações 1D com e sem extensão por zeros e o Pearson r = −0,98.

---

## O que veio do trabalho prático anterior

Do [correlate_func](https://github.com/SamTFJ/correlate_func):

- **`Correlation`** e **`filters.json`**: a correlação 2D não normalizada, com a mesma interface (`load`, `apply`) e a mesma convenção de borda para máscaras pares. A versão nova troca o laço sobre os **pixels** por um laço sobre os **coeficientes da máscara**, somando fatias deslocadas da imagem inteira: a conta é a mesma, reordenada. `tests/test_correlation.py` traz o algoritmo original do TP e confere que os resultados são idênticos, além de compará-los com `scipy.signal.correlate2d` e `cv2.filter2D`. A mudança foi necessária porque o laço duplo levaria minutos por quadro de vídeo. Ela também ganhou extensão por replicação da borda e suporte a imagens com canais.
- **Gaussiano + Sobel** do TP viraram o gaussiano separável usado nas pirâmides e na redução com anti-aliasing.
- **Reamostragem por interpolação linear** numa grade uniforme (`reamostrar_sinal` → `reamostrar_uniforme`), agora com tempos irregulares e lacunas.
- **Organização por etapas, com uma figura por etapa** e um `main.py` que roda tudo.

As limitações apontadas no README anterior foram corrigidas: os módulos das etapas se chamam `etapa1_roi.py` etc., e não `1_roi.py`, então podem ser importados e não há mais código duplicado entre etapas. Os limiares fixos deram lugar a parâmetros em `config.py` ou a limiares adaptativos (a cor da pele é medida em cada rosto).

---

## Validação com vídeos sintéticos

[sintetico.py](rppg/avaliacao/sintetico.py) parte de um retrato (a imagem de amostra `grace_hopper.jpg` do matplotlib, de domínio público) e, quadro a quadro, faz a pele do rosto escurecer e clarear com a forma de um pulso PPG. A amplitude é de 0,6% do brilho no verde e menor no vermelho e no azul, a frequência varia ±4 bpm em torno da média, a luz muda devagar, a cabeça balança 1 px e há ruído de sensor (σ = 2 níveis) e compressão MJPEG. O `referencia.csv` traz a frequência exata.

**Dataset sintético padrão (7 vídeos de 20 s, de 52 a 135 bpm):**

| | n | MAE (bpm) | RMSE (bpm) | Pearson r | viés [limites de concordância] (bpm) |
|---|---|---|---|---|---|
| por vídeo | 7 | 0,61 | 0,62 | 1,000 | +0,61 [+0,47; +0,76] |
| por janela | 77 | 0,50 | 0,59 | 1,000 | +0,27 [−0,75; +1,30] |

<img src="docs/figuras/dispersao_video.png" width="400"> <img src="docs/figuras/bland_altman_janela.png" width="500">

### Experimentos: opções do pipeline e riscos da descrição

Reproduza com `poetry run python scripts/experimentos_sinteticos.py` (cerca de 5 min). Cada linha muda **uma** coisa em relação ao padrão.

**Opções do pipeline** (os mesmos 7 vídeos):

| Configuração | MAE vídeo | MAE janela | RMSE janela | Pearson r (janela) | janelas com erro ≤ 5 bpm |
|---|---|---|---|---|---|
| padrão: verde, média móvel, Butterworth, com pele | 0,61 | 0,50 | 0,59 | 1,000 | 100% |
| POS no lugar do verde | 0,59 | 0,45 | 0,55 | 1,000 | 100% |
| *smoothness priors* no lugar da média móvel | 0,61 | 0,50 | 0,59 | 1,000 | 100% |
| filtro ideal no lugar do Butterworth | 0,61 | 0,50 | 0,58 | 1,000 | 100% |
| sem segmentação de pele | 0,61 | 0,48 | 0,56 | 1,000 | 100% |
| só a testa | 3,01 | 11,43 | 22,86 | 0,627 | 70% |
| só a bochecha esquerda | 0,44 | 0,82 | 1,01 | 0,999 | 100% |

**Riscos** (3 vídeos: 64, 88 e 118 bpm; erros em bpm):

| Condição | Método | MAE vídeo | MAE janela | Pearson r (janela) | janelas com erro ≤ 5 bpm |
|---|---|---|---|---|---|
| sem perdas (FFV1) | verde | 0,47 | 0,43 | 1,000 | 100% |
| | POS | 0,51 | 0,45 | 1,000 | 100% |
| MJPEG (padrão) | verde | 0,37 | 0,49 | 1,000 | 100% |
| | POS | 0,60 | 0,37 | 1,000 | 100% |
| MPEG-4 (mp4v) | verde | 0,62 | 0,54 | 1,000 | 100% |
| | POS | 25,93 | 15,37 | 0,244 | 76% |
| movimento de 4 px | verde | 0,53 | 0,42 | 1,000 | 100% |
| | POS | 0,55 | 0,41 | 1,000 | 100% |
| ruído do sensor 4× maior | verde | 0,40 | 0,53 | 1,000 | 100% |
| | POS | 0,56 | 0,56 | 1,000 | 100% |
| pulso 3× mais fraco | verde | 5,64 | 10,53 | 0,605 | 76% |
| | POS | 0,60 | 0,63 | 0,999 | 100% |
| pulso 3× mais fraco + MPEG-4 | verde | 1,58 | 11,17 | 0,644 | 70% |
| | POS | 31,20 | 21,97 | 0,410 | 36% |

O que dá para tirar daqui, lembrando que são dados sintéticos:

- **Opções do pipeline:** com o pulso sintético limpo, todas as variantes erram menos de 1 bpm; o vídeo sintético não distingue verde de POS, nem média móvel de *smoothness priors*, nem Butterworth de ideal. A **segmentação de pele também não muda nada aqui, mas por uma limitação do teste**: o pulso sintético foi aplicado numa elipse que também cobre os pixels que não são pele dentro dos retângulos. O benefício dela só aparece em vídeos reais, com sobrancelha, cabelo e fundo dentro da ROI.
- **Juntar as regiões** é o que torna o resultado robusto. Sozinha, a testa (com a borda do quepe se movendo) erra em 30% das janelas.
- **Ruído do sensor** quase não pesa, porque a média de milhares de pixels o reduz por √N.
- **Movimento lento** (0,13 e 0,21 Hz, abaixo da faixa) é removido pela tendência e pelo passa-faixa, mesmo com 4 px. Movimento **dentro** da faixa do pulso, como falar ou balançar a cabeça no ritmo, não seria removido; o PURE tem esses cenários.
- **Pulso mais fraco**, o que acontece com pele mais escura ou maquiagem: o verde passa a errar em 1 de cada 4 janelas, porque a luz e o movimento competem com o pulso. O POS, que cancela o que é comum aos três canais, segue abaixo de 1 bpm.
- **Compressão MPEG-4**: o verde resistiu e o **POS falhou**. A explicação provável é que codecs de vídeo guardam a cor (crominância) com menos resolução e quantização mais grossa que o brilho, e entre quadros só codificam diferenças acima de um limiar. O POS depende justamente das diferenças entre os canais. Com pulso fraco e MPEG-4 juntos, os dois métodos falham. Isso confirma o risco apontado na descrição: **grave com a menor compressão possível**.
- **Por vídeo × por janela:** a média dos espectros (Welch) recupera o bpm do vídeo mesmo quando muitas janelas erram (pulso fraco + MPEG-4, verde: 1,58 bpm por vídeo contra 11,17 por janela).

Nos dados reais vale rodar a avaliação com `--metodo verde` e com `--metodo pos` e comparar.

---

## Limitações

- **Os resultados acima são sintéticos.** O pulso sintético é limpo, periódico e espacialmente uniforme. Em vídeos reais há movimento, expressões faciais, piscadas e variações de luz muito maiores; espere erros bem acima dos daqui. Na literatura, o canal verde sozinho costuma errar bem mais que os métodos que combinam canais, como POS e CHROM; por isso o POS está disponível (`--metodo pos`) para comparar nos dados reais.
- **Movimento e iluminação** são os maiores problemas. O Haar cascade com caixa suavizada não acompanha rotações rápidas, e não há rastreamento de pontos do rosto. Peça que o voluntário fique parado, com luz estável e câmera fixa.
- **Compressão**: codecs como H.264, usados pelos celulares, descartam variações sutis de cor. Grave com a maior taxa de bits possível.
- **Pele escura e maquiagem** reduzem a amplitude do sinal, porque a melanina absorve parte da luz antes que ela chegue aos vasos. A segmentação adaptativa em (I, Q) evita limiares fixos de cor, mas não recupera um sinal que a câmera não captou. É uma limitação física do rPPG por câmera RGB e deve ser discutida.
- **Resolução da estimativa**: com janelas de 10 s, Δf = 0,1 Hz = 6 bpm. A interpolação do pico reduz o erro, mas variações rápidas da frequência dentro da janela se perdem. Janelas maiores melhoram a resolução e pioram a resposta a mudanças.
- **Haar cascade** só encontra rostos de frente e bem iluminados.

---

## Referências

- Verkruysse, Svaasand e Nelson (2008). *Remote plethysmographic imaging using ambient light*. Optics Express.
- Poh, McDuff e Picard (2011). *Advancements in noncontact, multiparameter physiological measurements using a webcam*. IEEE TBME.
- de Haan e Jeanne (2013). *Robust pulse rate from chrominance-based rPPG*. IEEE TBME (métrica de SNR).
- Wang, den Brinker, Stuijk e de Haan (2017). *Algorithmic principles of remote PPG*. IEEE TBME (método POS).
- Tarvainen, Ranta-aho e Karjalainen (2002). *An advanced detrending method with application to HRV analysis*. IEEE TBME.
- Wu, Rubinstein, Shih, Guttag, Durand e Freeman (2012). *Eulerian Video Magnification for Revealing Subtle Changes in the World*. ACM SIGGRAPH.
- Bobbia et al. (2019). *Unsupervised skin tissue segmentation for remote photoplethysmography*. Pattern Recognition Letters (UBFC-rPPG).
- Stricker, Müller e Gross (2014). *Non-contact video-based pulse rate measurement on a mobile service robot*. IEEE RO-MAN (PURE).
- Bland e Altman (1986). *Statistical methods for assessing agreement between two methods of clinical measurement*. The Lancet.
- Gonzalez e Woods. *Processamento Digital de Imagens*, 3ª ed. Pearson, 2010.
