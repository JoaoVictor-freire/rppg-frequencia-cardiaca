# Dados

Esta pasta fica fora do git (exceto este arquivo). Os datasets públicos exigem cadastro e aceite de licença e não podem ser redistribuídos. As gravações próprias contêm o rosto de pessoas e só podem ser usadas com o consentimento delas.

## UBFC-rPPG

Bobbia et al., 2019. Vídeos de 640×480 a 30 quadros/s, gravados com uma webcam, com oxímetro de pulso CMS50E como referência. O pedido de acesso é feito na página do dataset (Université Bourgogne Franche-Comté), e a licença permite só uso em pesquisa.

```
data/UBFC/
├── DATASET_2/subject1/vid.avi + ground_truth.txt   # 3 linhas: PPG, FC (bpm), tempo (s)
└── DATASET_1/5-gt/vid.avi + gtdump.xmp             # CSV: tempo (ms), FC, SpO2, PPG
```

```bash
poetry run python main.py avaliar --dataset ubfc --caminho data/UBFC
```

## PURE

Stricker et al., 2014. São 10 pessoas em 6 situações (parado, falando, movimentos lentos e rápidos de cabeça), com imagens PNG sem compressão a 30 quadros/s e oxímetro CMS50E. O pedido de acesso vai para a TU Ilmenau.

```
data/PURE/01-01/01-01.json        # "/FullPackage": leituras do oxímetro; "/Image": instantes dos quadros
data/PURE/01-01/01-01/Image<timestamp>.png
```

```bash
poetry run python main.py avaliar --dataset pure --caminho data/PURE
```

## Gravações próprias

Use uma pasta por gravação, com o vídeo e um `referencia.csv`:

```
data/proprio/joao_repouso/
├── joao_repouso.mp4                # o nome do arquivo vira o nome da pasta de saída do `estimar`
└── referencia.csv
```

```csv
tempo_s,bpm
0,72
10,73
20,71
```

`tempo_s` é contado a partir do início do vídeo. Se o oxímetro ou o smartwatch só mostrar um valor, uma linha basta.

```bash
poetry run python main.py avaliar --dataset proprio --caminho data/proprio
```

### Protocolo de gravação sugerido

1. Peça o consentimento por escrito de quem for gravado e explique que o vídeo é só para o trabalho.
2. Grave com luz estável, de preferência natural e difusa e de frente para o rosto. Evite lâmpadas que piscam (algumas LED) e sol direto.
3. Prenda a câmera num tripé ou apoio, a uns 50 cm do rosto. O voluntário fica sentado e parado, olhando para a câmera.
4. Grave com a menor compressão disponível: a maior resolução e taxa de bits do aparelho e 30 quadros/s fixos. Desligue estabilização, HDR e filtros de beleza.
5. Ponha o oxímetro no dedo durante toda a gravação e anote o valor a cada 10 s, ou filme a tela dele no canto do quadro. No smartwatch, use o modo de medição contínua.
6. Faça gravações de pelo menos 30 s, em repouso e logo após um exercício leve, para ter frequências diferentes entre os vídeos (isso é necessário para o Pearson ter sentido).
7. Para o modo dedo, cubra a câmera traseira e a lanterna com a ponta do dedo, sem apertar, e use `--modo dedo`.

## Vídeos sintéticos

```bash
poetry run python main.py sintetico                   # gera data/sintetico/
poetry run python main.py avaliar --dataset proprio --caminho data/sintetico
```
