# Projeto Avaliativo II

### Projeto avaliativo do módulo II do curso de Machine Learning e Visão Computacional do SCTEC pelo SENAI/SC.


Link para o [trello](https://trello.com/b/htY4qiCv/projeto-modulo-ii-marcio) 

Link para a [pasta com os dados no Drive](https://drive.google.com/drive/folders/1LJJPMmiBzWH2MY3ciw9P6d_Ya4bDPWQx?usp=sharing)


### [script_1_trabalho_avaliativo_II.ipynb](script_1_trabalho_avaliativo_II.ipynb) — Coleta, Pré-processamento e Geração de Espectrogramas ([Xeno-canto API v3](https://xeno-canto.org/))

Pipeline automatizado em Python (Google Colab + Google Drive) para construir um dataset balanceado de imagens de espectrogramas a partir da API v3 do [Xeno-canto](https://xeno-canto.org/), pronto para treinamento de modelos de classificação de áudio (como `YOLO-cls`).

**O que o script faz:**
- **Seleção de espécies:** identifica e lista as 10 espécies de aves com maior volume de gravações válidas dentro do recorte geográfico configurado (`cnt:brazil`, `lat:"<-20"`).
- **Filtro de conformidade (licenças):** aceita apenas gravações sob licenças Creative Commons que permitem obras derivadas, bloqueando automaticamente licenças `ND` (*NoDerivatives*) e registrando autor e licença para atribuição.
- **Amostragem sem pseudorreplicação:** prioriza gravações de qualidade A, B e C e garante **1 gravação = 1 unidade amostral**, removendo silêncios e extraindo automaticamente a janela de 5 segundos com maior energia sonora (RMS) de cada áudio.
- **Divisão treino/validação sem vazamento (*data leakage*):** separa primeiro as gravações originais (80% `train` / 20% `val`, com *seed* fixa) e aplica *data augmentation* (ruído gaussiano, *pitch shift* e deslocamento temporal) **exclusivamente no conjunto de treino** para atingir 200 amostras por espécie (140 treino / 30 validação / 30 teste).
- **Geração de espectrogramas e persistência:** converte cada janela em um Mel-espectrograma RGB (`224×224 px`), organiza as imagens na estrutura `train/<especie>/`, `val/<especie>/` e  `test/<especie>/` no Google Drive, suporta retomada automática em caso de interrupção e salva a rastreabilidade completa (ID `XC`, split, localização, autor e licença) em `metadados_dataset.csv`.

---

### [script_2_trabalho_avaliativo_II.ipynb](script_2_trabalho_avaliativo_II.ipynb) — Transfer Learning, Fine-Tuning e Comparação de Modelos ([YOLO](https://docs.ultralytics.com/)-cls)

Pipeline automatizado em Python (Ultralytics + Google Colab com GPU) para treinar, retreinar e comparar 6 arquiteturas de classificação de imagens de duas gerações (**YOLOv8**, **YOLO11** e  **YOLO26**) em três portes (**Nano**, **Small** e **Medium**) sobre o dataset de espectrogramas (`224×224 px`).

**Modelos avaliados:**
`yolov8n-cls.pt`, `yolov8s-cls.pt`, `yolov8m-cls.pt`, `yolo11n-cls.pt`, `yolo11s-cls.pt`, `yolo11m-cls.pt`, `yolo26n-cls.pt`, `yolo26s-cls.pt` e `yolo26m-cls.pt`.

**O que o script faz:**
- **Treinamento em duas etapas por modelo:**
  1. **Transfer Learning (extração de características):** congela todo o *backbone* pré-treinado no ImageNet e treina apenas a camada final de classificação (`Classify`) adaptada às 10 espécies (`AdamW`, `lr0=1e-3`, 15 épocas).
  2. **Fine-Tuning (retreino):** carrega o melhor peso da etapa anterior (`best.pt`), descongela todas as camadas (`freeze=0`) e realiza o ajuste fino da rede completa com taxa de aprendizado 10× menor (`lr0=1e-4`), até 40 épocas e *Early Stopping* (`patience=10`).
- **Adaptação ao domínio acústico:** desativa espelhamentos horizontal e vertical (`fliplr=0.0`, `flipud=0.0`) para não inverter os eixos de tempo e frequência dos cantos nos espectrogramas, garantindo reprodutibilidade com `seed=42`.
- **Avaliação comparativa e persistência:** mede o desempenho ao final de cada fase e salva incrementalmente no Google Drive os pesos (`best.pt`), gráficos de convergência (`results.png`), matrizes de confusão e a tabela consolidada `comparacao_modelos_yolo.csv` (com número de parâmetros, tamanho em MB, acurácia Top-1 após *transfer learning* e após *fine-tuning*, ganho em pontos percentuais, Top-5, tempo de inferência por imagem e tempo total de treino).
