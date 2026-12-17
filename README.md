# Projeto Avaliativo II

### Projeto avaliativo do módulo II do curso de Machine Learning e Visão Computacional do SCTEC pelo SENAI/SC.


Link para o [trello](https://trello.com/b/htY4qiCv/projeto-modulo-ii-marcio) 

Link para a [pasta com os dados no Drive](https://drive.google.com/drive/folders/1Zw18HnkHrRovRXBQriID03Cgc2YRU_YO?usp=sharing)


### [script_1_trabalho_avaliativo_II.ipynb](script_1_trabalho_avaliativo_II.ipynb) — Coleta, Pré-processamento e Geração de Espectrogramas ([Xeno-canto API v3](https://xeno-canto.org/))

Pipeline automatizado em Python (Google Colab + Google Drive) para construir um dataset balanceado de imagens de espectrogramas a partir da API v3 do [Xeno-canto](https://xeno-canto.org/), pronto para treinamento de modelos de classificação de áudio (como `YOLO-cls`).

**O que o script faz:**
- **Seleção de espécies:** identifica e lista as 10 espécies de aves com maior volume de gravações válidas dentro do recorte geográfico configurado (`cnt:brazil`, `lat:"<-20"`).
- **Filtro de conformidade (licenças):** aceita apenas gravações sob licenças Creative Commons que permitem obras derivadas, bloqueando automaticamente licenças `ND` (*NoDerivatives*) e registrando autor e licença para atribuição.
- **Amostragem sem pseudorreplicação:** prioriza gravações de qualidade A, B e C e garante **1 gravação = 1 unidade amostral**, removendo silêncios e extraindo automaticamente a janela de 5 segundos com maior energia sonora (RMS) de cada áudio.
- **Divisão treino/validação sem vazamento (*data leakage*):** separa primeiro as gravações originais (80% `train` / 20% `val`, com *seed* fixa) e aplica *data augmentation* (ruído gaussiano, *pitch shift* e deslocamento temporal) **exclusivamente no conjunto de treino** para atingir 200 amostras por espécie (160 treino / 40 validação).
- **Geração de espectrogramas e persistência:** converte cada janela em um Mel-espectrograma RGB (`224×224 px`), organiza as imagens na estrutura `train/<especie>/` e `val/<especie>/` no Google Drive, suporta retomada automática em caso de interrupção e salva a rastreabilidade completa (ID `XC`, split, localização, autor e licença) em `metadados_dataset.csv`.
