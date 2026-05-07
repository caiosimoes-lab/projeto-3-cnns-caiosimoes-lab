# Classificação de Imagens de Satélite com CNNs

**Análise de uso e cobertura do solo com Redes Neurais Convolucionais — EuroSAT RGB**

---

## Resumo

Projeto acadêmico que aplica CNNs à classificação automática de imagens do satélite Sentinel-2 (ESA), identificando 10 tipos de uso e cobertura do solo. São implementadas e comparadas três abordagens: uma **Baseline CNN** simples, uma **CNN Inception-like** (ambas treinadas do zero), e um **EfficientNetB0 com transfer learning** (modelo principal para resultado forte).

---

## Objetivo

Treinar, avaliar e comparar arquiteturas CNN em diferentes regimes de aprendizado — do zero e com transfer learning — para classificação multiclasse de imagens de satélite usando o dataset **EuroSAT RGB**, aplicando conceitos de convolução, pooling, módulos Inception, data augmentation, class_weight, regularização e avaliação rigorosa.

---

## Motivação

O notebook do professor abordou os conceitos fundamentais de CNNs, convoluções (1×1, 3×3, 5×5), pooling e módulos Inception usando o CIFAR-10 como exemplo. Para um projeto autoral, esses conceitos foram aplicados em um problema diferente: classificação de imagens de satélite. A escolha do **EuroSAT RGB** foi motivada por:

- Temática distinta e aplicada (geoprocessamento, monitoramento ambiental)
- Acesso direto do Zenodo, sem login ou Kaggle token
- 10 classes de uso do solo com desafio de similaridade visual
- Imagens 64×64px compatíveis com arquiteturas Inception adaptadas
- Potencial visual rico para análise de erros e apresentação

---

## Por que não usamos CIFAR-10 como dataset principal

O CIFAR-10 foi o dataset do exemplo do professor. O EuroSAT RGB traz um problema diferente (sensoriamento remoto vs. objetos cotidianos), com classes que exigem que o modelo identifique padrões de textura e estrutura espacial típicos de imagens aéreas — o que cria um desafio de aprendizagem distinto e mais autoral.

---

## Dataset

**EuroSAT RGB** — imagens do satélite Sentinel-2 (ESA)

| Característica | Detalhe |
|---|---|
| Total de imagens | ~27.000 |
| Tamanho | 64×64 pixels, 3 canais (RGB) |
| Classes | 10 tipos de uso do solo |
| Balanceamento | Desbalanceamento moderado — razão 1,50× (Pasture: 2.000 imgs; maior grupo: 3.000 imgs); compensado com split estratificado + class_weight |
| Divisão | 80% treino / 10% validação / 10% teste (estratificado por classe) |
| Acesso | Download direto do Zenodo — sem login, sem token |
| Fonte | [zenodo.org/records/7711810](https://zenodo.org/records/7711810) |

**Classes e distribuição real de imagens:**

| Classe | Imagens |
|---|---|
| AnnualCrop | 3.000 |
| Forest | 3.000 |
| HerbaceousVegetation | 3.000 |
| Highway | 2.500 |
| Industrial | 2.500 |
| Pasture | 2.000 |
| PermanentCrop | 2.500 |
| Residential | 3.000 |
| River | 2.500 |
| SeaLake | 3.000 |
| **Total** | **27.000** |

---

## Diagnóstico da Primeira Versão

Na primeira execução (modelos do zero, sem correções de pipeline), os resultados foram:

| Modelo | Acurácia (Teste) |
|---|---|
| Baseline CNN | ~21% |
| CNN Inception-like | ~32% |

Esses resultados indicaram problemas estruturais:

- **Split agrupado por classe:** o split estratificado original não aplicava shuffle global nos splits, gerando batches agrupados por classe.
- **Sem class_weight:** o desbalanceamento do dataset Zenodo não estava sendo compensado.
- **Modelos rasas em imagens 64×64 sem pré-treinamento:** redes treinadas do zero têm dificuldade em generalizar com poucas amostras e alta similaridade entre classes (ex.: `HerbaceousVegetation` vs. `Pasture`).

---

## Correções Aplicadas

1. **`shuffle_pairs()`:** embaralhamento global dos paths+labels de cada split após o split estratificado — elimina batches agrupados por classe.
2. **`buffer_size=n_train`** no pipeline de treino — shuffle completo a cada época.
3. **`class_weight`** via `sklearn.utils.class_weight.compute_class_weight` — compensa o desbalanceamento entre classes.
4. **EfficientNetB0 com transfer learning** — modelo principal para resultado forte (duas fases: feature extraction + fine-tuning).

---

## Tecnologias

| Biblioteca | Uso |
|---|---|
| TensorFlow / Keras | Construção e treinamento dos modelos |
| NumPy | Operações numéricas e split estratificado |
| Matplotlib | Visualizações |
| Seaborn | Matriz de confusão |
| scikit-learn | Classification report, confusion matrix, class_weight |
| Pandas | Tabela comparativa de resultados |

---

## Estrutura do Projeto

```
projeto-3-cnns-caiosimoes-lab/
├── notebooks/
│   └── projeto_cnn_eurosat_v2.ipynb   ← notebook principal
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Metodologia

1. **Download do dataset** via Zenodo (~90 MB) e extração
2. **Split estratificado 80/10/10** por classe + shuffle global com `shuffle_pairs()`
3. **Distribuição verificada** com `np.bincount` (sem iterar o dataset)
4. **`class_weight`** calculado para compensar desbalanceamento
5. **Pipeline CNN do zero:** `normalize → cache → shuffle(n_train) → augment → batch → prefetch`
6. **Pipeline Transfer Learning:** `load_128x128_float32 → shuffle → batch → augment → prefetch`
7. **Treinamento de três modelos:**
   - Baseline CNN: 3 blocos conv-BN-pool + GlobalAvgPool + Dense
   - CNN Inception-like: stem + 3 blocos Inception + GlobalAvgPool + Dense
   - EfficientNetB0: Fase 1 (cabeça) + Fase 2 (fine-tuning últimas camadas)
8. **Callbacks:** EarlyStopping + ReduceLROnPlateau
9. **Avaliação:** acurácia, macro-F1, weighted-F1, matriz de confusão, classification report, análise de erros

---

## Arquitetura CNN — Inception-like

### Adaptações em relação à GoogLeNet Original

| Aspecto | GoogLeNet (original) | Nossa versão |
|---|---|---|
| Entrada | 224×224 (ImageNet) | 64×64 (EuroSAT) |
| Stem | Conv 7×7, stride 2 | Conv 3×3 (mais leve) |
| Blocos Inception | 9 | 3 |
| Classificador auxiliar | Sim | **Não** — desnecessário em redes menos profundas |
| BatchNormalization | Não | Sim (melhoria pós-GoogLeNet) |

---

## Arquitetura EfficientNetB0 — Transfer Learning

| Fase | Configuração | Épocas | LR |
|---|---|---|---|
| Fase 1 — Feature extraction | Base congelada, treina só a cabeça | até 10 | 1e-3 |
| Fase 2 — Fine-tuning | Descongela camadas > índice 150, BN sempre congelada | até 15 | 1e-5 |

---

## Como Executar

### Opção 1 — Google Colab (recomendado)

1. Abra o Colab: [colab.research.google.com](https://colab.research.google.com)
2. Faça upload do arquivo `notebooks/projeto_cnn_eurosat_v2.ipynb`
3. Ative a GPU: `Editar → Configurações do notebook → Acelerador de hardware → GPU T4`
4. Execute todas as células em ordem (`Ambiente de execução → Executar tudo`)
5. O notebook baixa o EuroSAT RGB (~90 MB) automaticamente do Zenodo

### Opção 2 — Ambiente Local

```bash
git clone https://github.com/caiosimoes-lab/projeto-3-cnns-caiosimoes-lab.git
cd projeto-3-cnns-caiosimoes-lab
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter notebook notebooks/projeto_cnn_eurosat_v2.ipynb
```

> **Nota:** Sem GPU, o treinamento será muito mais lento. Use `EPOCHS = 5` para teste rápido.

---

## Resultados Obtidos

Treinamento realizado no Google Colab com GPU T4 — `EPOCHS=20` para os modelos do zero e até `10 + 15` épocas para o EfficientNetB0 (Fase 1 + Fase 2 com `EarlyStopping`).

| Modelo | Params Treináveis | Test Acc (%) | Macro F1 (%) | Weighted F1 (%) | Best Val Acc (%) |
|---|---|---|---|---|---|
| Baseline CNN | 129.290 | 90,04 | 89,70 | 89,87 | 89,67 |
| CNN Inception-like | 330.418 | 94,04 | 93,96 | 94,06 | 93,30 |
| EfficientNetB0 Fase 1 | 12.810 | 94,44 | 94,30 | 94,45 | 94,41 |
| **EfficientNetB0 FT** | **2.050.330** | **96,15** | **96,04** | **96,15** | **96,19** |

> **Destaque:** O EfficientNetB0 com fine-tuning classificou corretamente **2.596 de 2.700 imagens de teste** — apenas 104 erros no conjunto completo (taxa de erro: 3,85%). O gráfico de imagens incorretas no notebook exibe uma amostra visual representativa desses 104 casos.

**Classes com maior dificuldade:** `HerbaceousVegetation` × `Pasture` e `AnnualCrop` × `PermanentCrop` — pares visualmente similares na resolução 128×128 px.

**Classes melhor classificadas:** `SeaLake`, `Forest` e `Industrial` — padrões visuais altamente distintos facilitam a discriminação.

---

## Validação de Confiabilidade

Medidas aplicadas para garantir que os resultados sejam reprodutíveis, sem vazamento de dados e representativos do desempenho real:

| # | Validação | Descrição |
|---|---|---|
| 1 | **Split estratificado por classe** | Cada classe contribui com exatamente 80/10/10% para treino/val/teste |
| 2 | **`shuffle_pairs()`** | Shuffle global após o split evita batches agrupados por classe |
| 3 | **Interseção zero entre splits** | Célula de validação verifica `set(train) ∩ set(val) = ∅` e `set(train) ∩ set(test) = ∅` |
| 4 | **`buffer_size=n_train`** | Shuffle completo a cada época no pipeline de treino (sem leakage por ordem) |
| 5 | **`class_weight` via sklearn** | `compute_class_weight('balanced')` — compensa desbalanceamento de forma padronizada |
| 6 | **`EarlyStopping(restore_best_weights=True)`** | Pesos do melhor epoch de validação são restaurados antes da avaliação final |
| 7 | **`np.bincount`** | Distribuição de classes verificada sem iterar o dataset (acesso direto às listas) |
| 8 | **Avaliação no conjunto de teste** | Métricas finais calculadas em split nunca visto durante treino ou validação |
| 9 | **Predições Fase 1 coletadas antes do fine-tuning** | `y_pred_eff1` coletado imediatamente após Fase 1, antes do `base_model.trainable = True` |

---

## Principais Aprendizados

1. **Módulos Inception** capturam padrões em múltiplas escalas — redes do zero alcançaram 90,04% (Baseline) e 94,04% (Inception-like), demonstrando validade educacional mesmo com limitações estruturais.
2. **Transfer learning com EfficientNetB0** supera os modelos do zero por ampla margem — Fase 1 (base congelada): 94,44%; Fase 2 (fine-tuning): **96,15%** (2.596/2.700 acertos).
3. **Shuffle global após split estratificado** (`shuffle_pairs()`) é essencial: sem ele, batches agrupados por classe causavam colapso de predição (~21–32%) na primeira versão.
4. **`class_weight`** é fundamental para lidar com desbalanceamento, mesmo moderado (razão 1,50×) — sem ele, classes sub-representadas como `Pasture` tendem a ser ignoradas.
5. **BatchNormalization deve permanecer congelada** durante fine-tuning para preservar as estatísticas pré-treinadas do ImageNet.

---

## Limitações

- **Hiperparâmetros manuais:** `FINE_TUNE_AT`, `BATCH_SIZE`, `LEARNING_RATE` e taxa de dropout foram definidos manualmente, sem busca automática (Keras Tuner / Optuna).
- **Épocas (modelos do zero):** Com `EPOCHS=20`, Baseline e Inception-like podem não ter atingido plateau completo — resultados 90–94% são sólidos, mas 30–50 épocas trariam curvas de convergência mais estáveis.
- **Interpretabilidade:** Sem Grad-CAM para visualizar as regiões de ativação que motivam cada predição.
- **Generalização de sensor:** Modelo treinado exclusivamente em imagens Sentinel-2 RGB — desempenho em outros sensores (Landsat, PlanetScope) ou condições atmosféricas diferentes não garantido.
- **Inferência fora do domínio:** A função `predict_from_path` sempre retorna uma das 10 classes EuroSAT — imagens sem relação com uso do solo produzem predições sem significado físico.

---

## Próximos Passos (experimentos futuros)

O resultado principal — **96,15% de acurácia** com EfficientNetB0 fine-tuning — é considerado forte para o domínio EuroSAT RGB. Os itens abaixo são experimentos opcionais para quem quiser expandir o projeto:

1. **Grad-CAM:** Visualizar quais regiões de cada imagem influenciam a predição — especialmente útil para os pares difíceis `HerbaceousVegetation`/`Pasture`.
2. **Mais épocas (modelos do zero):** Treinar Baseline e Inception com 30–50 épocas para convergência mais estável.
3. **Fine-tuning mais profundo:** Reduzir `FINE_TUNE_AT` para 150–170 com regularização maior, adaptando mais camadas ao domínio de satélite.
4. **Outros backbones:** Comparar com MobileNetV2 (mais leve) e EfficientNetB3 (maior precisão).
5. **EuroSAT multiespectral:** Explorar as 13 bandas espectrais do Sentinel-2, potencialmente melhorando a discriminação de classes de vegetação.
6. **Busca de hiperparâmetros:** Keras Tuner ou Optuna para otimizar `FINE_TUNE_AT`, learning rate, dropout e batch size.

---

## Autor

**Caio Simões**
Projeto acadêmico — disciplina de Deep Learning / Redes Neurais
Repositório: `projeto-3-cnns-caiosimoes-lab`
