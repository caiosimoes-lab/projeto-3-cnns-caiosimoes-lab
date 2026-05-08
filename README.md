# Classificação de Imagens de Satélite com CNNs

**Análise de uso e cobertura do solo com Redes Neurais Convolucionais — EuroSAT RGB**

---

## Resumo

Projeto acadêmico que aplica CNNs à classificação automática de imagens do satélite Sentinel-2 (ESA), identificando 10 tipos de uso e cobertura do solo. São implementadas e comparadas três abordagens: uma **Baseline CNN** simples, uma **CNN Inception-like** (ambas treinadas do zero), e um **EfficientNetB0 com transfer learning** (modelo principal). A análise inclui Grad-CAM para interpretabilidade, análise quantitativa de erros e análise de confiança nas predições.

---

## Objetivo

Treinar, avaliar e comparar arquiteturas CNN em diferentes regimes de aprendizado — do zero e com transfer learning — para classificação multiclasse de imagens de satélite usando o dataset **EuroSAT RGB**, aplicando conceitos de convolução, pooling, módulos Inception, data augmentation, class_weight, regularização, avaliação rigorosa e interpretabilidade via Grad-CAM.

## Dataset

**EuroSAT RGB** — imagens do satélite Sentinel-2 (ESA)

| Característica | Detalhe |
|---|---|
| Total de imagens | 27.000 |
| Tamanho | 64×64 pixels, 3 canais (RGB) |
| Classes | 10 tipos de uso do solo |
| Balanceamento | Desbalanceamento moderado — razão 1,50× (Pasture: 2.000 imgs; maior grupo: 3.000 imgs) |
| Divisão | 80% treino / 10% validação / 10% teste (estratificado por classe) |
| Acesso | Download direto do Zenodo — sem login, sem token |
| Fonte | [zenodo.org/records/7711810](https://zenodo.org/records/7711810) |

**Distribuição por classe:**

| Classe | Imagens | Classe | Imagens |
|---|---|---|---|
| AnnualCrop | 3.000 | Pasture | 2.000 |
| Forest | 3.000 | PermanentCrop | 2.500 |
| HerbaceousVegetation | 3.000 | Residential | 3.000 |
| Highway | 2.500 | River | 2.500 |
| Industrial | 2.500 | SeaLake | 3.000 |
| **Total** | | | **27.000** |

---

## Diagnóstico da Primeira Versão

Na primeira execução os modelos apresentaram ~21% e ~32% de acurácia — quase aleatório. Causas identificadas e corrigidas:

| Problema | Correção |
|---|---|
| Split estratificado sem shuffle global — batches agrupados por classe | `shuffle_pairs()` aplicado após o split |
| Sem compensação de desbalanceamento | `class_weight` via `compute_class_weight('balanced')` |
| `buffer_size` insuficiente no shuffle | `buffer_size=n_train` (tamanho completo do treino) |

---

## Tecnologias

| Biblioteca | Uso |
|---|---|
| TensorFlow / Keras | Construção e treinamento dos modelos |
| NumPy | Operações numéricas e split estratificado |
| Matplotlib | Visualizações, Grad-CAM e análise de confiança |
| Seaborn | Matriz de confusão |
| scikit-learn | Classification report, confusion matrix, class_weight |
| Pandas | Tabelas comparativas de resultados |

---

## Estrutura do Projeto

```
projeto-3-cnns-caiosimoes-lab/
├── notebooks/
│   └── projeto_cnn_eurosat.ipynb   ← notebook principal (72 células)
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Metodologia

1. **Download do dataset** via Zenodo (~90 MB) e extração automática
2. **Split estratificado 80/10/10** por classe + `shuffle_pairs()` para shuffle global
3. **Verificação de interseção zero** entre splits (sem data leakage)
4. **`class_weight`** calculado com `sklearn.compute_class_weight('balanced')`
5. **Pipeline CNN do zero:** `normalize → cache → shuffle(n_train) → augment → batch → prefetch`
6. **Pipeline Transfer Learning:** `load_128×128_float32 → shuffle → batch → augment → prefetch`
7. **Treinamento de três modelos** com EarlyStopping e ReduceLROnPlateau
8. **Avaliação:** acurácia, macro-F1, weighted-F1, matriz de confusão, classification report
9. **Análise de erros:** pares de confusão quantificados + análise de confiança (histograma + boxplot)
10. **Grad-CAM:** interpretabilidade para acertos e erros do EfficientNetB0
11. **Comparação final:** eficiência por parâmetro treinável entre os 4 modelos

---

## Arquitetura CNN Inception-like

### Adaptações em relação à GoogLeNet original

| Aspecto | GoogLeNet (original) | Nossa versão |
|---|---|---|
| Entrada | 224×224 (ImageNet) | 64×64 (EuroSAT) |
| Stem | Conv 7×7, stride 2 | Conv 3×3 (mais leve) |
| Blocos Inception | 9 | 3 |
| Classificador auxiliar | Sim | **Não** — desnecessário em redes menos profundas |
| BatchNormalization | Não | Sim (melhoria pós-GoogLeNet) |

---

## Arquitetura EfficientNetB0 — Transfer Learning

| Fase | Configuração | LR | Descrição |
|---|---|---|---|
| Fase 1 — Feature extraction | Base congelada, treina só a cabeça (~12.810 params) | 1e-3 | Convergência rápida e estável |
| Fase 2 — Fine-tuning | Descongela camadas > índice **200**, BN sempre congelada (~2,05M params) | 1e-5 | Adapta features ao domínio de satélite |

> **`FINE_TUNE_AT=200`:** libera ~37 camadas brutas do EfficientNetB0 (~237 total). Com BatchNormalization sempre recongelada, resultam ~20–25 camadas efetivamente treináveis.

---

## Como Executar

### Google Colab (recomendado)

1. Acesse [colab.research.google.com](https://colab.research.google.com)
2. Faça upload de `notebooks/projeto_cnn_eurosat.ipynb`
3. Ative GPU: `Editar → Configurações do notebook → Acelerador → GPU T4`
4. Execute tudo: `Ambiente de execução → Executar tudo`
5. O notebook baixa o EuroSAT RGB (~90 MB) automaticamente do Zenodo

### Ambiente Local

```bash
git clone https://github.com/caiosimoes-lab/projeto-3-cnns-caiosimoes-lab.git
cd projeto-3-cnns-caiosimoes-lab
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac
pip install -r requirements.txt
jupyter notebook notebooks/projeto_cnn_eurosat.ipynb
```

---

## Resultados

Treinamento realizado no Google Colab com GPU Tesla T4 — `EPOCHS=20` para modelos do zero, até `10 + 15` épocas para EfficientNetB0.

| Modelo | Params Treináveis | Test Acc | Macro F1 | Weighted F1 | Best Val |
|---|---|---|---|---|---|
| Baseline CNN | 129.290 | 90,04% | 89,70% | 89,87% | 89,67% |
| CNN Inception-like | 330.418 | 94,04% | 93,96% | 94,06% | 93,30% |
| EfficientNetB0 Fase 1 | 12.810 | 94,44% | 94,30% | 94,45% | 94,41% |
| **EfficientNetB0 FT** | **2.050.330** | **96,15%** | **96,04%** | **96,15%** | **96,19%** |

**Destaque:** O EfficientNetB0 com fine-tuning classificou corretamente **2.596 de 2.700 imagens de teste** — apenas 104 erros (taxa de erro: 3,85%).

**Classes mais difíceis:** `HerbaceousVegetation` ↔ `Pasture` · `AnnualCrop` ↔ `PermanentCrop`
> Ambos os pares compartilham textura visual similar na resolução 128×128px — a distinção exigiria informação temporal ou espectral adicional.

**Classes melhor classificadas:** `SeaLake` · `Forest` · `Industrial`
> Padrões visuais altamente distintos facilitam a discriminação.

### Eficiência por Parâmetro

| Modelo | Params Treináveis | Test Acc | Acc / 1M params |
|---|---|---|---|
| Baseline CNN | 129.290 | 90,04% | ~696 |
| CNN Inception-like | 330.418 | 94,04% | ~284 |
| **EfficientNetB0 Fase 1** | **12.810** | **94,44%** | **~7.372** |
| EfficientNetB0 FT | 2.050.330 | 96,15% | ~46,9 |

> **EfficientNetB0 Fase 1** tem a maior eficiência por parâmetro: 94,44% com apenas ~12.800 parâmetros treináveis — demonstração direta do poder do transfer learning.

### Contextualização com a Literatura

| Modelo | Acurácia | Fonte |
|---|---|---|
| ResNet-50 (fine-tuning) | ~98,6% | Helber et al., 2019 (paper original EuroSAT) |
| EfficientNetB0 (benchmarks públicos) | ~94–97% | Benchmarks EuroSAT RGB |
| **EfficientNetB0 FT (este projeto)** | **96,15%** | Este notebook |
| CNNs do zero (literatura) | ~85–92% | Variável por arquitetura |

> **96,15%** está dentro do range reportado na literatura para EuroSAT RGB com backbones similares. A diferença em relação ao ResNet-50 (~2,5 p.p.) é esperada: EfficientNetB0 é mais leve e os hiperparâmetros não foram otimizados sistematicamente.

---

## Interpretabilidade — Grad-CAM

O notebook inclui análise via **Grad-CAM** (Selvaraju et al., 2017) aplicada ao EfficientNetB0 com fine-tuning. A camada alvo é `top_conv` — a última camada convolucional antes do `GlobalAveragePooling2D`.

- **Acertos:** ativação concentrada sobre a textura ou estrutura característica da classe
- **Erros:** ativação em regiões igualmente presentes nas duas classes confundidas — confirmando que os erros decorrem de ambiguidade visual real, não de falha estrutural do modelo

---

## Validação de Confiabilidade

| # | Validação | Resultado |
|---|---|---|
| 1 | Split estratificado por classe | Proporção 80/10/10 preservada em cada classe |
| 2 | `shuffle_pairs()` | Batches globalmente embaralhados — sem agrupamento por classe |
| 3 | Interseção zero entre splits | `train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅` |
| 4 | `buffer_size=n_train` | Shuffle completo a cada época |
| 5 | `class_weight='balanced'` | Desbalanceamento 1,50× compensado |
| 6 | `EarlyStopping(restore_best_weights=True)` | Pesos do melhor epoch de validação restaurados |
| 7 | Predições Fase 1 coletadas antes do fine-tuning | `y_pred_eff1` registrado com pesos congelados |
| 8 | Avaliação exclusiva no conjunto de teste | Sem contaminação treino/validação |
| 9 | Análise de confiança (histograma + boxplot) | Distribuição de softmax nos acertos vs. erros |

---

## Principais Aprendizados

1. **Módulos Inception** capturam padrões em múltiplas escalas — 94,04% vs. 90,04% do Baseline demonstra o ganho real da arquitetura.
2. **Transfer learning com EfficientNetB0** supera os modelos do zero por ampla margem — 96,15% com fine-tuning.
3. **Shuffle global após split estratificado** é essencial: sem `shuffle_pairs()`, batches agrupados por classe causaram colapso (~21–32%) na primeira versão.
4. **`class_weight`** é fundamental mesmo com desbalanceamento moderado (1,50×).
5. **BatchNormalization deve permanecer congelada** durante fine-tuning para preservar as estatísticas do ImageNet.
6. **Grad-CAM confirma** que os erros concentram-se em pares visualmente similares — não em falhas estruturais do modelo.

---

## Limitações

- **Hiperparâmetros manuais:** `FINE_TUNE_AT`, dropout e learning rate definidos sem busca automática (Keras Tuner / Optuna).
- **Épocas dos modelos do zero:** `EPOCHS=20` pode não ter atingido plateau completo — 30–50 épocas trariam convergência mais estável.
- **Interpretabilidade parcial:** Grad-CAM implementado somente para EfficientNetB0. Extensão natural: aplicar ao Baseline e Inception-like.
- **Generalização de sensor:** Modelo treinado exclusivamente em Sentinel-2 RGB — desempenho em outros sensores não garantido.

---

## Próximos Passos

1. ✅ **Grad-CAM para EfficientNetB0** — implementado na seção 10.4. Extensão: aplicar ao Baseline e Inception-like.
2. **Mais épocas** — Baseline e Inception com 30–50 épocas para convergência mais estável.
3. **Fine-tuning mais profundo** — `FINE_TUNE_AT` entre 150–170 com mais regularização.
4. **Outros backbones** — MobileNetV2 (mais leve) e EfficientNetB3 (maior precisão).
5. **EuroSAT multiespectral** — 13 bandas Sentinel-2, potencial para resolver `HerbaceousVegetation` vs. `Pasture`.
6. **Busca de hiperparâmetros** — Keras Tuner ou Optuna para otimização sistemática.

---

## Referências

- Helber, P. et al. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*. IEEE Journal of Selected Topics in Applied Earth Observations.
- Tan, M. & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
- Szegedy, C. et al. (2014). *Going Deeper with Convolutions*. CVPR 2015.
- Selvaraju, R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks*. ICCV.

---

## Autor

**Caio Simões** — Projeto acadêmico · Disciplina de Deep Learning / Redes Neurais
