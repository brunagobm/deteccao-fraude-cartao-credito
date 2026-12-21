# Detecção de Fraude em Transações de Cartão de Crédito

Projeto desenvolvido no Google Colab em Python (`pandas`, `NumPy`, `scikit-learn`, `XGBoost` e `SHAP`) para identificar transações fraudulentas em um cenário de forte desbalanceamento de classes, avaliando modelos pelas métricas da classe de fraude e interpretando as decisões do modelo.

> **Nota sobre os dados:** O dataset é carregado diretamente no notebook via URL (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`), sem baixar o arquivo `.csv` para o repositório.

---

## 1. O Problema e o Desbalanceamento

A base reúne **284.807 transações** e **31 colunas** (`Time`, `V1`–`V28`, `Amount` e `Class`), sem valores nulos. Apenas **492 transações** são fraude (`Class = 1`, cerca de **0,173%**), enquanto **284.315** são normais (`Class = 0`, cerca de **99,83%**).

Em um problema tão desbalanceado, a **acurácia engana**: um classificador que marcasse todas as transações como normais alcançaria cerca de **99,83%** de acurácia sem detectar nenhuma fraude. Por isso, o foco da avaliação está na classe `1` (fraude):

* **Recall:** mede a proporção de fraudes reais que o modelo conseguiu identificar.
* **Precisão:** mede a proporção de alertas de fraude que de fato eram fraudes (evitando excesso de bloqueios ou análises falsas).
* **F1-score:** equilíbrio harmônico entre precisão e recall na classe minoritária.
* **Curva Precisão–Recall:** mais informativa que a curva ROC quando a classe positiva é muito rara, pois evidencia o custo em precisão à medida que o recall aumenta.

---

## 2. Preparação dos Dados

* **Transformação de `Amount`:** criação da variável `Amount_log` com `np.log1p(Amount)` para reduzir a assimetria dos valores monetários.
* **Divisão estratificada:** separação em treino e teste (`test_size=0.2`, `random_state=42`) com `stratify=y` para preservar a proporção de fraudes em ambos os conjuntos (**394 fraudes no treino** e **98 fraudes no teste**, em um total de **56.962 transações** no teste).
* **Padronização e `Pipeline`:** uso de `ColumnTransformer` aplicando `StandardScaler` em `Time` e `Amount_log` e mantendo `V1`–`V28` (já transformadas por PCA) dentro de um `Pipeline`, evitando vazamento de dados entre treino e teste.

---

## 3. Comparação dos Modelos

No conjunto de teste (**98 fraudes** em **56.962 transações**), com limiar padrão de `0,5`, os resultados na classe de fraude (`1`) foram:

| Modelo | Recall (Fraude) | Precisão (Fraude) | F1-score (Fraude) | PR-AUC (AP) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Regressão Logística (Baseline)** | 0,6429 | 0,8289 | 0,7241 | 0,73 | 0,96 |
| **Random Forest (`class_weight="balanced"`)** | 0,7653 | 0,9494 | 0,8475 | 0,86 | 0,97 |
| **XGBoost (`scale_pos_weight`)** | 0,8571 | 0,5217 | 0,6486 | 0,85 | 0,98 |

* **Regressão Logística** serviu como baseline rápido com boa precisão (0,8289), mas recall mais moderado (0,6429).
* **Random Forest (`balanced`)** apresentou o melhor equilíbrio entre recall (0,7653), precisão (0,9494) e F1-score (0,8475), além da maior área sob a curva Precisão–Recall (0,86).
* **XGBoost** obteve recall mais alto no limiar de `0,5` (0,8571), porém com mais falsos positivos (precisão de 0,5217 e F1 de 0,6486).

---

## 4. Limiar de Decisão e Explicabilidade com SHAP

### Ajuste do limiar de decisão (`0,5` vs. `0,3`)
* **Random Forest (`balanced`):** ao reduzir o limiar de `0,5` para `0,3`, o **recall** subiu de **0,7653** para **0,8367**, mantendo a **precisão** elevada (**0,9318**) e elevando o **F1-score** para **0,8817**.
* **XGBoost:** ao baixar o limiar de `0,5` para `0,3`, o **recall** passou de **0,8571** para **0,8673**, mas a **precisão** caiu para **0,3632** (F1 de **0,5120**). Após o `GridSearchCV` com foco em recall e limiar `0,3` no teste, o **recall** atingiu **0,9082**, com **precisão** de **0,1107** e **F1-score** de **0,1973** — ilustrando na prática o trade-off entre capturar quase todas as fraudes e aumentar o volume de alertas falsos.

### O que o SHAP mostrou
O gráfico de resumo do **SHAP** indicou maior impacto global das variáveis transformadas por PCA como `V14`, `V4`, `V10` e `V12` (seguidas por outras componentes como `V8`, `V11`, `V26`, `V18` e `V7`), além de contribuições de `Amount_log` e `Time`. Como `V1`–`V28` são componentes de PCA por confidencialidade, a análise foca na direção e magnitude do impacto de cada feature na pontuação de risco do modelo.

---

## 5. O Que Eu Mudei em Relação à Aula

* Estruturei o pré-processamento com `ColumnTransformer` dentro de `Pipeline` aplicando `StandardScaler` especificamente em `Time` e `Amount_log` após a divisão estratificada.
* Comparei explicitamente o efeito de alterar o limiar de `0,5` para `0,3` tanto no Random Forest quanto no XGBoost, documentando o impacto no F1 e nos falsos positivos.
* *[Opcional: adicione aqui se você testou undersampling/oversampling, alterou a grade do `GridSearchCV` ou criou novas variáveis].*
