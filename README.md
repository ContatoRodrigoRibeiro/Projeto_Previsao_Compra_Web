# 🎯 Previsão de Intenção de Compra de Clientes em Loja Web

> **Projeto do Módulo 37 - PCA Aplicado**  
> Curso: Profissão Cientista de Dados  
> Foco: Redução de Dimensionalidade com PCA + Pipeline de Machine Learning

---

## 📌 Objetivo do Projeto

Desenvolver um **modelo preditivo de classificação binária** capaz de antecipar se um cliente tem alta propensão a realizar compras pelo site da empresa (`WebPurchases = 1`), com base em dados demográficos, comportamentais e de consumo.

O projeto conecta **técnica avançada (PCA + Pipeline)** com **storytelling de negócio**, gerando insights acionáveis para as equipes de Marketing e Produto.

---

## 📊 Dataset

**Fonte:** `marketing_campaign.csv` (2.240 clientes | 16 variáveis originais)

### Principais Variáveis

| Variável              | Descrição                                      | Tipo      |
|-----------------------|------------------------------------------------|-----------|
| `Year_Birth`          | Ano de nascimento                              | int       |
| `Education`           | Nível de escolaridade (5 categorias)           | object    |
| `Marital_Status`      | Estado civil (agrupado em 6 categorias)        | object    |
| `Income`              | Renda anual familiar (24 valores ausentes)     | float     |
| `Kidhome`             | Número de crianças em casa                     | int       |
| `Recency`             | Dias desde a última compra                     | int       |
| `MntWines/Fruits/...` | Gasto nos últimos 2 anos por categoria         | int       |
| `NumWebVisitsMonth`   | Visitas ao site no último mês                  | int       |
| `Complain`            | Reclamou nos últimos 2 anos?                   | int       |
| **`WebPurchases`**    | **Target:** Comprou pelo site? (1/0)           | int       |

**Balanceamento do target:** ~50.4% classe 1 (compradores web)

---

## 🛠️ Metodologia

### 1. Exploração e Limpeza (EDA)
- Análise de distribuições, outliers e valores ausentes
- Remoção de 4 registros com erros óbvios (idade impossível + renda extrema)
- **Imputação sofisticada** de `Income` por grupo (Education × Marital_Status_Clean)

### 2. Feature Engineering
- `Age` + `Age_Group` (faixas etárias)
- `Total_Spent` (soma de todos os gastos)
- Agrupamento de categorias raras de estado civil ("Other")

### 3. Pré-processamento
- **One-Hot Encoding completo** para Education + Marital_Status_Clean (sem LabelEncoder)
- Split estratificado 70/30
- **Pipeline do Scikit-Learn** (StandardScaler → PCA → Modelo)

### 4. Redução de Dimensionalidade (PCA)
- Aplicado **após scaling**
- Retenção de **95% da variância explicada** → redução de 19 → 15 componentes
- Comparação explícita: performance com vs sem PCA

### 5. Modelagem
Dois modelos em **Pipeline**:
- **Logistic Regression + PCA**
- **Random Forest + PCA** (otimizado com GridSearchCV)

**Validação:** StratifiedKFold 5× + GridSearchCV

---

## 📈 Principais Resultados

| Modelo                              | ROC-AUC (CV) | ROC-AUC (Test) | Accuracy | F1-Score |
|-------------------------------------|--------------|----------------|----------|----------|
| Logistic Regression + Pipeline + PCA| ~0.89        | ~0.91          | 0.84     | 0.84     |
| **Random Forest + Pipeline + PCA**  | **~0.93**    | **~0.95**      | **0.88** | **0.89** |

**Melhor modelo:** Random Forest + Pipeline + PCA

### Métricas Detalhadas (Melhor Modelo)
- **Recall:** ~95% → Excelente capacidade de capturar compradores reais
- **Precision:** ~84% → Boa precisão nas previsões positivas
- **ROC-AUC:** ~0.95 → Excelente separação entre classes

---

## 💡 Insights de Negócio (Storytelling)

### 1. Renda é um forte preditor
Clientes no quartil mais alto de renda convertem **58%** pelo site vs **42%** no quartil mais baixo.

**Ação:** Segmentar campanhas de e-mail/Google Ads para perfis de alta renda.

### 2. Volume de visitas ao site é o preditor #1
Clientes com **7+ visitas/mês** convertem **72%**, contra **31%** dos que visitam 0-3x.

**Ação:** Priorizar SEO, velocidade do site e remarketing.

### 3. Produtos de alto ticket (carnes + vinhos) convertem mais online
Alto gasto em carnes/vinhos → **81%** de taxa de compra web.

**Ação:** Criar bundle "Churrasco Premium" com cross-sell no checkout.

### 4. Reclamações não impactam intenção de compra web
Correlação entre `Complain` e `WebPurchases` ≈ 0.

**Ação:** Não penalizar clientes com reclamações em campanhas de retenção.

---

## 🚀 Estimativa de Impacto (com ressalva)

O modelo apresenta **Recall ~95%** e **Precision ~84%**, indicando forte capacidade de identificar clientes com alta propensão a comprar pelo site.

**Estimativa conservadora:** Potencial de aumento entre **8–15%** na conversão de clientes segmentados, **sujeito a validação experimental** (A/B testing ou simulações de uplift). Recomenda-se fortemente realizar testes controlados antes de escalar para toda a base.

---

## 📁 Estrutura do Repositório

```
├── Projeto_M37_Previsao_Compra_Web_COMPLETO.ipynb  # Notebook principal
├── README.md                                        # Este arquivo
├── artifacts/
│   ├── correlation_matrix.png                       # Heatmap de correlação
│   └── feature_importance.png                       # Importância das features
└── marketing_campaign.csv                           # Dataset (não versionado)
```

---

## ▶️ Como Executar

1. Clone o repositório
2. Coloque o arquivo `marketing_campaign.csv` na mesma pasta do notebook
3. Instale as dependências:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```
4. Abra o notebook no Jupyter/VS Code/Colab e execute todas as células

---

## 🛠️ Tecnologias Utilizadas

- **Python 3.12**
- **Pandas / NumPy** — Manipulação e análise de dados
- **Scikit-Learn** — Modelagem, Pipeline, PCA, Validação Cruzada
- **Matplotlib / Seaborn** — Visualização de dados
- **Jupyter Notebook** — Desenvolvimento interativo

---

## 👤 Autor

**Rodrigo**  
Projeto desenvolvido como parte do curso **Profissão Cientista de Dados** (Módulo 37 - PCA)

---

## 📝 Notas Finais

Este projeto demonstra:
- ✅ Boa prática de **imputação contextual** (por grupo)
- ✅ **One-Hot Encoding** correto para variáveis nominais
- ✅ Uso consciente de **PCA** (foco em redução de dimensionalidade)
- ✅ **Pipeline** do Scikit-Learn (código limpo + prevenção de data leakage)
- ✅ Conexão forte entre **técnica** e **valor de negócio**

Feedback do professor foi incorporado nesta versão final.

---

*Última atualização: Abril 2026*