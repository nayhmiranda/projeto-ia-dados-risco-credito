# Predição de Risco de Crédito — Ciclo Completo de Dados & API FastAPI

Projeto avaliativo final do programa **SCTEC Aperfeiçoar — Integração de IA com Dados**. A solução cobre todo o ciclo de vida de Machine Learning em produção: Análise Exploratória (EDA), limpeza estatística sem *Data Leakage*, Engenharia de Atributos reutilizável, comparação de modelos com controle de *overfitting*, calibração financeira de *threshold* e deploy via API REST com FastAPI.

---

## 1. Contexto e Objetivo de Negócio (Opção A — Risco de Crédito)

Uma instituição financeira precisa prever se um solicitante de empréstimo se tornará **inadimplente (`loan_status = 1`)** ou **honrará o pagamento (`loan_status = 0`)**.

- **Falso Negativo (FN — Aprovar um mau pagador):** Erro mais custoso para a operação, pois gera perda direta do capital emprestado (principal + custos de cobrança).
- **Falso Positivo (FP — Negar crédito a um bom pagador):** Gera custo de oportunidade (deixar de lucrar os juros), significativamente inferior à perda do capital.

---

## 2. Principais Descobertas da EDA & Limpeza (Zero Data Leakage)

- **Dimensões iniciais:** 32.581 registros e 12 colunas.
- **Desbalanceamento do alvo:** 78,2% adimplentes (`0`) vs. 21,8% inadimplentes (`1`) — tratado exclusivamente no treino com `class_weight="balanced"`.
- **Duplicadas:** 165 registros idênticos removidos antes do split para evitar vazamento entre treino e teste.
- **Outliers de cadastro:** Removidos 5 registros com `person_age > 100` (idades de 123 e 144 anos) e 2 registros com `person_emp_length > 60` (123 anos de emprego). Rendas altas legítimas foram preservadas.
- **Valores nulos (imputados apenas pós-split via `ColumnTransformer`):**
  - `person_emp_length` (2,75% nulos, assimetria = 2,61): imputação pela **Mediana**.
  - `loan_int_rate` (9,56% nulos, assimetria = 0,21): imputação pela **Média**.

### Dicionário de Dados Atualizado

| Coluna | Tipo | Descrição |
| :--- | :--- | :--- |
| `person_age` | int | Idade do solicitante (anos) |
| `person_income` | int | Renda anual informada |
| `person_home_ownership` | str | Situação residencial (`RENT`, `OWN`, `MORTGAGE`, `OTHER`) |
| `person_emp_length` | float | Tempo de emprego (anos) |
| `loan_intent` | str | Finalidade do empréstimo (`PERSONAL`, `EDUCATION`, `MEDICAL`, etc.) |
| `loan_grade` | str | Classificação de risco do crédito (`A` a `G`) |
| `loan_amnt` | int | Valor solicitado do empréstimo |
| `loan_int_rate` | float | Taxa de juros do empréstimo (%) |
| `loan_percent_income` | float | Razão entre valor do empréstimo e renda |
| `cb_person_default_on_file` | str | Histórico prévio de inadimplência (`Y` ou `N`) |
| `cb_person_cred_hist_length` | int | Tempo de histórico de crédito (anos) |
| **`comprometimento_renda`** *(Nova)* | **float** | **Feature criada em `src/features.py`: `(loan_amnt / person_income) * 100` com proteção contra divisão por zero** |
| `loan_status` *(Alvo)* | int | `0` = Adimplente \| `1` = Inadimplente |

---

## 3. Modelagem, Overfitting e Veredito Final

Foram avaliadas duas famílias de algoritmos com 4 variações de complexidade cada, utilizando split estratificado (80/20) e `Pipeline` com `ColumnTransformer`:

| Família | Melhor Configuração | F1 Treino | F1 Teste | ROC-AUC Teste | Diagnóstico |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Regressão Logística | `C=10.0` | 0,6522 | 0,6497 | 0,8811 | Sem overfitting, mas limitado a relações lineares (*underfitting*) |
| **Random Forest (Campeão)** | **`max_depth=14`** | **0,8996** | **0,8258** | **0,9372** | **Melhor equilíbrio entre poder preditivo e generalização** |
| Random Forest (Overfitting) | `max_depth=None` | 1,0000 | 0,8318 | 0,9360 | Decorou 100% do treino (gap de ~0,17) com queda de AUC no teste |

### Calibração Financeira de Threshold
O modelo campeão (**Random Forest `max_depth=14`**) foi serializado em `models/modelo_credito.joblib` com **threshold calibrado em `0.35`** (em vez do padrão `0.50`). Essa redução elevou o **Recall de 73,2% para 80,3%**, evitando cerca de **100 aprovações de calote (Falsos Negativos)** na base de teste, mantendo uma Precision saudável de 76,4%.

---

## 4. Estrutura do Projeto

```text
├── app/
│   ├── main.py          # API FastAPI (GET /health e POST /predict)
│   └── schemas.py       # Contratos de entrada/saída com Pydantic
├── data/                # Base bruta e base higienizada
├── models/              # Artefato serializado (modelo_credito.joblib)
├── notebooks/
│   ├── 01_eda_limpeza.ipynb
│   └── 02_modelagem_avaliacao.ipynb
├── src/
│   └── features.py      # Função reutilizável criar_comprometimento_renda()
└── requirements.txt


## 5. Como executar localmente

# 1. Clonar o repositório
git clone [https://github.com/](https://github.com/)<SEU_USUARIO>/projeto-sctec-ia-dados.git
cd projeto-sctec-ia-dados

# 2. Criar e ativar o ambiente virtual
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# 3. Instalar dependências
pip install -r requirements.txt

# 4. Subir a API FastAPI
uvicorn app.main:app --reload

Acesse a documentação interativa (Swagger UI) em: http://127.0.0.1:8000/docs