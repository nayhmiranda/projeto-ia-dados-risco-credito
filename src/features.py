import numpy as np
import pandas as pd


def criar_comprometimento_renda(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria a variável numérica 'comprometimento_renda' = (loan_amnt / person_income) * 100,
    evitando divisão por zero e tratando valores nulos de forma segura.
    Função reutilizável tanto no pipeline de treino quanto na API FastAPI.
    """
    df = df.copy()

    loan_amnt = pd.to_numeric(df["loan_amnt"], errors="coerce").fillna(0.0)
    person_income = pd.to_numeric(df["person_income"], errors="coerce")

    df["comprometimento_renda"] = np.where(
        (person_income.notna()) & (person_income > 0),
        (loan_amnt / person_income) * 100,
        0.0,
    )
    return df