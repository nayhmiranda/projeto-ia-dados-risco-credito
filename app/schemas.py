from typing import Literal, Optional
from pydantic import BaseModel, Field


class CreditoInput(BaseModel):
    person_age: int = Field(..., ge=18, le=100, examples=[28])
    person_income: float = Field(..., gt=0, examples=[55000.0])
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"] = Field(..., examples=["RENT"])
    person_emp_length: Optional[float] = Field(None, ge=0, le=60, examples=[4.0])
    loan_intent: Literal[
        "PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"
    ] = Field(..., examples=["PERSONAL"])
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"] = Field(..., examples=["C"])
    loan_amnt: float = Field(..., gt=0, examples=[12000.0])
    loan_int_rate: Optional[float] = Field(None, ge=0, examples=[13.49])
    loan_percent_income: float = Field(..., ge=0, le=1, examples=[0.22])
    cb_person_default_on_file: Literal["Y", "N"] = Field(..., examples=["N"])
    cb_person_cred_hist_length: int = Field(..., ge=0, examples=[5])


class CreditoOutput(BaseModel):
    probabilidade_inadimplencia: float
    threshold_utilizado: float
    classificacao_risco: str
    acao_recomendada: str
    comprometimento_renda_pct: float