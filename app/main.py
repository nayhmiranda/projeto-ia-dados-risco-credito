from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import CreditoInput, CreditoOutput
from src.features import criar_comprometimento_renda

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "modelo_credito.joblib"

app = FastAPI(
    title="API de Risco de Crédito — SCTEC IA com Dados",
    description="Predição de inadimplência com Pipeline Scikit-Learn (Zero Data Leakage) e calibração financeira de threshold.",
    version="1.0.0",
)

# Carregamento do artefato na inicialização
try:
    artefato = joblib.load(MODEL_PATH)
    pipeline = artefato["pipeline"]
    threshold = float(artefato["threshold"])
    model_name = artefato.get("model_name", "RandomForestClassifier")
except Exception as e:
    artefato = None
    pipeline = None
    threshold = 0.35
    model_name = f"Erro ao carregar modelo: {e}"


@app.get("/health")
def health_check():
    return {
        "status": "ok" if pipeline is not None else "error",
        "modelo": model_name,
        "threshold": threshold,
    }


@app.post("/predict", response_model=CreditoOutput)
def predict(dados: CreditoInput):
    if pipeline is None:
        raise HTTPException(status_code=500, detail="Modelo não carregado na inicialização.")

    # Monta DataFrame e aplica a mesma função de Feature Engineering do treino
    df_input = pd.DataFrame([dados.model_dump()])
    df_input = criar_comprometimento_renda(df_input)

    prob = float(pipeline.predict_proba(df_input)[0, 1])
    comprometimento = round(float(df_input["comprometimento_renda"].iloc[0]), 2)

    if prob >= threshold:
        classificacao = "ALTO RISCO (Inadimplência Provável)"
        acao = "Recusar crédito ou exigir garantias adicionais / revisão manual."
    else:
        classificacao = "BAIXO RISCO (Adimplente Provável)"
        acao = "Aprovar solicitação dentro das condições padrão."

    return CreditoOutput(
        probabilidade_inadimplencia=round(prob, 4),
        threshold_utilizado=threshold,
        classificacao_risco=classificacao,
        acao_recomendada=acao,
        comprometimento_renda_pct=comprometimento,
    )