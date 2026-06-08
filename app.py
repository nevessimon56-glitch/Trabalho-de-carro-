from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from car_price_model import (
    PRICE_COLUMN,
    REFERENCE_YEAR,
    YEAR_COLUMN,
    build_projection_table,
    format_brl,
    generate_demo_dataset,
    prediction_interval,
    train_model,
)


st.set_page_config(
    page_title="Previsor de Preço de Carros",
    page_icon="🚗",
    layout="wide",
)


st.markdown(
    """
    <style>
    .main-title {
        font-size: 3rem;
        font-weight: 850;
        letter-spacing: -0.05em;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #667085;
        font-size: 1.12rem;
        margin-bottom: 1.5rem;
    }
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 52%, #14b8a6 100%);
        color: white;
        padding: 1.6rem 1.8rem;
        border-radius: 1.4rem;
        box-shadow: 0 18px 45px rgba(15, 23, 42, 0.22);
        margin-bottom: 1.5rem;
    }
    .hero p {
        color: rgba(255, 255, 255, 0.86);
        font-size: 1.05rem;
        margin-bottom: 0;
    }
    .insight-card {
        border: 1px solid #e5e7eb;
        border-radius: 1rem;
        padding: 1rem;
        background: #ffffff;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
        min-height: 112px;
    }
    .insight-card strong {
        color: #0f172a;
        display: block;
        font-size: 0.92rem;
        margin-bottom: 0.25rem;
    }
    .insight-card span {
        color: #475467;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_demo_data() -> pd.DataFrame:
    return generate_demo_dataset()


def read_uploaded_data() -> pd.DataFrame | None:
    uploaded_file = st.sidebar.file_uploader(
        "Enviar CSV próprio",
        type=["csv"],
        help="Use colunas como ano/preco, year/price ou ano_fabricacao/valor.",
    )
    if uploaded_file is None:
        return None
    return pd.read_csv(uploaded_file)


def render_metric_cards(artifacts) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Carros no treino", f"{int(artifacts.metrics['linhas'])}")
    col2.metric("R² do modelo", f"{artifacts.metrics['r2']:.3f}")
    col3.metric("Erro médio", format_brl(artifacts.metrics["mae"]))
    col4.metric("Preço médio", format_brl(artifacts.metrics["preco_medio"]))


def render_training_chart(artifacts, selected_year: int) -> None:
    data = artifacts.data.copy()
    years = range(int(artifacts.metrics["ano_min"]), int(artifacts.metrics["ano_max"]) + 1)
    projections = build_projection_table(artifacts, years)
    selected_prediction, _, _ = prediction_interval(artifacts, selected_year)

    fig = px.scatter(
        data,
        x=YEAR_COLUMN,
        y=PRICE_COLUMN,
        color="estado" if "estado" in data.columns else None,
        hover_data=[column for column in ["marca", "quilometragem", "estado"] if column in data],
        labels={
            YEAR_COLUMN: "Ano de fabricação",
            PRICE_COLUMN: "Preço observado (R$)",
            "estado": "Estado",
        },
        title="Dados reais/sintéticos e reta aprendida pelo modelo",
        opacity=0.72,
    )
    fig.add_trace(
        go.Scatter(
            x=projections[YEAR_COLUMN],
            y=projections["previsao"],
            mode="lines",
            name="Regressão Linear",
            line=dict(color="#ef4444", width=4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[selected_year],
            y=[selected_prediction],
            mode="markers",
            name="Sua previsão",
            marker=dict(color="#facc15", size=16, line=dict(color="#0f172a", width=2)),
        )
    )
    fig.update_layout(
        height=520,
        legend_title_text="Legenda",
        margin=dict(l=20, r=20, t=70, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_residual_chart(artifacts) -> None:
    data = artifacts.data.copy()
    data["previsao"] = artifacts.model.predict(data[[YEAR_COLUMN]].to_numpy(dtype=float))
    data["residuo"] = data[PRICE_COLUMN] - data["previsao"]

    fig = px.scatter(
        data,
        x="previsao",
        y="residuo",
        color="estado" if "estado" in data.columns else None,
        labels={
            "previsao": "Preço previsto (R$)",
            "residuo": "Erro: real - previsto (R$)",
            "estado": "Estado",
        },
        title="Análise dos resíduos",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#64748b")
    fig.update_layout(height=420, margin=dict(l=20, r=20, t=70, b=20))
    st.plotly_chart(fig, use_container_width=True)


st.markdown(
    """
    <div class="hero">
        <div class="main-title">🚗 Previsor inteligente de preço de carros usados</div>
        <p>
            Uma aplicação de Machine Learning com Regressão Linear para estimar
            o preço de um carro a partir do ano de fabricação. Ideal para estudar
            dados, métricas, gráficos e previsões em uma experiência interativa.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("⚙️ Configuração")
st.sidebar.write("Escolha a base de dados e ajuste o ano para gerar a previsão.")

data_source = st.sidebar.radio(
    "Base de dados",
    ["Base demonstrativa", "CSV próprio"],
    help="A base demonstrativa é sintética e já vem pronta para a atividade.",
)

raw_data = load_demo_data()
if data_source == "CSV próprio":
    uploaded_data = read_uploaded_data()
    if uploaded_data is not None:
        raw_data = uploaded_data
    else:
        st.sidebar.info("Envie um CSV ou continue com a base demonstrativa.")

try:
    artifacts = train_model(raw_data)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

min_year = int(max(1950, artifacts.metrics["ano_min"] - 2))
max_year = int(min(REFERENCE_YEAR + 1, artifacts.metrics["ano_max"] + 2))
default_year = int(min(max(2020, min_year), max_year))

selected_year = st.sidebar.slider(
    "Ano de fabricação",
    min_value=min_year,
    max_value=max_year,
    value=default_year,
    step=1,
)

prediction, lower_bound, upper_bound = prediction_interval(artifacts, selected_year)

render_metric_cards(artifacts)

st.markdown("### Resultado da previsão")
result_col, range_col, equation_col = st.columns([1.2, 1, 1])
result_col.metric(
    f"Preço estimado para {selected_year}",
    format_brl(prediction),
    help="Previsão gerada pela reta de regressão linear.",
)
range_col.metric(
    "Faixa esperada",
    f"{format_brl(lower_bound)} a {format_brl(upper_bound)}",
    help="Faixa simples baseada na variação dos erros históricos do modelo.",
)
equation_col.metric(
    "Valorização por ano",
    format_brl(artifacts.slope),
    help="Coeficiente angular: quanto o modelo aumenta no preço a cada ano mais novo.",
)

st.info(
    "Equação aprendida: "
    f"preço = {artifacts.slope:,.2f} × ano + ({artifacts.intercept:,.2f}). "
    "Como qualquer modelo simples, ela resume a tendência média e não substitui uma avaliação completa do veículo."
)

tab_prediction, tab_performance, tab_data, tab_explain = st.tabs(
    ["📈 Previsão", "🧪 Desempenho", "📚 Dados", "🧠 Como funciona"]
)

with tab_prediction:
    render_training_chart(artifacts, selected_year)

    st.markdown("#### Simule anos próximos")
    nearby_years = range(max(min_year, selected_year - 3), min(max_year, selected_year + 3) + 1)
    projection_table = build_projection_table(artifacts, nearby_years)
    projection_table["previsao"] = projection_table["previsao"].map(format_brl)
    projection_table["faixa_min"] = projection_table["faixa_min"].map(format_brl)
    projection_table["faixa_max"] = projection_table["faixa_max"].map(format_brl)
    st.dataframe(
        projection_table.rename(
            columns={
                YEAR_COLUMN: "Ano",
                "previsao": "Preço previsto",
                "faixa_min": "Faixa mínima",
                "faixa_max": "Faixa máxima",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

with tab_performance:
    st.markdown("#### Métricas do modelo")
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("R²", f"{artifacts.metrics['r2']:.3f}")
    metric_b.metric("MAE", format_brl(artifacts.metrics["mae"]))
    metric_c.metric("RMSE", format_brl(artifacts.metrics["rmse"]))

    render_residual_chart(artifacts)

    st.markdown(
        """
        - **R²** mostra quanto da variação dos preços é explicada pelo ano.
        - **MAE** é o erro médio absoluto em reais, fácil de interpretar.
        - **RMSE** penaliza erros grandes com mais força, ajudando a enxergar outliers.
        """
    )

with tab_data:
    st.markdown("#### Base usada no treinamento")
    st.dataframe(artifacts.data, use_container_width=True, hide_index=True)

    csv = artifacts.data.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Baixar dados em CSV",
        data=csv,
        file_name="dados_carros_treinamento.csv",
        mime="text/csv",
    )

with tab_explain:
    st.markdown(
        """
        ### O que está acontecendo por trás da tela?

        1. A aplicação recebe uma tabela com **ano de fabricação** e **preço**.
        2. O algoritmo de **Regressão Linear** procura a melhor reta para resumir a relação entre ano e preço.
        3. Quando você escolhe um ano, o modelo calcula o ponto correspondente nessa reta.
        4. A faixa esperada usa a dispersão dos erros anteriores para mostrar uma margem aproximada.

        ### Por que este modelo é didático?

        A Regressão Linear é simples, visual e interpretável: o coeficiente da reta
        mostra quanto o preço muda, em média, quando o carro é um ano mais novo.
        Em um sistema profissional, poderíamos incluir quilometragem, marca, versão,
        combustível, histórico de manutenção e localização para melhorar a precisão.
        """
    )

    col_a, col_b, col_c = st.columns(3)
    col_a.markdown(
        """
        <div class="insight-card">
            <strong>Entrada</strong>
            <span>Ano de fabricação escolhido pelo usuário.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_b.markdown(
        """
        <div class="insight-card">
            <strong>Modelo</strong>
            <span>Regressão Linear treinada com scikit-learn.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_c.markdown(
        """
        <div class="insight-card">
            <strong>Saída</strong>
            <span>Preço estimado, faixa esperada e métricas de confiança.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
