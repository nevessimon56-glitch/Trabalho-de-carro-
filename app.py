from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from car_price_model import (
    BRAND_COLUMN,
    CITY_COLUMN,
    CONDITION_COLUMN,
    ENGINE_COLUMN,
    MAINTENANCE_COLUMN,
    MILEAGE_COLUMN,
    MODEL_COLUMN,
    PRICE_COLUMN,
    REFERENCE_YEAR,
    YEAR_COLUMN,
    build_projection_table,
    build_vehicle,
    coefficient_table,
    format_brl,
    generate_demo_dataset,
    models_for_brand,
    options_from_data,
    prediction_interval,
    train_model,
)


st.set_page_config(
    page_title="Previsor Completo de Preço de Carros",
    page_icon="car",
    layout="wide",
)


st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 850;
        letter-spacing: -0.05em;
        margin-bottom: 0.25rem;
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
        color: rgba(255, 255, 255, 0.88);
        font-size: 1.05rem;
        margin-bottom: 0;
    }
    .insight-card {
        border: 1px solid #e5e7eb;
        border-radius: 1rem;
        padding: 1rem;
        background: #ffffff;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
        min-height: 120px;
    }
    .insight-card strong {
        color: #0f172a;
        display: block;
        font-size: 0.95rem;
        margin-bottom: 0.25rem;
    }
    .insight-card span {
        color: #475467;
        font-size: 0.92rem;
    }
    .simple-guide {
        border-left: 6px solid #2563eb;
        background: #eff6ff;
        color: #172554;
        padding: 1rem 1.2rem;
        border-radius: 0.9rem;
        margin: 1rem 0 1.25rem 0;
    }
    .simple-guide ol {
        margin-bottom: 0;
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
        help=(
            "Use colunas como ano, preco, marca, modelo, quilometragem, estado, "
            "motor, cidade e historico_manutencao."
        ),
    )
    if uploaded_file is None:
        return None
    return pd.read_csv(uploaded_file)


def safe_options(data: pd.DataFrame, column: str, fallback: list[str]) -> list[str]:
    options = options_from_data(data, column)
    return options if options else fallback


def render_metric_cards(artifacts) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Carros no treino", f"{int(artifacts.metrics['linhas'])}")
    col2.metric("R2 do modelo", f"{artifacts.metrics['r2']:.3f}")
    col3.metric("Erro medio", format_brl(artifacts.metrics["mae"]))
    col4.metric("KM medio", f"{artifacts.metrics['km_medio']:,.0f}".replace(",", "."))


def render_training_chart(artifacts, selected_vehicle: dict[str, object]) -> None:
    data = artifacts.data.copy()
    years = range(int(artifacts.metrics["ano_min"]), int(artifacts.metrics["ano_max"]) + 1)
    projections = build_projection_table(artifacts, years, selected_vehicle)
    prediction, _, _ = prediction_interval(artifacts, selected_vehicle)

    fig = px.scatter(
        data,
        x=YEAR_COLUMN,
        y=PRICE_COLUMN,
        color=CONDITION_COLUMN,
        size=MILEAGE_COLUMN,
        hover_data=[BRAND_COLUMN, MODEL_COLUMN, ENGINE_COLUMN, CITY_COLUMN, MAINTENANCE_COLUMN],
        labels={
            YEAR_COLUMN: "Ano de fabricacao",
            PRICE_COLUMN: "Preco observado (R$)",
            CONDITION_COLUMN: "Estado",
            MILEAGE_COLUMN: "Quilometragem",
        },
        title="Dados de treino e simulacao para o perfil escolhido",
        opacity=0.7,
    )
    fig.add_trace(
        go.Scatter(
            x=projections[YEAR_COLUMN],
            y=projections["previsao"],
            mode="lines+markers",
            name="Mesmo perfil variando o ano",
            line=dict(color="#ef4444", width=4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[selected_vehicle[YEAR_COLUMN]],
            y=[prediction],
            mode="markers",
            name="Sua previsao",
            marker=dict(color="#facc15", size=17, line=dict(color="#0f172a", width=2)),
        )
    )
    fig.update_layout(
        height=540,
        legend_title_text="Legenda",
        margin=dict(l=20, r=20, t=70, b=20),
    )
    st.plotly_chart(fig, width="stretch")


def render_residual_chart(artifacts) -> None:
    data = artifacts.data.copy()
    data["previsao"] = artifacts.model.predict(data[[
        YEAR_COLUMN,
        MILEAGE_COLUMN,
        BRAND_COLUMN,
        MODEL_COLUMN,
        CONDITION_COLUMN,
        ENGINE_COLUMN,
        CITY_COLUMN,
        MAINTENANCE_COLUMN,
    ]])
    data["residuo"] = data[PRICE_COLUMN] - data["previsao"]

    fig = px.scatter(
        data,
        x="previsao",
        y="residuo",
        color=CONDITION_COLUMN,
        hover_data=[BRAND_COLUMN, MODEL_COLUMN, YEAR_COLUMN, MILEAGE_COLUMN],
        labels={
            "previsao": "Preco previsto (R$)",
            "residuo": "Erro: real - previsto (R$)",
            CONDITION_COLUMN: "Estado",
        },
        title="Analise dos residuos",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#64748b")
    fig.update_layout(height=430, margin=dict(l=20, r=20, t=70, b=20))
    st.plotly_chart(fig, width="stretch")


def render_beginner_guide(selected_vehicle: dict[str, object], prediction: float) -> None:
    st.markdown(
        f"""
        <div class="simple-guide">
            <strong>Explicacao rapida para entender o app:</strong>
            <ol>
                <li>Voce escolhe as informacoes do carro na barra lateral.</li>
                <li>O modelo compara esse carro com varios exemplos da base de dados.</li>
                <li>Ele aprende o que costuma aumentar ou diminuir o preco.</li>
                <li>Depois ele calcula uma estimativa para o carro escolhido.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(
        "No exemplo atual, voce escolheu um "
        f"**{selected_vehicle[BRAND_COLUMN]} {selected_vehicle[MODEL_COLUMN]}**, "
        f"ano **{selected_vehicle[YEAR_COLUMN]}**, com "
        f"**{selected_vehicle[MILEAGE_COLUMN]:,} km**. "
        f"O preco estimado ficou em **{format_brl(prediction)}**."
    )


st.markdown(
    """
    <div class="hero">
        <div class="main-title">Previsor completo de preco de carros usados</div>
        <p>
            Uma aplicacao de Machine Learning com Regressao Linear multivariada.
            Agora a previsao considera ano, marca, modelo, quilometragem,
            estado de conservacao, motor, cidade e historico de manutencao.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("Configuracao")
st.sidebar.write("Escolha a base de dados e monte o perfil do carro.")

data_source = st.sidebar.radio(
    "Base de dados",
    ["Base demonstrativa", "CSV proprio"],
    help="A base demonstrativa e sintetica e ja vem pronta para a atividade.",
)

raw_data = load_demo_data()
if data_source == "CSV proprio":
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

data = artifacts.data
min_year = int(max(1950, artifacts.metrics["ano_min"] - 2))
max_year = int(min(REFERENCE_YEAR + 1, artifacts.metrics["ano_max"] + 2))

brands = safe_options(data, BRAND_COLUMN, ["Toyota"])
selected_brand = st.sidebar.selectbox("Marca", brands, index=brands.index("Toyota") if "Toyota" in brands else 0)

brand_models = models_for_brand(data, selected_brand)
if not brand_models:
    brand_models = safe_options(data, MODEL_COLUMN, ["Corolla"])
selected_model = st.sidebar.selectbox("Modelo", brand_models)

selected_year = st.sidebar.slider(
    "Ano de fabricacao",
    min_value=min_year,
    max_value=max_year,
    value=int(min(max(2021, min_year), max_year)),
    step=1,
)
selected_mileage = st.sidebar.number_input(
    "Quilometragem",
    min_value=0,
    max_value=400_000,
    value=max(5_000, (REFERENCE_YEAR - selected_year) * 12_000),
    step=1_000,
)
selected_condition = st.sidebar.selectbox(
    "Estado de conservacao",
    safe_options(data, CONDITION_COLUMN, ["Excelente", "Muito bom", "Bom", "Regular"]),
    index=2 if "Bom" in safe_options(data, CONDITION_COLUMN, ["Excelente", "Muito bom", "Bom", "Regular"]) else 0,
)
selected_engine = st.sidebar.selectbox(
    "Motor",
    safe_options(data, ENGINE_COLUMN, ["1.0", "1.4", "1.6", "2.0", "Hibrido"]),
)
selected_city = st.sidebar.selectbox(
    "Cidade",
    safe_options(data, CITY_COLUMN, ["Sao Paulo", "Rio de Janeiro", "Belo Horizonte"]),
)
selected_maintenance = st.sidebar.selectbox(
    "Historico de manutencao",
    safe_options(data, MAINTENANCE_COLUMN, ["Completo", "Parcial", "Sem comprovacao"]),
)

selected_vehicle = build_vehicle(
    year=selected_year,
    brand=selected_brand,
    model=selected_model,
    mileage=int(selected_mileage),
    condition=selected_condition,
    engine=selected_engine,
    city=selected_city,
    maintenance=selected_maintenance,
)
prediction, lower_bound, upper_bound = prediction_interval(artifacts, selected_vehicle)

render_metric_cards(artifacts)

render_beginner_guide(selected_vehicle, prediction)

st.markdown("### Resultado da previsao")
result_col, range_col, year_col, km_col = st.columns([1.2, 1.25, 0.9, 0.9])
result_col.metric(
    f"{selected_brand} {selected_model}",
    format_brl(prediction),
    help="Previsao gerada pela Regressao Linear usando todas as caracteristicas informadas.",
)
range_col.metric(
    "Faixa esperada",
    f"{format_brl(lower_bound)} a {format_brl(upper_bound)}",
    help="Faixa simples baseada na variacao dos erros historicos do modelo.",
)
year_col.metric("Efeito por ano", format_brl(artifacts.year_effect))
km_col.metric("Efeito por 10 mil km", format_brl(artifacts.mileage_effect * 10_000))

st.info(
    "Este modelo e uma Regressao Linear multivariada: ele soma o efeito do ano, "
    "da quilometragem e de cada categoria do carro. Isso deixa a previsao mais "
    "realista que usar apenas o ano, mas ainda e uma demonstracao educacional."
)

tab_simple, tab_prediction, tab_performance, tab_data, tab_explain = st.tabs(
    ["Guia simples", "Previsao", "Desempenho", "Dados", "Como funciona"]
)

with tab_simple:
    st.markdown(
        """
        ### Pense nele como uma calculadora inteligente

        A aplicacao nao "adivinha" o preco. Ela aprende com exemplos.

        Imagine que a base de dados tem muitos carros. O modelo observa esses
        carros e percebe padroes:

        - carro mais novo normalmente vale mais;
        - carro com muita quilometragem normalmente vale menos;
        - estado "Excelente" ajuda no preco;
        - manutencao "Completo" ajuda no preco;
        - algumas marcas e modelos costumam ser mais valorizados.

        Entao, quando voce preenche os campos, ele faz uma conta parecida com:

        ```text
        preco final = preco base
                    + ajuste do ano
                    - desconto da quilometragem
                    + ajuste da marca e modelo
                    + ajuste do estado
                    + ajuste do motor
                    + ajuste da cidade
                    + ajuste da manutencao
        ```

        ### O que voce deve olhar primeiro?

        1. **Preco estimado**: o valor principal da previsao.
        2. **Faixa esperada**: um intervalo provavel, porque nenhum modelo acerta sempre.
        3. **Efeito por ano**: quanto um ano mais novo costuma mudar o preco.
        4. **Efeito por 10 mil km**: quanto a quilometragem costuma pesar.

        Se quiser apenas usar o app, mexa nos campos da barra lateral e observe
        o preco mudar. Se quiser estudar Machine Learning, abra as abas
        "Desempenho" e "Como funciona".
        """
    )

with tab_prediction:
    render_training_chart(artifacts, selected_vehicle)

    st.markdown("#### Simule o mesmo carro em anos proximos")
    nearby_years = range(max(min_year, selected_year - 3), min(max_year, selected_year + 3) + 1)
    projection_table = build_projection_table(artifacts, nearby_years, selected_vehicle)
    projection_table["previsao"] = projection_table["previsao"].map(format_brl)
    projection_table["faixa_min"] = projection_table["faixa_min"].map(format_brl)
    projection_table["faixa_max"] = projection_table["faixa_max"].map(format_brl)
    st.dataframe(
        projection_table.rename(
            columns={
                YEAR_COLUMN: "Ano",
                MILEAGE_COLUMN: "Quilometragem estimada",
                "previsao": "Preco previsto",
                "faixa_min": "Faixa minima",
                "faixa_max": "Faixa maxima",
            }
        ),
        width="stretch",
        hide_index=True,
    )

with tab_performance:
    st.markdown("#### Metricas do modelo")
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("R2", f"{artifacts.metrics['r2']:.3f}")
    metric_b.metric("MAE", format_brl(artifacts.metrics["mae"]))
    metric_c.metric("RMSE", format_brl(artifacts.metrics["rmse"]))

    render_residual_chart(artifacts)

    st.markdown("#### Variaveis com maior impacto na reta")
    impacts = coefficient_table(artifacts)
    impacts["coeficiente"] = impacts["coeficiente"].map(format_brl)
    st.dataframe(impacts, width="stretch", hide_index=True)

with tab_data:
    st.markdown("#### Base usada no treinamento")
    st.dataframe(artifacts.data, width="stretch", hide_index=True)

    csv = artifacts.data.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Baixar dados em CSV",
        data=csv,
        file_name="dados_carros_treinamento_completo.csv",
        mime="text/csv",
    )

with tab_explain:
    st.markdown(
        """
        ### Como ele funciona?

        O modelo recebe uma tabela de carros usados. Cada linha representa um
        carro vendido ou anunciado, com informacoes como:

        - ano de fabricacao;
        - marca;
        - modelo;
        - quilometragem;
        - estado de conservacao;
        - motor;
        - cidade;
        - historico de manutencao;
        - preco.

        A Regressao Linear aprende uma formula aproximada:

        ```text
        preco = efeito_do_ano
              + efeito_da_quilometragem
              + efeito_da_marca
              + efeito_do_modelo
              + efeito_do_estado
              + efeito_do_motor
              + efeito_da_cidade
              + efeito_da_manutencao
        ```

        Variaveis numericas, como ano e quilometragem, entram diretamente na
        conta. Variaveis de texto, como marca e cidade, passam por uma tecnica
        chamada **One-Hot Encoding**, que transforma categorias em colunas que
        o algoritmo consegue entender.

        Exemplo: se a marca for Toyota, a coluna `marca_Toyota` vale 1 e as
        outras marcas valem 0. Assim, o modelo aprende se aquela marca costuma
        aumentar ou reduzir o preco medio.

        ### Por que agora e mais completo?

        Antes, o modelo via apenas o ano. Agora ele consegue comparar perfis:
        um carro mais novo pode valer menos se estiver muito rodado, sem
        manutencao comprovada ou em estado regular. Da mesma forma, um carro
        mais antigo pode manter valor se tiver boa marca, bom estado e historico
        completo.
        """
    )

    col_a, col_b, col_c = st.columns(3)
    col_a.markdown(
        """
        <div class="insight-card">
            <strong>Entradas completas</strong>
            <span>Ano, marca, modelo, quilometragem, estado, motor, cidade e manutencao.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_b.markdown(
        """
        <div class="insight-card">
            <strong>Modelo</strong>
            <span>Regressao Linear multivariada com One-Hot Encoding.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_c.markdown(
        """
        <div class="insight-card">
            <strong>Saida</strong>
            <span>Preco estimado, faixa esperada, metricas e explicacao dos impactos.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
