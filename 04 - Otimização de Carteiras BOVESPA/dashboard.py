"""
dashboard.py
============

Dashboard interativo de **Otimização de Carteiras da BOVESPA**.

Coleta os preços de todos os ativos do Ibovespa via ``yfinance`` e constrói,
pela Teoria Moderna de Carteiras (Markowitz), duas carteiras ótimas:

    * Carteira de **Mínimo Risco** (mínima variância global);
    * Carteira de **Máximo Índice de Sharpe** (melhor relação risco/retorno).

Para executar:

    streamlit run dashboard.py

Disciplina: Modelos Supervisionados — MBA BIA USP
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import otimizacao as opt

# ---------------------------------------------------------------------------
# Configuração geral da página + tema visual
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Carteiras Ótimas | BOVESPA",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paleta de cores do dashboard.
COR_FUNDO = "#0e1117"
COR_MIN_VAR = "#22d3ee"   # ciano  -> mínimo risco
COR_SHARPE = "#f59e0b"    # âmbar  -> máximo Sharpe
COR_BENCH = "#94a3b8"     # cinza  -> benchmark
TEMPLATE = "plotly_dark"

# CSS para um visual mais sofisticado (cards de métricas e tipografia).
st.markdown(
    """
    <style>
        .block-container {padding-top: 2rem; padding-bottom: 2rem;}
        h1, h2, h3 {letter-spacing: -0.5px;}
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, #1a1f2e 0%, #11151f 100%);
            border: 1px solid #2a3142;
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 4px 18px rgba(0,0,0,0.35);
        }
        div[data-testid="stMetricLabel"] {opacity: 0.75;}
        .titulo-grad {
            background: linear-gradient(90deg, #22d3ee, #f59e0b);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cache de dados — evita rebaixar a cada interação
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=60 * 60)
def carregar_precos(tickers: tuple[str, ...], periodo: str, usar_demo: bool):
    """Baixa (ou simula) os preços e devolve também a origem dos dados."""
    if usar_demo:
        return opt.dados_sinteticos(list(tickers)), "demo"
    try:
        precos = opt.baixar_dados(tickers, periodo=periodo)
        if precos.shape[1] < 2:
            raise ValueError("Poucos ativos retornados pelo yfinance.")
        return precos, "yfinance"
    except Exception as erro:  # noqa: BLE001 — fallback robusto p/ a aula
        st.warning(
            f"Não foi possível baixar do yfinance ({erro}). "
            "Usando dados sintéticos de demonstração."
        )
        return opt.dados_sinteticos(list(tickers)), "demo"


# ---------------------------------------------------------------------------
# Sidebar — parâmetros do estudo
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Parâmetros")

    periodo = st.select_slider(
        "Janela histórica",
        options=["1y", "2y", "3y", "5y", "10y"],
        value="3y",
        help="Período de preços baixado do Yahoo Finance.",
    )

    rf = st.slider(
        "Taxa livre de risco (a.a.)",
        min_value=0.0, max_value=0.20, value=0.105, step=0.005,
        format="%.1f%%",
        help="Usada no índice de Sharpe e na Linha do Mercado de Capitais (CML).",
    )

    peso_max = st.slider(
        "Peso máximo por ativo",
        min_value=0.05, max_value=1.0, value=0.25, step=0.05,
        format="%.0f%%",
        help="Limita a concentração da carteira em um único papel.",
    )

    n_mc = st.select_slider(
        "Carteiras Monte Carlo",
        options=[2000, 5000, 8000, 15000, 30000],
        value=8000,
    )

    usar_demo = st.toggle(
        "Modo demonstração (offline)",
        value=False,
        help="Gera preços sintéticos quando não há acesso ao yfinance.",
    )

    st.divider()
    st.caption(
        "Modelos Supervisionados · MBA BIA USP\n\n"
        "Teoria de Markowitz aplicada ao Ibovespa."
    )


# ---------------------------------------------------------------------------
# Cabeçalho
# ---------------------------------------------------------------------------
st.markdown(
    '<h1 class="titulo-grad">📈 Carteiras Ótimas da BOVESPA</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    "Otimização de portfólio por **Markowitz** — comparando a carteira de "
    "**mínimo risco** com a de **máximo índice de Sharpe**."
)

# ---------------------------------------------------------------------------
# Pipeline analítico
# ---------------------------------------------------------------------------
tickers = tuple(opt.tickers_ibovespa())

with st.spinner("Coletando preços e otimizando carteiras..."):
    precos, origem = carregar_precos(tickers, periodo, usar_demo)
    retornos = opt.calcular_retornos(precos)
    mu, cov = opt.estatisticas_anuais(retornos)

    w_min = opt.carteira_min_var(mu, cov, peso_max=peso_max)
    w_shp = opt.carteira_max_sharpe(mu, cov, rf=rf, peso_max=peso_max)

    cart_min = opt.montar_carteira("Mínimo Risco", w_min, mu, cov, rf)
    cart_shp = opt.montar_carteira("Máximo Sharpe", w_shp, mu, cov, rf)

    fronteira = opt.fronteira_eficiente(mu, cov, n_pontos=60, peso_max=peso_max)
    nuvem = opt.carteiras_aleatorias(mu, cov, rf=rf, n=n_mc)

# Aviso sobre a origem dos dados.
if origem == "yfinance":
    st.success(
        f"✅ {precos.shape[1]} ativos do Ibovespa carregados do Yahoo Finance "
        f"({precos.index.min():%d/%m/%Y} a {precos.index.max():%d/%m/%Y})."
    )
else:
    st.info(
        f"🧪 Modo demonstração: {precos.shape[1]} ativos simulados "
        "(sem conexão com o yfinance)."
    )

# ---------------------------------------------------------------------------
# KPIs — cards de métricas
# ---------------------------------------------------------------------------
st.markdown("### Indicadores das carteiras")
c1, c2, c3, c4 = st.columns(4)
c1.metric("🛡️ Mín. Risco · Retorno", f"{cart_min.retorno:.1%}")
c2.metric("🛡️ Mín. Risco · Volatilidade", f"{cart_min.volatilidade:.1%}")
c3.metric("🚀 Máx. Sharpe · Retorno", f"{cart_shp.retorno:.1%}")
c4.metric("🚀 Máx. Sharpe · Volatilidade", f"{cart_shp.volatilidade:.1%}")

c5, c6, c7, c8 = st.columns(4)
c5.metric("🛡️ Sharpe (Mín. Risco)", f"{cart_min.sharpe:.2f}")
c6.metric("🚀 Sharpe (Máx. Sharpe)", f"{cart_shp.sharpe:.2f}")
c7.metric("Nº de ativos no universo", f"{precos.shape[1]}")
c8.metric("Pregões analisados", f"{len(retornos)}")

st.divider()

# ---------------------------------------------------------------------------
# Layout em abas
# ---------------------------------------------------------------------------
aba_front, aba_pesos, aba_desemp, aba_corr, aba_dados = st.tabs(
    ["🎯 Fronteira Eficiente", "⚖️ Composição", "📊 Desempenho",
     "🔗 Correlações", "🗃️ Dados"]
)

# ---- Aba 1: Fronteira eficiente + nuvem de Monte Carlo --------------------
with aba_front:
    st.markdown("#### Fronteira Eficiente de Markowitz")
    fig = go.Figure()

    # Nuvem de Monte Carlo colorida pelo índice de Sharpe.
    fig.add_trace(
        go.Scattergl(
            x=nuvem["volatilidade"], y=nuvem["retorno"],
            mode="markers",
            marker=dict(
                size=4, color=nuvem["sharpe"], colorscale="Viridis",
                showscale=True, opacity=0.45,
                colorbar=dict(title="Sharpe"),
            ),
            name="Carteiras aleatórias",
            hovertemplate="Vol: %{x:.1%}<br>Ret: %{y:.1%}<extra></extra>",
        )
    )

    # Linha da fronteira eficiente.
    fig.add_trace(
        go.Scatter(
            x=fronteira["volatilidade"], y=fronteira["retorno"],
            mode="lines", line=dict(color="white", width=3),
            name="Fronteira eficiente",
        )
    )

    # Linha do Mercado de Capitais (CML), a partir do máximo Sharpe.
    x_cml = np.linspace(0, fronteira["volatilidade"].max() * 1.05, 50)
    y_cml = rf + cart_shp.sharpe * x_cml
    fig.add_trace(
        go.Scatter(
            x=x_cml, y=y_cml, mode="lines",
            line=dict(color=COR_SHARPE, width=1.5, dash="dash"),
            name="Linha do Mercado de Capitais",
        )
    )

    # Estrelas das carteiras ótimas.
    fig.add_trace(
        go.Scatter(
            x=[cart_min.volatilidade], y=[cart_min.retorno],
            mode="markers", marker=dict(symbol="star", size=22, color=COR_MIN_VAR),
            name="🛡️ Mínimo Risco",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[cart_shp.volatilidade], y=[cart_shp.retorno],
            mode="markers", marker=dict(symbol="star", size=22, color=COR_SHARPE),
            name="🚀 Máximo Sharpe",
        )
    )

    fig.update_layout(
        template=TEMPLATE, height=560,
        xaxis_title="Volatilidade anual (risco)",
        yaxis_title="Retorno esperado anual",
        xaxis_tickformat=".0%", yaxis_tickformat=".0%",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig, width='stretch')
    st.caption(
        "Cada ponto é uma carteira possível. A fronteira (linha branca) reúne "
        "as carteiras de maior retorno para cada nível de risco. A carteira de "
        "máximo Sharpe é o ponto de tangência com a Linha do Mercado de Capitais."
    )

# ---- Aba 2: Composição das carteiras --------------------------------------
with aba_pesos:
    st.markdown("#### Composição das carteiras ótimas")
    col_a, col_b = st.columns(2)

    for coluna, cart, cor in (
        (col_a, cart_min, COR_MIN_VAR),
        (col_b, cart_shp, COR_SHARPE),
    ):
        posicoes = cart.principais_posicoes()
        with coluna:
            st.markdown(f"##### {cart.nome}")
            fig_p = go.Figure(
                go.Bar(
                    x=posicoes.values * 100,
                    y=[t.replace(".SA", "") for t in posicoes.index],
                    orientation="h",
                    marker=dict(color=cor),
                    text=[f"{v:.1%}" for v in posicoes.values],
                    textposition="outside",
                )
            )
            fig_p.update_layout(
                template=TEMPLATE, height=460,
                xaxis_title="Peso (%)",
                yaxis=dict(autorange="reversed"),
                margin=dict(l=10, r=30, t=10, b=10),
            )
            st.plotly_chart(fig_p, width='stretch')
            st.caption(
                f"{len(posicoes)} ativos · maior posição: "
                f"{posicoes.index[0].replace('.SA','')} "
                f"({posicoes.iloc[0]:.1%})"
            )

# ---- Aba 3: Desempenho histórico ------------------------------------------
with aba_desemp:
    st.markdown("#### Evolução de R$ 1,00 investido")
    acum_min = opt.retorno_acumulado(precos, cart_min.pesos)
    acum_shp = opt.retorno_acumulado(precos, cart_shp.pesos)

    # Benchmark: carteira igualmente ponderada (proxy do "mercado").
    pesos_eq = pd.Series(1 / precos.shape[1], index=precos.columns)
    acum_eq = opt.retorno_acumulado(precos, pesos_eq)

    fig_d = go.Figure()
    fig_d.add_trace(go.Scatter(
        x=acum_min.index, y=acum_min, name="🛡️ Mínimo Risco",
        line=dict(color=COR_MIN_VAR, width=2.5)))
    fig_d.add_trace(go.Scatter(
        x=acum_shp.index, y=acum_shp, name="🚀 Máximo Sharpe",
        line=dict(color=COR_SHARPE, width=2.5)))
    fig_d.add_trace(go.Scatter(
        x=acum_eq.index, y=acum_eq, name="Igualmente ponderada",
        line=dict(color=COR_BENCH, width=1.5, dash="dot")))
    fig_d.update_layout(
        template=TEMPLATE, height=420,
        yaxis_title="Patrimônio (base R$ 1,00)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig_d, width='stretch')

    # Drawdown (perda em relação ao topo) das duas carteiras.
    st.markdown("#### Drawdown (queda em relação ao topo)")
    fig_dd = go.Figure()
    for serie, nome, cor in (
        (acum_min, "Mínimo Risco", COR_MIN_VAR),
        (acum_shp, "Máximo Sharpe", COR_SHARPE),
    ):
        dd = serie / serie.cummax() - 1
        fig_dd.add_trace(go.Scatter(
            x=dd.index, y=dd, name=nome, fill="tozeroy",
            line=dict(color=cor, width=1.5)))
    fig_dd.update_layout(
        template=TEMPLATE, height=300, yaxis_tickformat=".0%",
        yaxis_title="Drawdown",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig_dd, width='stretch')

# ---- Aba 4: Matriz de correlação ------------------------------------------
with aba_corr:
    st.markdown("#### Matriz de correlação dos retornos")
    # Mostra os ativos presentes em qualquer das carteiras ótimas.
    presentes = sorted(set(cart_min.principais_posicoes().index)
                       | set(cart_shp.principais_posicoes().index))
    if len(presentes) >= 2:
        corr = retornos[presentes].corr()
        labels = [t.replace(".SA", "") for t in corr.columns]
        fig_c = go.Figure(go.Heatmap(
            z=corr.values, x=labels, y=labels,
            colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
            colorbar=dict(title="ρ")))
        fig_c.update_layout(
            template=TEMPLATE, height=600,
            margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_c, width='stretch')
        st.caption(
            "Correlações baixas entre ativos reduzem o risco total da carteira "
            "— é o efeito da diversificação que Markowitz formalizou."
        )
    else:
        st.info("Ativos insuficientes para a matriz de correlação.")

# ---- Aba 5: Tabela de dados -----------------------------------------------
with aba_dados:
    st.markdown("#### Pesos detalhados das carteiras")
    tabela = pd.DataFrame({
        "Mínimo Risco": cart_min.pesos,
        "Máximo Sharpe": cart_shp.pesos,
    })
    tabela.index = [t.replace(".SA", "") for t in tabela.index]
    tabela = tabela[(tabela.T.abs() > 0.0001).any()].sort_values(
        "Máximo Sharpe", ascending=False)
    tabela.index.name = "Ativo"

    # Converte para % e usa barras de progresso nativas (sem matplotlib).
    tabela = tabela * 100
    limite = float(tabela.to_numpy().max()) if len(tabela) else 100.0
    st.dataframe(
        tabela.reset_index(),
        width='stretch', height=420, hide_index=True,
        column_config={
            "Ativo": st.column_config.TextColumn("Ativo"),
            "Mínimo Risco": st.column_config.ProgressColumn(
                "Mínimo Risco", format="%.2f%%", min_value=0.0,
                max_value=limite),
            "Máximo Sharpe": st.column_config.ProgressColumn(
                "Máximo Sharpe", format="%.2f%%", min_value=0.0,
                max_value=limite),
        },
    )

    st.download_button(
        "⬇️ Baixar pesos (CSV)",
        data=tabela.to_csv().encode("utf-8"),
        file_name="pesos_carteiras_bovespa.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "⚠️ Conteúdo educacional (MBA BIA USP). Não constitui recomendação de "
    "investimento. Resultados baseados em dados históricos."
)
