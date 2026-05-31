"""
otimizacao.py
=============

Núcleo analítico do projeto de Otimização de Carteiras da BOVESPA.

Contém toda a lógica de:
    * obtenção da lista de ativos do Ibovespa;
    * download dos preços via ``yfinance`` (com fallback sintético);
    * cálculo de retornos, médias e matriz de covariância anualizadas;
    * otimização de Markowitz (mínima variância e máximo Sharpe);
    * construção da fronteira eficiente e nuvem de Monte Carlo.

O módulo é totalmente independente da camada visual (Streamlit/Plotly),
o que facilita testes e reaproveitamento em notebooks.

Disciplina: Modelos Supervisionados — MBA BIA USP
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# Nº de pregões em um ano — usado para anualizar retornos e volatilidade.
DIAS_UTEIS_ANO = 252


# ---------------------------------------------------------------------------
# 1. Universo de ativos
# ---------------------------------------------------------------------------
def tickers_ibovespa() -> list[str]:
    """Retorna os tickers (sufixo ``.SA``) das ações que compõem o Ibovespa.

    A composição da carteira teórica do índice muda a cada quadrimestre.
    A lista abaixo reflete uma composição recente e ampla; ativos que não
    tiverem histórico suficiente são descartados automaticamente no
    momento do download.
    """
    base = [
        "ALOS3", "ABEV3", "ASAI3", "AURE3", "AMOB3", "AZUL4", "AZZA3", "B3SA3",
        "BBSE3", "BBDC3", "BBDC4", "BRAP4", "BBAS3", "BRKM5", "BRAV3", "BRFS3",
        "BPAC11", "CXSE3", "CRFB3", "CCRO3", "CMIG4", "COGN3", "CPLE6", "CSAN3",
        "CPFE3", "CMIN3", "CVCB3", "CYRE3", "ELET3", "ELET6", "EMBR3", "ENGI11",
        "ENEV3", "EGIE3", "EQTL3", "EZTC3", "FLRY3", "GGBR4", "GOAU4", "NTCO3",
        "HAPV3", "HYPE3", "IGTI11", "IRBR3", "ITSA4", "ITUB4", "JBSS3", "KLBN11",
        "RENT3", "LREN3", "LWSA3", "MGLU3", "MRFG3", "BEEF3", "MRVE3", "MULT3",
        "PCAR3", "PETR3", "PETR4", "RECV3", "PRIO3", "PETZ3", "RADL3", "RAIZ4",
        "RDOR3", "RAIL3", "SBSP3", "SANB11", "STBP3", "SMTO3", "CSNA3", "SLCE3",
        "SUZB3", "TAEE11", "VIVT3", "TIMS3", "TOTS3", "UGPA3", "USIM5", "VALE3",
        "VAMO3", "VBBR3", "VIVA3", "WEGE3", "YDUQ3",
    ]
    return [f"{t}.SA" for t in base]


# ---------------------------------------------------------------------------
# 2. Download dos preços
# ---------------------------------------------------------------------------
def baixar_dados(
    tickers: Sequence[str],
    periodo: str = "3y",
    min_observacoes: int = 200,
) -> pd.DataFrame:
    """Baixa os preços de fechamento ajustados via ``yfinance``.

    Parameters
    ----------
    tickers
        Lista de símbolos (ex.: ``["PETR4.SA", "VALE3.SA"]``).
    periodo
        Janela aceita pelo ``yfinance`` (``"1y"``, ``"3y"``, ``"5y"``...).
    min_observacoes
        Nº mínimo de pregões válidos para o ativo ser mantido.

    Returns
    -------
    pandas.DataFrame
        Preços ajustados (colunas = ativos, índice = datas), já limpos.
    """
    import yfinance as yf

    dados = yf.download(
        list(tickers),
        period=periodo,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )

    # Quando há múltiplos tickers, "Close" é um DataFrame; com 1 ticker é Series.
    if isinstance(dados.columns, pd.MultiIndex):
        precos = dados["Close"].copy()
    else:
        precos = dados[["Close"]].copy()
        precos.columns = [tickers[0]]

    # Mantém apenas ativos com histórico suficiente e descarta colunas vazias.
    precos = precos.dropna(axis=1, how="all")
    precos = precos.loc[:, precos.count() >= min_observacoes]
    precos = precos.dropna()
    return precos


def dados_sinteticos(
    tickers: Sequence[str] | None = None,
    dias: int = 756,
    semente: int = 42,
) -> pd.DataFrame:
    """Gera uma série de preços fictícia (fallback offline / demonstração).

    Útil quando não há acesso à internet (ambientes com firewall) ou para
    demonstrar o dashboard sem depender da disponibilidade do Yahoo Finance.
    Os preços são simulados por um Movimento Browniano Geométrico com
    correlação entre os ativos, de modo a produzir uma fronteira realista.
    """
    rng = np.random.default_rng(semente)
    if tickers is None:
        tickers = tickers_ibovespa()[:30]
    n = len(tickers)

    # Parâmetros diários heterogêneos para gerar dispersão risco/retorno.
    mu = rng.normal(0.0005, 0.0004, n)
    vol = rng.uniform(0.012, 0.030, n)

    # Estrutura de correlação: fator de mercado comum + ruído idiossincrático.
    beta = rng.uniform(0.5, 1.3, n)
    corr = np.outer(beta, beta)
    corr = corr / corr.max() * 0.6
    np.fill_diagonal(corr, 1.0)
    cov = np.outer(vol, vol) * corr
    cov = (cov + cov.T) / 2  # garante simetria

    retornos = rng.multivariate_normal(mu, cov, size=dias)
    precos = 100 * np.exp(np.cumsum(retornos, axis=0))

    datas = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=dias)
    return pd.DataFrame(precos, index=datas, columns=list(tickers))


# ---------------------------------------------------------------------------
# 3. Estatísticas dos retornos
# ---------------------------------------------------------------------------
def calcular_retornos(precos: pd.DataFrame) -> pd.DataFrame:
    """Retornos logarítmicos diários a partir dos preços."""
    return np.log(precos / precos.shift(1)).dropna()


def estatisticas_anuais(retornos: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Vetor de retornos esperados e matriz de covariância — anualizados."""
    mu = retornos.mean() * DIAS_UTEIS_ANO
    cov = retornos.cov() * DIAS_UTEIS_ANO
    return mu, cov


# ---------------------------------------------------------------------------
# 4. Métricas e otimização de carteiras
# ---------------------------------------------------------------------------
def desempenho_carteira(
    pesos: np.ndarray,
    mu: pd.Series,
    cov: pd.DataFrame,
    rf: float = 0.0,
) -> tuple[float, float, float]:
    """Retorno esperado, volatilidade e índice de Sharpe de uma carteira."""
    pesos = np.asarray(pesos)
    ret = float(pesos @ mu)
    vol = float(np.sqrt(pesos @ cov.values @ pesos))
    sharpe = (ret - rf) / vol if vol > 0 else 0.0
    return ret, vol, sharpe


def _restricoes_base(n: int) -> dict:
    """Restrição de orçamento: a soma dos pesos é igual a 1 (100%)."""
    return {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}


def carteira_min_var(
    mu: pd.Series,
    cov: pd.DataFrame,
    peso_max: float = 1.0,
) -> np.ndarray:
    """Carteira de **mínima variância** global (menor risco possível).

    ``peso_max`` permite limitar a concentração em um único ativo
    (ex.: 0.20 = no máximo 20% por papel).
    """
    n = len(mu)

    def objetivo(w):
        return w @ cov.values @ w  # variância da carteira

    resultado = minimize(
        objetivo,
        x0=np.repeat(1 / n, n),
        method="SLSQP",
        bounds=[(0.0, peso_max)] * n,
        constraints=[_restricoes_base(n)],
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    return resultado.x


def carteira_max_sharpe(
    mu: pd.Series,
    cov: pd.DataFrame,
    rf: float = 0.0,
    peso_max: float = 1.0,
) -> np.ndarray:
    """Carteira de **máximo índice de Sharpe** (melhor relação risco/retorno)."""
    n = len(mu)

    def objetivo(w):
        # Minimizamos o Sharpe negativo (equivale a maximizar o Sharpe).
        _, _, sharpe = desempenho_carteira(w, mu, cov, rf)
        return -sharpe

    resultado = minimize(
        objetivo,
        x0=np.repeat(1 / n, n),
        method="SLSQP",
        bounds=[(0.0, peso_max)] * n,
        constraints=[_restricoes_base(n)],
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    return resultado.x


def _carteira_para_retorno_alvo(
    mu: pd.Series,
    cov: pd.DataFrame,
    retorno_alvo: float,
    peso_max: float = 1.0,
) -> np.ndarray:
    """Carteira de menor risco para um retorno-alvo (ponto da fronteira)."""
    n = len(mu)
    restricoes = [
        _restricoes_base(n),
        {"type": "eq", "fun": lambda w: w @ mu - retorno_alvo},
    ]
    resultado = minimize(
        lambda w: w @ cov.values @ w,
        x0=np.repeat(1 / n, n),
        method="SLSQP",
        bounds=[(0.0, peso_max)] * n,
        constraints=restricoes,
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    return resultado.x


def fronteira_eficiente(
    mu: pd.Series,
    cov: pd.DataFrame,
    n_pontos: int = 60,
    peso_max: float = 1.0,
) -> pd.DataFrame:
    """Constrói a fronteira eficiente (vol mínima para cada retorno-alvo)."""
    alvos = np.linspace(mu.min(), mu.max(), n_pontos)
    linhas = []
    for alvo in alvos:
        w = _carteira_para_retorno_alvo(mu, cov, alvo, peso_max)
        ret, vol, _ = desempenho_carteira(w, mu, cov)
        linhas.append({"retorno": ret, "volatilidade": vol})
    return pd.DataFrame(linhas)


def carteiras_aleatorias(
    mu: pd.Series,
    cov: pd.DataFrame,
    rf: float = 0.0,
    n: int = 8000,
    semente: int = 7,
) -> pd.DataFrame:
    """Nuvem de Monte Carlo: milhares de carteiras aleatórias (long-only)."""
    rng = np.random.default_rng(semente)
    n_ativos = len(mu)
    pesos = rng.dirichlet(np.ones(n_ativos), size=n)  # somam 1 por construção

    rets = pesos @ mu.values
    vols = np.sqrt(np.einsum("ij,jk,ik->i", pesos, cov.values, pesos))
    sharpes = np.divide(rets - rf, vols, out=np.zeros_like(rets), where=vols > 0)

    return pd.DataFrame(
        {"retorno": rets, "volatilidade": vols, "sharpe": sharpes}
    )


# ---------------------------------------------------------------------------
# 5. Empacotamento de resultados
# ---------------------------------------------------------------------------
@dataclass
class Carteira:
    """Agrupa os pesos e as métricas de uma carteira otimizada."""

    nome: str
    pesos: pd.Series
    retorno: float
    volatilidade: float
    sharpe: float

    def principais_posicoes(self, limite: float = 0.005) -> pd.Series:
        """Retorna apenas os pesos relevantes (acima de ``limite``)."""
        p = self.pesos[self.pesos > limite].sort_values(ascending=False)
        return p


def montar_carteira(
    nome: str,
    pesos: np.ndarray,
    mu: pd.Series,
    cov: pd.DataFrame,
    rf: float = 0.0,
) -> Carteira:
    """Fábrica que converte um vetor de pesos em um objeto :class:`Carteira`."""
    ret, vol, sharpe = desempenho_carteira(pesos, mu, cov, rf)
    serie = pd.Series(pesos, index=mu.index, name="peso")
    return Carteira(nome, serie, ret, vol, sharpe)


def retorno_acumulado(
    precos: pd.DataFrame, pesos: pd.Series
) -> pd.Series:
    """Evolução de R$1,00 investido na carteira (rebalanceamento estático)."""
    ret_diario = precos.pct_change().dropna()
    pesos_alinhados = pesos.reindex(ret_diario.columns).fillna(0.0)
    ret_carteira = ret_diario @ pesos_alinhados
    return (1 + ret_carteira).cumprod()
