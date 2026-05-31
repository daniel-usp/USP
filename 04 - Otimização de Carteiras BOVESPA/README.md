# 📈 Carteiras Ótimas da BOVESPA

Dashboard interativo de **otimização de carteiras** que coleta os preços de
todos os ativos do **Ibovespa** via `yfinance` e constrói, pela **Teoria
Moderna de Carteiras (Markowitz)**, duas carteiras ótimas:

- 🛡️ **Mínimo Risco** — carteira de mínima variância global;
- 🚀 **Máximo Sharpe** — melhor relação risco/retorno (ponto de tangência).

> Projeto da disciplina **Modelos Supervisionados — MBA BIA USP**.

![Prévia da Fronteira Eficiente](preview_fronteira.png)

*Fronteira eficiente com nuvem de Monte Carlo (colorida pelo Sharpe), Linha do
Mercado de Capitais e as duas carteiras ótimas — imagem gerada em modo
demonstração.*

---

## ✨ O que o dashboard mostra

| Aba | Conteúdo |
|-----|----------|
| 🎯 **Fronteira Eficiente** | Fronteira de Markowitz, nuvem de Monte Carlo (8k+ carteiras coloridas pelo Sharpe), Linha do Mercado de Capitais (CML) e as duas carteiras ótimas destacadas. |
| ⚖️ **Composição** | Pesos de cada ativo nas duas carteiras (gráficos de barras). |
| 📊 **Desempenho** | Evolução de R\$ 1,00 investido vs. carteira igualmente ponderada e o **drawdown** de cada estratégia. |
| 🔗 **Correlações** | Mapa de calor das correlações entre os ativos selecionados. |
| 🗃️ **Dados** | Tabela detalhada de pesos com barras de progresso e exportação em CSV. |

Indicadores (retorno esperado, volatilidade e índice de Sharpe) são exibidos
em **cards de métricas** no topo.

### Parâmetros ajustáveis (barra lateral)
- Janela histórica (1 a 10 anos);
- Taxa livre de risco (a.a.) — usada no Sharpe e na CML;
- Peso máximo por ativo (controle de concentração);
- Nº de carteiras na simulação de Monte Carlo;
- **Modo demonstração (offline)** — usa preços sintéticos quando não há
  acesso ao `yfinance` (firewall, sala de aula sem internet etc.).

---

## 🚀 Como executar

```bash
# 1. Instale as dependências
pip install -r requirements.txt

# 2. Rode o dashboard
streamlit run dashboard.py
```

O navegador abrirá automaticamente em `http://localhost:8501`.

> Se o Yahoo Finance estiver indisponível, o app cai automaticamente no
> **modo demonstração** com dados sintéticos, sem quebrar.

---

## 🗂️ Estrutura

```
04 - Otimização de Carteiras BOVESPA/
├── dashboard.py        # Interface Streamlit (camada visual)
├── otimizacao.py       # Núcleo analítico (Markowitz, sem dependência visual)
├── requirements.txt    # Dependências
└── README.md
```

A separação entre **lógica** (`otimizacao.py`) e **interface** (`dashboard.py`)
permite reutilizar as funções de otimização em notebooks e testes.

---

## 🧮 Metodologia

1. **Retornos**: logarítmicos diários, anualizados em 252 pregões.
2. **Risco**: matriz de covariância anualizada dos retornos.
3. **Mínima variância**: minimiza `wᵀ Σ w` sujeito a `Σ wᵢ = 1`, `0 ≤ wᵢ ≤ peso_max`.
4. **Máximo Sharpe**: maximiza `(wᵀμ − r_f) / √(wᵀ Σ w)` com as mesmas restrições.
5. **Fronteira eficiente**: menor risco para cada retorno-alvo.
6. **Otimização**: `scipy.optimize.minimize` (SLSQP) com restrição de orçamento.

---

> ⚠️ **Aviso**: conteúdo educacional. Não constitui recomendação de
> investimento. Resultados baseados em dados históricos.
