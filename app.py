"""Painel Web Local — Organizador Estatístico e Combinatório da Mega-Sena."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Garante imports do pacote src/
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.analytics.stats import cooccurrence_matrix, summary_report
from src.backtest.simulator import backtest_against_history, monte_carlo_simulation
from src.constants import DEFAULT_SINGLE_BET_PRICE, THEORETICAL_MEAN_SUM
from src.data.fetcher import fetch_official_draws, generate_demo_dataset, load_from_file
from src.data.storage import MegaSenaStorage
from src.manager.checker import check_games_against_draw, export_games_csv, export_games_txt
from src.optimizer.covering import evaluate_portfolio_coverage
from src.optimizer.generator import (
    budget_comparison_table,
    run_budget_strategy,
    run_covering_strategy,
)
from src.optimizer.scoring import (
    ProfileFilterConfig,
    anti_popularity_score,
    profile_typicality_score,
)

st.set_page_config(
    page_title="Mega-Sena Organizer",
    page_icon="🍀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilo visual limpo para bolinhas da Mega-Sena e cartões
st.markdown(
    """
    <style>
    .ball-row { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 10px 0; }
    .ball {
        display: inline-flex; align-items: center; justify-content: center;
        width: 34px; height: 34px; border-radius: 50%;
        background: linear-gradient(135deg, #16a34a, #15803d);
        color: #ffffff; font-weight: 700; font-size: 14px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.18);
    }
    .ball-hit {
        background: linear-gradient(135deg, #f59e0b, #d97706);
    }
    .ball-small {
        width: 28px; height: 28px; font-size: 12px;
    }
    .disclaimer-box {
        padding: 10px 14px; border-radius: 8px;
        border-left: 4px solid #16a34a;
        background-color: rgba(22, 163, 74, 0.08);
        font-size: 0.9rem; margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_balls(numbers: list[int], hits: set[int] | None = None, small: bool = False) -> str:
    hits = hits or set()
    size_cls = " ball-small" if small else ""
    items = []
    for n in sorted(numbers):
        hit_cls = " ball-hit" if n in hits else ""
        items.append(f'<span class="ball{size_cls}{hit_cls}">{n:02d}</span>')
    return f'<div class="ball-row">{"".join(items)}</div>'


@st.cache_resource
def get_storage() -> MegaSenaStorage:
    return MegaSenaStorage()


storage = get_storage()

# Inicializa base de demonstração caso o banco esteja vazio na primeira abertura
if storage.get_draw_summary()["total"] == 0:
    storage.upsert_draws(generate_demo_dataset(n_draws=2800, seed=42))

# ---------------- SIDEBAR ----------------
st.sidebar.title("🍀 Mega-Sena Organizer")
st.sidebar.caption("Organização combinatória, análise estatística e simulação")

page = st.sidebar.radio(
    "Navegação",
    [
        "📊 Estatísticas & Volante",
        "🎯 Cobertura por Orçamento",
        "🧮 Fechamentos (Covering)",
        "🧪 Simulador & Auditoria",
        "✅ Conferidor & Meus Jogos",
    ],
    help="Escolha qual módulo do organizador deseja usar.",
)

with st.sidebar.expander("❓ Guia rápido do painel", expanded=False):
    st.markdown(
        """
        **Fluxo recomendado:**
        1. **Base de Concursos**: sincronize com a Caixa ou importe a planilha oficial (`.xlsx`/`.csv`).
        2. **📊 Estatísticas**: audite a uniformidade e veja o perfil típico dos sorteios.
        3. **🎯 Cobertura** ou **🧮 Fechamentos**: gere sua carteira otimizada ou com garantia matemática.
        4. **🧪 Simulador**: teste a carteira no histórico ou em milhares de sorteios Monte Carlo.
        5. **✅ Conferidor**: salve, exporte (TXT/CSV) e confira seus jogos contra resultados reais.
        """
    )

st.sidebar.divider()
single_bet_price = st.sidebar.number_input(
    "Valor da aposta simples (6 dezenas) — R$",
    min_value=1.0,
    max_value=50.0,
    value=float(DEFAULT_SINGLE_BET_PRICE),
    step=0.50,
    format="%.2f",
    help=(
        "Preço unitário de 1 jogo simples de 6 dezenas. "
        "Usado para calcular quantos jogos cabem no orçamento, custo de fechamentos e custo acumulado no backtest."
    ),
)

st.sidebar.divider()
st.sidebar.subheader("Base de Concursos")
draw_summary = storage.get_draw_summary()
is_demo = "demo_simulado" in (draw_summary["sources"] or "")

st.sidebar.metric(
    "Concursos na base",
    f"{draw_summary['total']:,}".replace(",", "."),
    help="Total de sorteios gravados localmente em SQLite (data/megasena.db).",
)
if draw_summary["latest"]:
    latest = draw_summary["latest"]
    st.sidebar.caption(
        f"Último: **#{latest['concurso']}** ({latest['data']})"
        + (" — ⚠️ *Base simulada*" if is_demo else " — ✅ *Dados importados*")
    )
    latest_nums = [latest[f"d{i}"] for i in range(1, 7)]
    st.sidebar.markdown(render_balls(latest_nums, small=True), unsafe_allow_html=True)

if st.sidebar.button(
    "🔄 Sincronizar Online (Caixa)",
    width="stretch",
    help="Tenta baixar automaticamente o histórico oficial da Caixa (.xlsx) ou via API pública.",
):
    with st.sidebar.status("Baixando resultados oficiais...", expanded=False) as status:
        try:
            records, src = fetch_official_draws()
            storage.clear_draws()
            count = storage.upsert_draws(records)
            status.update(label=f"{count} concursos sincronizados ({src})!", state="complete")
            st.rerun()
        except Exception as exc:
            status.update(label="Falha na sincronização online", state="error")
            st.sidebar.error(str(exc))

uploaded = st.sidebar.file_uploader(
    "Importar planilha oficial (.xlsx / .csv)",
    type=["xlsx", "xls", "csv"],
    help="Baixe o histórico oficial da Caixa em Excel/CSV e importe aqui para substituir a base atual.",
)
if uploaded is not None:
    if st.sidebar.button(
        "📥 Carregar arquivo enviado",
        width="stretch",
        help="Lê as colunas de concurso, dezenas e rateios do arquivo enviado e grava no banco local.",
    ):
        try:
            records = load_from_file(uploaded, filename=uploaded.name)
            storage.clear_draws()
            count = storage.upsert_draws(records)
            st.sidebar.success(f"{count} concursos importados de {uploaded.name}!")
            st.rerun()
        except Exception as exc:
            st.sidebar.error(f"Erro ao importar arquivo: {exc}")

with st.sidebar.expander("Opções da base"):
    if st.button(
        "Restaurar base demo (2.800 sorteios)",
        width="stretch",
        help="Substitui a base atual por 2.800 sorteios aleatórios uniformes para testes offline.",
    ):
        storage.clear_draws()
        storage.upsert_draws(generate_demo_dataset(n_draws=2800, seed=42))
        st.rerun()

draws_df = storage.get_draws_df()


def _save_set_widget(
    key_prefix: str,
    games: list[list[int]],
    estrategia: str,
    total_cost: float,
    default_notes: str = "",
) -> None:
    """Bloco reutilizável para salvar e exportar uma carteira gerada."""
    st.subheader("Salvar ou Exportar Carteira")
    st.caption(
        "Salve a carteira no banco local para conferir resultados depois na aba **Conferidor & Meus Jogos** "
        "ou exporte os jogos prontos para preenchimento."
    )
    c1, c2 = st.columns([2, 1])
    with c1:
        nome = st.text_input(
            "Nome da carteira / bolão",
            value=f"{estrategia} ({len(games)} jogos)",
            key=f"{key_prefix}_name",
            help="Identificador amigável para localizar esta carteira em 'Meus Jogos'.",
        )
        notas = st.text_input(
            "Notas (opcional)",
            value=default_notes,
            key=f"{key_prefix}_notes",
            help="Observações livres (ex.: concurso alvo, participantes do bolão ou parâmetros usados).",
        )
    with c2:
        st.write("")
        st.write("")
        if st.button(
            "💾 Salvar em Meus Jogos",
            key=f"{key_prefix}_save",
            width="stretch",
            help="Grava esta carteira e os scores de cada bilhete no SQLite local (data/megasena.db).",
        ):
            s_anti = [anti_popularity_score(g) for g in games]
            s_perf = [profile_typicality_score(g) for g in games]
            set_id = storage.save_game_set(
                nome=nome.strip() or f"Carteira {len(games)} jogos",
                estrategia=estrategia,
                games=games,
                custo_estimado=total_cost,
                notas=notas,
                scores_antipop=s_anti,
                scores_perfil=s_perf,
            )
            st.success(f"Carteira salva com sucesso (ID #{set_id})! Confira na aba 'Conferidor & Meus Jogos'.")

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "📄 Exportar TXT (pronto para volante)",
            data=export_games_txt(games, title=nome),
            file_name=f"{key_prefix}_jogos.txt",
            mime="text/plain",
            width="stretch",
            help="Arquivo de texto limpo com um jogo por linha, ideal para impressão ou preenchimento manual.",
        )
    with d2:
        st.download_button(
            "📊 Exportar CSV",
            data=export_games_csv(games),
            file_name=f"{key_prefix}_jogos.csv",
            mime="text/csv",
            width="stretch",
            help="Planilha com colunas (jogo, d1..d6) compatível com Excel e Google Sheets.",
        )


# ==============================================================================
# PÁGINA 1: ESTATÍSTICAS & VOLANTE
# ==============================================================================
if page == "📊 Estatísticas & Volante":
    st.title("📊 Análise Estatística & Mapa do Volante")
    if is_demo:
        st.info(
            "Você está visualizando a **base de demonstração simulada** (2.800 sorteios uniformes). "
            "Use a barra lateral para sincronizar com a Caixa ou importar a planilha oficial `.xlsx`/`.csv`."
        )

    st.markdown(
        '<div class="disclaimer-box">'
        "<b>Nota metodológica:</b> Cada sorteio da Mega-Sena é independente e equiprovável. "
        "As análises abaixo servem para auditar a aleatoriedade dos dados e entender o <b>perfil típico</b> "
        "das combinações — não para prever dezenas futuras."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.expander("ℹ️ Como funciona esta aba e o que significa cada métrica?", expanded=False):
        st.markdown(
            """
            Esta tela analisa todos os sorteios carregados na base para responder duas perguntas:
            **os sorteios se comportam de forma aleatória/justa?** e **qual é a cara estatística típica de uma combinação sorteada?**

            * **Soma média das dezenas**: a média matemática teórica da soma de 6 dezenas entre `01` e `60` é **183,0**.
            * **Qui-Quadrado (χ²) e p-valor**: teste de aderência que compara quantas vezes cada dezena saiu com a média esperada. Se `p-valor ≥ 0,05`, o teste conclui **Uniforme** (as diferenças observadas são flutuações normais do acaso).
            * **🗺️ Mapa do Volante**: mostra a frequência de cada dezena exatamente na posição física do cartão `6 × 10`.
            * **📈 Frequência & Atraso**: exibe quantas vezes cada dezena saiu, o desvio frente ao esperado e o **atraso atual** (há quantos concursos ela não é sorteada), além do atraso médio e máximo.
            * **⚖️ Distribuições de Perfil**: resume como os sorteios se distribuem em **soma**, **pares/ímpares**, **quadrantes ocupados** (4 blocos de `3 × 5` no volante) e **faixa de datas (`01–31`)**.
            * **🔗 Co-ocorrência**: lista os 25 pares de dezenas que mais saíram juntos no mesmo concurso.
            """
        )

    rep = summary_report(draws_df)
    chi = rep["chi_square"]
    num_stats = rep["number_stats"]
    profiles = rep["profiles"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Concursos analisados",
        f"{rep['n_draws']:,}".replace(",", "."),
        help="Quantidade total de concursos presentes na base atual.",
    )
    k2.metric(
        "Soma média das dezenas",
        f"{rep['mean_sum']:.1f}",
        delta=f"Teórica: {THEORETICAL_MEAN_SUM:.1f}",
        help="Média da soma das 6 dezenas sorteadas. Em sorteios uniformes, tende a 183,0.",
    )
    k3.metric(
        "Qui-Quadrado (χ²)",
        f"{chi['chi2']:.2f}",
        delta=f"p-valor = {chi['p_value']:.4f}",
        help="Mede o quanto as frequências observadas das 60 dezenas se afastam de uma distribuição perfeitamente uniforme.",
    )
    k4.metric(
        "Teste de Uniformidade (α=5%)",
        "Uniforme" if chi["is_uniform_5pct"] else "Desvio detectado",
        delta=f"Esperado: {chi['expected']:.1f}/dezena",
        help="Se p-valor ≥ 0,05, não há evidência estatística de viés (comportamento compatível com sorteio justo).",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🗺️ Mapa do Volante", "📈 Frequência & Atraso", "⚖️ Distribuições de Perfil", "🔗 Co-ocorrência"]
    )

    with tab1:
        st.subheader("Frequência Histórica no Layout do Volante (6 × 10)")
        st.caption(
            "Cada célula representa uma dezena na posição exata do bilhete físico. "
            "Tons mais escuros indicam mais aparições no histórico carregado."
        )
        heatmap = rep["heatmap"]
        labels = np.array([[f"{r * 10 + c + 1:02d}\n({heatmap[r, c]})" for c in range(10)] for r in range(6)])
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=heatmap,
                text=labels,
                texttemplate="%{text}",
                textfont={"size": 12},
                colorscale="Greens",
                hovertemplate="Linha %{y}, Coluna %{x}<br>Frequência: %{z}<extra></extra>",
            )
        )
        fig_hm.update_layout(
            height=420,
            xaxis=dict(title="Coluna (terminação)", tickmode="array", tickvals=list(range(10)), ticktext=[str(i) for i in range(1, 10)] + ["0"]),
            yaxis=dict(title="Linha (faixa)", tickmode="array", tickvals=list(range(6)), ticktext=["01–10", "11–20", "21–30", "31–40", "41–50", "51–60"], autorange="reversed"),
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_hm, width="stretch")

    with tab2:
        st.caption(
            "Compare a frequência de cada dezena com a média esperada (linha tracejada) ou veja há quantos concursos cada número está atrasado."
        )
        sort_by = st.selectbox(
            "Ordenar dezenas por:",
            ["Número (01 a 60)", "Mais sorteadas (Frequência)", "Maior atraso atual"],
            help="Altera a ordenação e a métrica exibida no gráfico de barras.",
        )
        df_plot = num_stats.copy()
        if sort_by == "Mais sorteadas (Frequência)":
            df_plot = df_plot.sort_values("frequencia", ascending=False)
        elif sort_by == "Maior atraso atual":
            df_plot = df_plot.sort_values("atraso_atual", ascending=False)

        df_plot["dezena_str"] = df_plot["dezena"].map(lambda x: f"{x:02d}")
        metric_y = "atraso_atual" if sort_by == "Maior atraso atual" else "frequencia"
        fig_bar = px.bar(
            df_plot,
            x="dezena_str",
            y=metric_y,
            color=metric_y,
            color_continuous_scale="Greens" if metric_y == "frequencia" else "Oranges",
            labels={"dezena_str": "Dezena", "frequencia": "Frequência", "atraso_atual": "Concursos em atraso"},
        )
        if metric_y == "frequencia":
            fig_bar.add_hline(y=chi["expected"], line_dash="dash", line_color="#ef4444", annotation_text="Média esperada")
        fig_bar.update_layout(height=380, xaxis_type="category", margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_bar, width="stretch")

        st.dataframe(
            num_stats[["dezena", "frequencia", "percentual", "desvio_esperado", "atraso_atual", "atraso_medio", "atraso_maximo", "quadrante"]],
            width="stretch",
            hide_index=True,
        )

    with tab3:
        st.caption(
            "Estes gráficos mostram a faixa mais comum dos sorteios — útil como referência ao configurar os filtros de perfil na aba 'Cobertura por Orçamento'."
        )
        c_left, c_right = st.columns(2)
        with c_left:
            fig_sum = px.histogram(
                profiles,
                x="soma",
                nbins=35,
                title="Distribuição da Soma das 6 Dezenas",
                color_discrete_sequence=["#16a34a"],
            )
            fig_sum.add_vline(x=THEORETICAL_MEAN_SUM, line_dash="dash", line_color="#ef4444", annotation_text="Média teórica (183)")
            fig_sum.update_layout(height=360)
            st.plotly_chart(fig_sum, width="stretch")

        with c_right:
            even_counts = profiles["pares"].value_counts().sort_index().reset_index()
            even_counts.columns = ["pares", "ocorrencias"]
            even_counts["rotulo"] = even_counts["pares"].map(lambda p: f"{p}P / {6 - p}I")
            fig_par = px.bar(
                even_counts,
                x="rotulo",
                y="ocorrencias",
                title="Equilíbrio Par / Ímpar nos Sorteios",
                color_discrete_sequence=["#0284c7"],
            )
            fig_par.update_layout(height=360)
            st.plotly_chart(fig_par, width="stretch")

        c_b1, c_b2 = st.columns(2)
        with c_b1:
            q_counts = profiles["quadrantes_ocupados"].value_counts().sort_index().reset_index()
            q_counts.columns = ["quadrantes", "ocorrencias"]
            fig_q = px.bar(
                q_counts,
                x="quadrantes",
                y="ocorrencias",
                title="Quadrantes Ocupados no Volante",
                color_discrete_sequence=["#7c3aed"],
            )
            fig_q.update_layout(height=320)
            st.plotly_chart(fig_q, width="stretch")

        with c_b2:
            d_counts = profiles["datas_1_31"].value_counts().sort_index().reset_index()
            d_counts.columns = ["datas_1_31", "ocorrencias"]
            fig_d = px.bar(
                d_counts,
                x="datas_1_31",
                y="ocorrencias",
                title="Quantidade de Números entre 01 e 31 (Faixa de Datas)",
                color_discrete_sequence=["#ea580c"],
            )
            fig_d.update_layout(height=320)
            st.plotly_chart(fig_d, width="stretch")

    with tab4:
        st.subheader("Top 25 Pares que Mais Saíram Juntos")
        st.caption(
            "Conta quantas vezes cada dupla de dezenas apareceu no mesmo concurso histórico (análise descritiva da matriz 60 × 60)."
        )
        _, top_pairs = cooccurrence_matrix(draws_df)
        fig_pairs = px.bar(
            top_pairs.head(20),
            x="par",
            y="ocorrencias",
            color="ocorrencias",
            color_continuous_scale="Teal",
        )
        fig_pairs.update_layout(height=360, xaxis_type="category")
        st.plotly_chart(fig_pairs, width="stretch")
        st.dataframe(top_pairs, width="stretch", hide_index=True)


# ==============================================================================
# PÁGINA 2: COBERTURA POR ORÇAMENTO
# ==============================================================================
elif page == "🎯 Cobertura por Orçamento":
    st.title("🎯 Organizador de Cobertura Máxima por Orçamento")
    st.markdown(
        '<div class="disclaimer-box">'
        "Este motor distribui seu orçamento em jogos simples de 6 dezenas <b>minimizando sobreposição</b> "
        "(maximizando dezenas, pares, ternos e quadras únicas cobertas) e <b>evitando padrões populares</b> "
        "que aumentam a divisão de prêmio."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.expander("ℹ️ Como funciona a Cobertura por Orçamento?", expanded=False):
        st.markdown(
            """
            O otimizador gera milhares de combinações válidas e escolhe, passo a passo, os cartões que trazem o **maior ganho de cobertura combinatória** sem desperdiçar dinheiro repetindo quase os mesmos números.

            * **Pesos (Diversidade, Anti-Popularidade e Perfil Típico)**: permitem ajustar a prioridade do gerador.
              * **Diversidade / Cobertura**: espalha os jogos para maximizar dezenas, pares e ternos únicos.
              * **Anti-Popularidade (0–100)**: penaliza combinações muito jogadas por pessoas — excesso de datas (`01–31`), números consecutivos, progressões aritméticas, múltiplos de 5, concentrações em linhas/colunas/diagonais e sequências famosas (`04-08-15-16-23-42`). Não altera a chance de ganhar, mas **reduz o risco de dividir o prêmio**.
              * **Perfil Estatístico Típico (0–100)**: aproxima o jogo da região central da distribuição (soma perto de `183`, equilíbrio par/ímpar perto de `3P/3I` e bom espalhamento nos quadrantes).
            * **Eficiência de Ternos e Quadras**: indica que percentual das combinações de 3 e 4 dezenas dos seus cartões são únicas (quanto mais perto de `100%`, menor o desperdício por sobreposição).
            """
        )

    col_cfg, col_filt = st.columns(2)
    with col_cfg:
        st.subheader("Orçamento & Diversidade")
        budget = st.number_input(
            "Orçamento total (R$)",
            min_value=float(single_bet_price),
            max_value=5000.0,
            value=float(single_bet_price * 12),
            step=float(single_bet_price),
            help="Valor total disponível para distribuir em apostas simples de 6 dezenas.",
        )
        n_est = int(budget // single_bet_price)
        st.caption(f"Equivale a **{n_est} jogos simples** de 6 dezenas (R$ {n_est * single_bet_price:.2f}).")

        max_overlap = st.slider(
            "Sobreposição máxima desejada entre dois cartões",
            min_value=0,
            max_value=4,
            value=2,
            help=(
                "Número máximo de dezenas repetidas desejado entre quaisquer dois cartões. "
                "Quanto menor, mais espalhados ficam os jogos pelo volante (cartões acima desse limite sofrem penalidade forte)."
            ),
        )
        w_div = st.slider(
            "Peso da Diversidade / Cobertura",
            0.0,
            2.0,
            1.2,
            0.1,
            help="Prioriza cobrir dezenas menos usadas, novos pares e novos ternos entre os cartões da carteira.",
        )
        w_anti = st.slider(
            "Peso Anti-Popularidade (evitar divisão)",
            0.0,
            2.0,
            0.7,
            0.1,
            help="Prioriza cartões com padrões menos apostados pelo público (menos datas 01–31, sem sequências óbvias ou desenhos no volante).",
        )
        w_prof = st.slider(
            "Peso do Perfil Estatístico Típico",
            0.0,
            2.0,
            0.3,
            0.1,
            help="Prioriza jogos mais próximos da zona central combinatória (soma próxima de 183, equilíbrio par/ímpar e vários quadrantes).",
        )
        seed = st.number_input(
            "Seed (reprodutibilidade)",
            min_value=1,
            max_value=999999,
            value=42,
            help="Semente do gerador aleatório: mesma seed + mesmos parâmetros gera exatamente os mesmos jogos; altere para sortear outra carteira.",
        )

    with col_filt:
        st.subheader("Restrições & Filtros Opcionais")
        all_60 = list(range(1, 61))
        fixed_nums = st.multiselect(
            "Dezenas fixas (até 5)",
            all_60,
            max_selections=5,
            help="Dezenas obrigatórias que aparecerão em todos os jogos gerados.",
        )
        excluded_nums = st.multiselect(
            "Dezenas excluídas",
            [n for n in all_60 if n not in fixed_nums],
            help="Dezenas removidas do universo de escolha (nunca aparecerão na carteira).",
        )

        use_filter = st.checkbox(
            "Aplicar filtros de perfil típico",
            value=True,
            help="Filtra os candidatos para manter apenas combinações dentro das faixas estruturais definidas abaixo.",
        )
        if use_filter:
            sum_range = st.slider(
                "Faixa de soma das dezenas",
                60,
                320,
                (125, 240),
                help="Intervalo permitido para a soma das 6 dezenas do cartão (a média teórica é 183).",
            )
            allowed_evens = st.multiselect(
                "Qtd. de pares permitidos",
                options=[0, 1, 2, 3, 4, 5, 6],
                default=[2, 3, 4],
                help="Exige que cada jogo tenha apenas as quantidades selecionadas de números pares (ex.: 2, 3 ou 4 pares).",
            )
            max_consec = st.slider(
                "Máximo de pares consecutivos",
                0,
                4,
                1,
                help="Limite de duplas seguidas no mesmo jogo (ex.: 14-15 conta como 1 par consecutivo).",
            )
            min_quads = st.slider(
                "Mínimo de quadrantes ocupados",
                1,
                4,
                3,
                help="Exige que as dezenas do jogo estejam espalhadas em pelo menos N dos 4 quadrantes do volante.",
            )
            max_dates = st.slider(
                "Máximo de números entre 01 e 31 (datas)",
                1,
                6,
                4,
                help="Limita dezenas na faixa de dias de calendário (01–31), que costumam ser super-apostadas por aniversários.",
            )
        else:
            sum_range, allowed_evens, max_consec, min_quads, max_dates = (21, 345), [0, 1, 2, 3, 4, 5, 6], 5, 1, 6

    if st.button("🚀 Gerar Carteira Otimizada", type="primary", width="stretch"):
        try:
            cfg = ProfileFilterConfig(
                enabled=use_filter,
                sum_min=sum_range[0],
                sum_max=sum_range[1],
                allowed_evens=tuple(allowed_evens) if allowed_evens else (2, 3, 4),
                max_consecutive_pairs=max_consec,
                min_quadrants=min_quads,
                max_dates_1_31=max_dates,
            )
            with st.spinner("Otimizando cobertura dos jogos..."):
                res = run_budget_strategy(
                    budget=budget,
                    single_bet_price=single_bet_price,
                    fixed_numbers=fixed_nums,
                    excluded_numbers=excluded_nums,
                    profile_filter=cfg,
                    weight_antipop=w_anti,
                    weight_profile=w_prof,
                    weight_diversity=w_div,
                    max_overlap=max_overlap,
                    seed=int(seed),
                )
            st.session_state["last_budget_result"] = res
            st.session_state["active_games"] = res["games"]
            st.session_state["active_pool"] = None
        except Exception as exc:
            st.error(str(exc))

    if "last_budget_result" in st.session_state:
        res = st.session_state["last_budget_result"]
        cov = res["coverage"]
        st.divider()
        st.subheader("Diagnóstico de Cobertura da Carteira")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(
            "Dezenas cobertas",
            f"{cov['unique_numbers']} / 60",
            f"{cov['number_coverage_pct']}%",
            help="Quantas das 60 dezenas do volante aparecem pelo menos uma vez na carteira.",
        )
        m2.metric(
            "Eficiência de Ternos",
            f"{cov['triple_efficiency_pct']}%",
            f"{cov['unique_triples']} únicos",
            help="Percentual de grupos de 3 dezenas únicos frente ao máximo teórico para essa quantidade de jogos (100% = zero ternos repetidos).",
        )
        m3.metric(
            "Eficiência de Quadras",
            f"{cov['quad_efficiency_pct']}%",
            f"{cov['unique_quads']} únicas",
            help="Percentual de grupos de 4 dezenas únicos frente ao máximo teórico (100% = nenhuma quadra desperdiçada em duplicidade).",
        )
        m4.metric(
            "Sobreposição Média / Máx",
            f"{cov['avg_overlap']} / {cov['max_overlap']}",
            help="Média e máximo de dezenas repetidas ao comparar todos os pares de cartões da carteira.",
        )
        m5.metric(
            "Anti-Popularidade Média",
            f"{cov['avg_antipop_score']} / 100",
            help="Média do score Anti-Popularidade dos cartões (quanto maior, menor a tendência de dividir prêmio com outros apostadores).",
        )

        # Balanço de exposição
        bal = cov["number_balance"]
        bal_df = pd.DataFrame({"dezena": [f"{k:02d}" for k in bal.keys()], "aparicoes": list(bal.values())})
        fig_bal = px.bar(
            bal_df,
            x="dezena",
            y="aparicoes",
            title="Balanço de Exposição — Quantas vezes cada dezena aparece na carteira",
            color_discrete_sequence=["#16a34a"],
        )
        fig_bal.update_layout(height=280, xaxis_type="category")
        st.plotly_chart(fig_bal, width="stretch")

        st.subheader(f"Jogos Gerados ({len(res['games'])} cartões — R$ {res['total_cost']:.2f})")
        st.caption(
            "Colunas: **score_antipop** (0–100, quanto maior menos óbvio/popular) e "
            "**score_perfil** (0–100, proximidade do perfil estatístico típico)."
        )
        st.dataframe(res["df"], width="stretch", hide_index=True)

        with st.expander("Visualizar cartões em formato de bolinhas"):
            for idx, g in enumerate(res["games"], start=1):
                st.markdown(f"**Jogo {idx:02d}** {render_balls(g, small=True)}", unsafe_allow_html=True)

        _save_set_widget(
            key_prefix="budget",
            games=res["games"],
            estrategia="Cobertura por Orçamento",
            total_cost=res["total_cost"],
            default_notes=f"Seed={seed}, max_overlap={max_overlap}",
        )

    st.divider()
    with st.expander("💡 Comparador: Apostas Simples Diversificadas vs. Aposta Múltipla (7 a 12 dezenas)"):
        st.caption(
            "Com o mesmo orçamento, uma aposta múltipla concentra todas as combinações dentro de poucas dezenas, "
            "enquanto apostas simples diversificadas espalham a cobertura por muito mais números do volante."
        )
        st.dataframe(budget_comparison_table(budget, single_bet_price), width="stretch", hide_index=True)


# ==============================================================================
# PÁGINA 3: FECHAMENTOS MATEMÁTICOS (COVERING DESIGNS)
# ==============================================================================
elif page == "🧮 Fechamentos (Covering)":
    st.title("🧮 Fechamentos Matemáticos (Desdobramentos)")
    st.markdown(
        '<div class="disclaimer-box">'
        "Um <b>fechamento C(v, 6, t, m)</b> usa matemática combinatória pura: você escolhe um pool de <b>v</b> dezenas "
        "e o algoritmo gera o menor conjunto compacto de cartões de 6 dezenas que <b>garante matematicamente pelo menos t acertos</b> "
        "(ex.: Quadra) sempre que <b>m</b> das dezenas sorteadas caírem dentro do seu pool."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.expander("ℹ️ Como funciona um Fechamento Matemático C(v, 6, t, m)?", expanded=False):
        st.markdown(
            """
            Em vez de apostar em todas as combinações possíveis de um grupo de dezenas (o que equivale a uma aposta múltipla muito cara), o **fechamento** seleciona apenas um subconjunto inteligente de cartões simples de 6 dezenas com uma **garantia condicionada**.

            * **Exemplo prático — `C(12, 6, 4, 5)`**:
              * `v = 12`: você escolhe 12 dezenas favoritas (o seu *pool*).
              * `t = 4` (Quadra) e `m = 5`: **se** 5 das 6 dezenas sorteadas estiverem dentro das suas 12, **pelo menos um** dos seus cartões garante **Quadra (4 acertos)** — gastando muito menos do que um volante múltiplo de 12 dezenas (que custaria 924 apostas simples).
            * **Como o algoritmo calcula**: usa *Greedy Set Cover* (escolhe primeiro os cartões que cobrem o maior número de cenários ainda descobertos) e depois aplica *Redundancy Pruning* (remove qualquer bilhete redundante cuja exclusão mantenha a cobertura intacta).
            * **Dica**: depois de gerar o fechamento, você pode provar a garantia na prática indo em **🧪 Simulador & Auditoria → Monte Carlo → Modo Auditoria de Fechamento**.
            """
        )

    num_stats = summary_report(draws_df)["number_stats"]

    st.subheader("1. Escolha o Pool de Dezenas")
    q1, q2, q3, q4 = st.columns(4)
    pool_size_quick = st.slider(
        "Tamanho para atalhos rápidos",
        8,
        16,
        12,
        help="Define quantas dezenas serão preenchidas automaticamente ao clicar em um dos 4 atalhos acima.",
    )

    if q1.button(
        "🎲 Pool Balanceado (60 → v)",
        width="stretch",
        help="Sorteia um pool aleatório de v dezenas entre 01 e 60.",
    ):
        # Escolhe dezenas espalhadas por todas as 6 linhas e 4 quadrantes
        rng = np.random.default_rng()
        picked = sorted(int(x) for x in rng.choice(np.arange(1, 61), size=pool_size_quick, replace=False))
        st.session_state["covering_pool"] = picked
    if q2.button(
        "🔥 Top Mais Frequentes",
        width="stretch",
        help="Preenche o pool com as v dezenas que mais saíram na base carregada.",
    ):
        st.session_state["covering_pool"] = sorted(
            int(x) for x in num_stats.sort_values("frequencia", ascending=False)["dezena"].head(pool_size_quick)
        )
    if q3.button(
        "⏳ Top Mais Atrasadas",
        width="stretch",
        help="Preenche o pool com as v dezenas há mais concursos sem sair.",
    ):
        st.session_state["covering_pool"] = sorted(
            int(x) for x in num_stats.sort_values("atraso_atual", ascending=False)["dezena"].head(pool_size_quick)
        )
    if q4.button(
        "🚫 Evitar Datas (Foco 32–60)",
        width="stretch",
        help="Concentra a maior parte do pool entre 32 e 60 para reduzir coincidência com jogos baseados em datas.",
    ):
        rng = np.random.default_rng()
        high = sorted(int(x) for x in rng.choice(np.arange(32, 61), size=max(pool_size_quick - 3, 6), replace=False))
        low = sorted(int(x) for x in rng.choice(np.arange(1, 32), size=min(3, pool_size_quick), replace=False))
        st.session_state["covering_pool"] = sorted(high + low)[:pool_size_quick]

    default_pool = st.session_state.get("covering_pool", [4, 11, 17, 23, 29, 34, 39, 44, 48, 52, 56, 59])
    pool = st.multiselect(
        "Dezenas selecionadas para o fechamento (recomendado: 9 a 15 dezenas)",
        options=list(range(1, 61)),
        default=default_pool,
        help="Todas as combinações geradas usarão exclusivamente dezenas deste grupo.",
    )
    if pool:
        st.markdown(render_balls(pool, small=True), unsafe_allow_html=True)

    st.subheader("2. Regra de Garantia Matemática")
    c1, c2, c3 = st.columns(3)
    with c1:
        guarantee_hits = st.selectbox(
            "Garantia mínima (t)",
            options=[4, 5, 3],
            format_func=lambda x: {4: "Quadra (4 acertos)", 5: "Quina (5 acertos)", 3: "Terno (3 acertos)"}[x],
            help="Quantidade mínima de acertos garantida em pelo menos 1 cartão quando a condição (m) acontecer.",
        )
    with c2:
        valid_m = [m for m in [4, 5, 6] if m >= guarantee_hits]
        if_hits = st.selectbox(
            "Condição: se acertar (m) no pool",
            options=valid_m,
            index=min(1, len(valid_m) - 1),
            format_func=lambda m: f"Se acertar {m} dezenas dentro do pool",
            help="Quantas das 6 dezenas sorteadas precisam cair dentro do seu pool para a garantia mínima (t) ser assegurada.",
        )
    with c3:
        limit_games = st.number_input(
            "Limite máx. de jogos (0 = sem limite / 100%)",
            min_value=0,
            max_value=500,
            value=0,
            step=1,
            help="Deixe 0 para fechar 100% da garantia, ou informe um teto de jogos para encaixar no seu orçamento e ver o % de cobertura atingido.",
        )

    prefer_anti = st.checkbox(
        "Usar score Anti-Popularidade como critério de desempate",
        value=True,
        help="Quando dois cartões cobrem exatamente a mesma quantidade de cenários novos, prioriza o cartão menos popular/óbvio.",
    )

    if st.button("🧮 Calcular Fechamento", type="primary", width="stretch"):
        if len(pool) < 7:
            st.warning("Selecione pelo menos 7 dezenas para montar um fechamento.")
        elif len(pool) > 18:
            st.warning("Para manter o cálculo rápido e econômico, selecione até 18 dezenas.")
        else:
            with st.spinner("Resolvendo cobertura combinatória (Greedy Set Cover + Pruning)..."):
                out = run_covering_strategy(
                    pool=pool,
                    guarantee_hits=guarantee_hits,
                    if_hits=if_hits,
                    max_games=int(limit_games) if limit_games > 0 else None,
                    single_bet_price=single_bet_price,
                    prefer_anti_popularity=prefer_anti,
                )
            st.session_state["last_covering_result"] = out
            st.session_state["active_games"] = out["games"]
            st.session_state["active_pool"] = sorted(pool)

    if "last_covering_result" in st.session_state:
        out = st.session_state["last_covering_result"]
        cov_res = out["covering"]
        port_cov = out["coverage"]
        st.divider()

        if cov_res.exact_guarantee:
            st.success(f"✅ {cov_res.note}")
        else:
            st.info(f"ℹ️ {cov_res.note}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Jogos necessários",
            len(out["games"]),
            help="Quantidade final de cartões simples após otimização e remoção de bilhetes redundantes.",
        )
        m2.metric(
            "Custo total",
            f"R$ {out['total_cost']:.2f}",
            help="Custo total calculado com base no valor unitário da aposta simples definido na barra lateral.",
        )
        m3.metric(
            "Cobertura da garantia",
            f"{cov_res.coverage_pct:.2f}%",
            help="Percentual de cenários de m acertos no pool em que a garantia mínima (t) está assegurada.",
        )
        m4.metric(
            "Anti-Popularidade Média",
            f"{port_cov['avg_antipop_score']} / 100",
            help="Média do score Anti-Popularidade dos cartões gerados no fechamento.",
        )

        st.dataframe(out["df"], width="stretch", hide_index=True)

        _save_set_widget(
            key_prefix="covering",
            games=out["games"],
            estrategia=f"Fechamento C({len(cov_res.pool)},6,{cov_res.target_hits},{cov_res.if_hits_in_pool})",
            total_cost=out["total_cost"],
            default_notes=f"Pool: {', '.join(f'{n:02d}' for n in cov_res.pool)}",
        )


# ==============================================================================
# PÁGINA 4: SIMULADOR (BACKTEST & MONTE CARLO)
# ==============================================================================
elif page == "🧪 Simulador & Auditoria":
    st.title("🧪 Simulador — Backtest Histórico & Monte Carlo")

    with st.expander("ℹ️ Como usar o Backtest Histórico e a Simulação Monte Carlo?", expanded=False):
        st.markdown(
            """
            Esta tela permite testar qualquer carteira (gerada agora ou salva em **Meus Jogos**) de duas maneiras complementares:

            * **📜 Backtest Histórico**: confere todos os cartões da carteira contra **cada concurso já existente na base**. Mostra quantos Ternos, Quadras, Quinas e Senas teriam ocorrido, custo acumulado e retorno ilustrativo. *(Não prevê o futuro — serve para dar noção realista da raridade das faixas de prêmio.)*
            * **🎲 Simulação Monte Carlo**: gera de 5.000 a 100.000 sorteios aleatórios novos e mede empiricamente as chances da sua carteira.
              * **Modo Auditoria de Fechamento**: trava os sorteios simulados para que sempre caiam exatamente `m` dezenas dentro do pool da carteira — ideal para **comprovar na prática** se um fechamento com garantia de Quadra realmente atinge `100%` em `≥ Quadra`.
            """
        )

    saved_sets = storage.list_game_sets()
    source_options = []
    if st.session_state.get("active_games"):
        source_options.append("Carteira atual da sessão")
    for s in saved_sets:
        source_options.append(f"#{s['id']} — {s['nome']} ({s['qtd_jogos']} jogos)")

    if not source_options:
        st.warning("Gere uma carteira nas abas 'Cobertura por Orçamento' ou 'Fechamentos' primeiro.")
    else:
        chosen = st.selectbox(
            "Escolha a carteira para simular:",
            source_options,
            help="Você pode simular a última carteira gerada nesta sessão ou qualquer carteira salva em 'Meus Jogos'.",
        )
        if chosen == "Carteira atual da sessão":
            sim_games = st.session_state["active_games"]
            sim_pool = st.session_state.get("active_pool")
        else:
            set_id = int(chosen.split("—")[0].replace("#", "").strip())
            sim_games = [g["dezenas"] for g in storage.get_games_by_set(set_id)]
            sim_pool = sorted({n for g in sim_games for n in g})

        st.caption(f"Carteira selecionada: **{len(sim_games)} jogos** | Custo por concurso: **R$ {len(sim_games) * single_bet_price:.2f}**")

        tab_bt, tab_mc = st.tabs(["📜 Backtest Histórico", "🎲 Simulação Monte Carlo"])

        with tab_bt:
            st.caption(
                "Testa esta carteira contra todos os concursos da base. Lembre-se: desempenho passado em "
                "sorteios aleatórios não garante desempenho futuro, mas ajuda a visualizar a frequência real de faixas."
            )
            if st.button("Executar Backtest Histórico", type="primary"):
                bt = backtest_against_history(sim_games, draws_df, single_bet_price=single_bet_price)
                b1, b2, b3, b4 = st.columns(4)
                b1.metric(
                    "Concursos testados",
                    f"{bt['n_draws']:,}".replace(",", "."),
                    help="Quantidade de concursos históricos comparados contra todos os cartões da carteira.",
                )
                b2.metric(
                    "Quadras / Quinas / Senas",
                    f"{bt['hits_counts'][4]} / {bt['hits_counts'][5]} / {bt['hits_counts'][6]}",
                    help="Total de bilhetes premiados em cada faixa ao longo de todo o histórico.",
                )
                b3.metric(
                    "Ternos (3 acertos)",
                    f"{bt['hits_counts'][3]:,}".replace(",", "."),
                    help="Acertos de 3 dezenas (não pagam prêmio na Mega-Sena, mas mostram proximidade).",
                )
                b4.metric(
                    "Concursos com prêmio",
                    bt["draws_with_prize"],
                    help="Número de concursos em que ao menos 1 cartão da carteira fez Quadra, Quina ou Sena.",
                )

                c1, c2, c3 = st.columns(3)
                c1.metric(
                    "Custo acumulado",
                    f"R$ {bt['total_cost']:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."),
                    help="Quanto custaria jogar esta carteira em todos os concursos da base.",
                )
                c2.metric(
                    "Prêmio estimado",
                    f"R$ {bt['estimated_return']:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."),
                    help="Usa os rateios reais da base (ou valores médios de referência quando estiverem zerados).",
                )
                c3.metric(
                    "ROI ilustrativo",
                    f"{bt['roi_pct']:.1f}%",
                    help="Retorno percentual ilustrativo: (Prêmio estimado − Custo acumulado) / Custo acumulado.",
                )

                if not bt["best_hits_df"].empty:
                    st.subheader("Concursos com Quadra ou superior")
                    st.dataframe(bt["best_hits_df"], width="stretch", hide_index=True)
                else:
                    st.info("Nenhum concurso com 4 ou mais acertos para esta carteira no histórico carregado.")

        with tab_mc:
            st.caption(
                "Executa milhares de sorteios aleatórios uniformes para medir a distribuição real de acertos "
                "e auditar garantias de fechamentos."
            )
            mc1, mc2 = st.columns(2)
            with mc1:
                n_sims = st.select_slider(
                    "Quantidade de sorteios sintéticos",
                    options=[5_000, 10_000, 25_000, 50_000, 100_000],
                    value=25_000,
                    help="Quanto maior o número de sorteios simulados, mais precisa é a estimativa das probabilidades.",
                )
            with mc2:
                cond_mode = st.checkbox(
                    "Modo Auditoria de Fechamento (condicionar m acertos dentro do pool da carteira)",
                    value=False,
                    help="Força cada sorteio simulado a ter exatamente m dezenas dentro do conjunto de números usados pela carteira.",
                )
                cond_m = (
                    st.selectbox(
                        "Acertos condicionados no pool (m)",
                        [4, 5, 6],
                        index=1,
                        help="Quantidade de dezenas sorteadas que cairão obrigatoriamente dentro do pool da carteira em cada simulação.",
                    )
                    if cond_mode
                    else None
                )

            if st.button("Rodar Monte Carlo", type="primary"):
                pool_for_mc = sorted({n for g in sim_games for n in g}) if cond_mode else None
                if cond_mode and len(pool_for_mc) < cond_m:
                    st.error("Pool insuficiente para a condição selecionada.")
                else:
                    with st.spinner(f"Simulando {n_sims:,} sorteios...".replace(",", ".")):
                        mc = monte_carlo_simulation(
                            games=sim_games,
                            n_simulations=n_sims,
                            conditioned_pool=pool_for_mc,
                            conditioned_hits_in_pool=cond_m,
                        )
                    r1, r2, r3, r4 = st.columns(4)
                    r1.metric("Simulações", f"{mc['n_simulations']:,}".replace(",", "."))
                    r2.metric(
                        "≥ Quadra (%)",
                        f"{mc['prob_quadra_or_more_pct']:.3f}%",
                        f"{mc['sim_at_least_quadra']} sorteios",
                        help="Percentual de sorteios simulados em que o melhor cartão da carteira fez 4, 5 ou 6 acertos.",
                    )
                    r3.metric(
                        "≥ Quina (%)",
                        f"{mc['prob_quina_or_more_pct']:.4f}%",
                        f"{mc['sim_at_least_quina']} sorteios",
                        help="Percentual de sorteios simulados em que o melhor cartão fez 5 ou 6 acertos.",
                    )
                    r4.metric(
                        "Sena (%)",
                        f"{mc['prob_sena_pct']:.5f}%",
                        f"{mc['sim_sena']} sorteios",
                        help="Percentual de sorteios simulados em que algum cartão cravou as 6 dezenas.",
                    )

                    dist_df = pd.DataFrame(
                        {
                            "melhor_acerto": [f"{k} acertos" for k in range(7)],
                            "sorteios": [mc["max_hit_distribution"][k] for k in range(7)],
                        }
                    )
                    fig_mc = px.bar(
                        dist_df,
                        x="melhor_acerto",
                        y="sorteios",
                        title="Distribuição do Melhor Acerto da Carteira por Sorteio Simulado",
                        color_discrete_sequence=["#0284c7"],
                    )
                    st.plotly_chart(fig_mc, width="stretch")


# ==============================================================================
# PÁGINA 5: CONFERIDOR & MEUS JOGOS
# ==============================================================================
elif page == "✅ Conferidor & Meus Jogos":
    st.title("✅ Conferidor Automático & Meus Jogos")

    with st.expander("ℹ️ Como gerenciar e conferir seus jogos salvos?", expanded=False):
        st.markdown(
            """
            Todas as carteiras salvas pelo botão **💾 Salvar em Meus Jogos** (nas abas *Cobertura por Orçamento* e *Fechamentos*) ficam guardadas localmente em `data/megasena.db`.

            * **Exportar TXT / CSV**: baixe os cartões formatados para preencher no volante ou abrir em planilhas.
            * **Conferir contra Resultado**: compare automaticamente toda a carteira contra o **último concurso da base**, contra **qualquer concurso específico** pelo número ou digitando **6 dezenas manualmente**.
            * As bolinhas acertadas em cada cartão aparecem destacadas em **laranja** na visualização expandida.
            """
        )

    saved_sets = storage.list_game_sets()
    if not saved_sets:
        st.info("Você ainda não salvou nenhuma carteira. Gere seus jogos nas abas anteriores e clique em **Salvar em Meus Jogos**.")
    else:
        sets_df = pd.DataFrame(saved_sets)[["id", "nome", "estrategia", "qtd_jogos", "custo_estimado", "criado_em", "notas"]]
        st.dataframe(sets_df, width="stretch", hide_index=True)

        selected_label = st.selectbox(
            "Selecione uma carteira para conferir ou gerenciar:",
            [f"#{s['id']} — {s['nome']} ({s['qtd_jogos']} jogos)" for s in saved_sets],
            help="Escolha uma carteira salva para exportar, excluir ou conferir contra um sorteio.",
        )
        sel_id = int(selected_label.split("—")[0].replace("#", "").strip())
        sel_meta = next(s for s in saved_sets if s["id"] == sel_id)
        sel_games_rows = storage.get_games_by_set(sel_id)
        sel_games = [g["dezenas"] for g in sel_games_rows]

        c_exp1, c_exp2, c_del = st.columns([1, 1, 1])
        with c_exp1:
            st.download_button(
                "📄 Exportar TXT",
                data=export_games_txt(sel_games, title=sel_meta["nome"]),
                file_name=f"carteira_{sel_id}.txt",
                width="stretch",
                help="Baixa os jogos em formato texto limpo, pronto para volante.",
            )
        with c_exp2:
            st.download_button(
                "📊 Exportar CSV",
                data=export_games_csv(sel_games),
                file_name=f"carteira_{sel_id}.csv",
                width="stretch",
                help="Baixa os jogos em planilha CSV (jogo, d1..d6).",
            )
        with c_del:
            if st.button(
                "🗑️ Excluir esta carteira",
                width="stretch",
                help="Remove permanentemente esta carteira e seus jogos do banco SQLite local.",
            ):
                storage.delete_game_set(sel_id)
                st.success("Carteira excluída.")
                st.rerun()

        st.divider()
        st.subheader("Conferir Carteira contra Resultado")
        mode = st.radio(
            "Origem do resultado:",
            ["Último concurso da base", "Escolher concurso da base", "Digitar 6 dezenas manualmente"],
            horizontal=True,
            help="Escolha se quer conferir contra um concurso já carregado na base ou digitar as 6 dezenas manualmente.",
        )

        drawn: list[int] = []
        if mode == "Último concurso da base" and draw_summary["latest"]:
            lat = draw_summary["latest"]
            drawn = [lat[f"d{i}"] for i in range(1, 7)]
            st.caption(f"Concurso **#{lat['concurso']}** ({lat['data']})")
        elif mode == "Escolher concurso da base" and not draws_df.empty:
            c_num = st.number_input(
                "Número do concurso",
                min_value=int(draws_df["concurso"].min()),
                max_value=int(draws_df["concurso"].max()),
                value=int(draws_df["concurso"].max()),
            )
            match = draws_df[draws_df["concurso"] == int(c_num)]
            if not match.empty:
                r = match.iloc[0]
                drawn = [int(r[f"d{i}"]) for i in range(1, 7)]
                st.caption(f"Concurso **#{int(r['concurso'])}** ({r['data']})")
            else:
                st.warning("Concurso não encontrado na base.")
        else:
            drawn = sorted(st.multiselect("Selecione as 6 dezenas sorteadas", list(range(1, 61)), max_selections=6))

        if len(drawn) == 6:
            st.markdown(render_balls(drawn, hits=set(drawn)), unsafe_allow_html=True)
            res_df = check_games_against_draw(sel_games, drawn)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Melhor acerto", int(res_df["acertos"].max()))
            k2.metric("Quadras (4)", int((res_df["acertos"] == 4).sum()))
            k3.metric("Quinas (5)", int((res_df["acertos"] == 5).sum()))
            k4.metric("Senas (6)", int((res_df["acertos"] == 6).sum()))

            st.dataframe(res_df, width="stretch", hide_index=True)

            with st.expander("Visualização destacada dos acertos nos cartões"):
                draw_set = set(drawn)
                for _, row in res_df.iterrows():
                    nums = [int(x) for x in row["dezenas"].split(" - ")]
                    tag = f" — **{row['faixa']}**" if row["faixa"] != "-" else ""
                    st.markdown(
                        f"**Jogo {int(row['jogo']):02d}** ({int(row['acertos'])} acertos{tag}) "
                        f"{render_balls(nums, hits=draw_set, small=True)}",
                        unsafe_allow_html=True,
                    )
