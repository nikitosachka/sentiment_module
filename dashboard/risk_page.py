import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.risk_scorer import RiskScorer, SpikeDetector

RISK_LEVEL_COLORS = {
    "Low":      "#2ECC71",
    "Medium":   "#F1C40F",
    "High":     "#E67E22",
    "Critical": "#E74C3C",
}

SIDE_COLORS = {
    "pro-Ukrainian": "#005BBB",
    "pro-Russian":   "#CC0000",
    "Neutral":       "#888888",
    "Unknown":       "#CCCCCC",
}

LIVE_PRESETS = {
    "Нейтральна новина": (
        "Міська рада затвердила оновлений графік роботи громадського транспорту на вихідні дні "
        "та повідомила про завершення планового ремонту тепломереж у центральному районі."
    ),
    "Тривожна / кризова": (
        "Зафіксовано черговий ракетний обстріл об'єктів енергетичної інфраструктури, "
        "у кількох районах міста оголошено повітряну тривогу та можливі аварійні відключення світла."
    ),
    "Токсична / маніпулятивна": (
        "ТЕРМІНОВО!!! ШОК!!! МАКСИМАЛЬНИЙ РЕПОСТ!!! Влада приховує правду — усе знищено, "
        "а ці ідіоти та покидьки мовчать! Поширте негайно всім знайомим!!!"
    ),
}


@st.cache_data(show_spinner="Сегментація та оцінювання ризиків каналів...", ttl=3600)
def compute_channel_risks(channels_path: str, validation_path: str, sample_size: int = 10_000) -> pd.DataFrame:
    from core.channel_clusterizer import ChannelClusterizer

    clusterizer = ChannelClusterizer(sample_size=sample_size)
    val_arg = validation_path if validation_path and os.path.exists(validation_path) else None
    df = clusterizer.fit_predict(channels_path, validation_path=val_arg)
    return RiskScorer().score_channels(df)


def generate_demo_spike_data(n: int = 1800) -> pd.DataFrame:
    """Синтетичні часові дані з двома контрольованими кризовими сплесками для демонстрації."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-03-01", "2024-02-28", periods=n, tz="UTC")
    sides = rng.choice(["pro-Ukrainian", "pro-Russian"], size=n, p=[0.45, 0.55])

    sentiments = []
    for d, s in zip(dates, sides):
        ym = d.strftime("%Y-%m")
        if ym == "2022-10" and s == "pro-Ukrainian":
            p_neg = 0.78
        elif ym == "2023-06" and s == "pro-Russian":
            p_neg = 0.74
        else:
            p_neg = 0.34 if s == "pro-Ukrainian" else 0.24
        p_pos = 0.15
        p_neu = 1.0 - p_neg - p_pos
        sentiments.append(rng.choice(["negative", "neutral", "positive"], p=[p_neg, p_neu, p_pos]))

    return pd.DataFrame({"date": dates, "side": sides, "sentiment": sentiments})


def _set_live_preset(text: str) -> None:
    st.session_state["live_text"] = text


def show_risk_page():
    st.title("⚠️ Моніторинг інформаційних ризиків")
    st.caption(
        "Інтегральний скоринг каналів (`RiskScorer`), детектор часових сплесків (`SpikeDetector`) "
        "та миттєва перевірка окремих повідомлень."
    )

    tab1, tab2, tab3 = st.tabs([
        "📊 Індекс ризику каналів",
        "📈 Детектор сплесків у часі",
        "🧪 Live-перевірка тексту",
    ])

    # ── TAB 1: RiskScorer ─────────────────────────────────────────────
    with tab1:
        scorer = RiskScorer()
        scored_df = None

        if "seg_df" in st.session_state:
            scored_df = scorer.score_channels(st.session_state["seg_df"])
            st.info("Використано результати HDBSCAN-сегментації з поточної сесії.", icon="ℹ️")
        else:
            col_cfg1, col_cfg2, col_cfg3 = st.columns([2, 2, 1])
            with col_cfg1:
                ch_path = st.text_input("Шлях до channels.csv", value="data/raw/channels.csv", key="risk_ch_path")
            with col_cfg2:
                val_path = st.text_input("Еталон (опціонально)", value="data/raw/leiden_clusters.csv", key="risk_val_path")
            with col_cfg3:
                st.write("")
                run_risk_btn = st.button(
                    "▶ Оцінити ризики на channels.csv (10 000)",
                    type="primary",
                    use_container_width=True,
                )

            if run_risk_btn:
                if not os.path.exists(ch_path):
                    st.error(f"Файл не знайдено: {ch_path}")
                else:
                    st.session_state["risk_scored_df"] = compute_channel_risks(ch_path, val_path, 10_000)

            scored_df = st.session_state.get("risk_scored_df")

        if scored_df is None:
            st.info("👈 Запустіть оцінювання ризиків вище або спершу виконайте сегментацію на сторінці «Сегментація каналів».")
        else:
            summary = scorer.get_risk_summary(scored_df)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("🔴 Критичний ризик",   f"{summary['critical_count']:,}")
            k2.metric("🟠 Високий ризик",     f"{summary['high_count']:,}")
            k3.metric("📊 Середній бал ризику", f"{summary['mean_score']} / 100")
            k4.metric("⚠️ Частка High+Critical", f"{summary['high_plus_pct']}%")

            st.divider()
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Розподіл за рівнями ризику")
                lvl_counts = scored_df["risk_level"].value_counts().reset_index()
                lvl_counts.columns = ["risk_level", "count"]
                fig_lvl = px.bar(
                    lvl_counts,
                    x="risk_level",
                    y="count",
                    color="risk_level",
                    color_discrete_map=RISK_LEVEL_COLORS,
                    category_orders={"risk_level": ["Low", "Medium", "High", "Critical"]},
                    labels={"risk_level": "Рівень ризику", "count": "Каналів"},
                    height=350,
                )
                fig_lvl.update_layout(plot_bgcolor="rgba(0,0,0,0)", showlegend=False, margin=dict(t=20, b=20))
                st.plotly_chart(fig_lvl, use_container_width=True)

            with c2:
                st.subheader("Масштаб аудиторії vs Індекс ризику")
                plot_src = scored_df.sample(n=min(5000, len(scored_df)), random_state=42)
                x_col = "log_participants" if "log_participants" in plot_src.columns else "risk_score"
                hover = [c for c in ["title", "username", "cluster_name", "risk_factors"] if c in plot_src.columns]
                fig_sc = px.scatter(
                    plot_src,
                    x=x_col,
                    y="risk_score",
                    color="risk_level",
                    color_discrete_map=RISK_LEVEL_COLORS,
                    hover_data=hover or None,
                    labels={"log_participants": "log1p(підписників)", "risk_score": "Risk Score"},
                    height=350,
                    opacity=0.7,
                )
                fig_sc.update_layout(plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=20, b=20))
                st.plotly_chart(fig_sc, use_container_width=True)

            st.divider()
            st.subheader("Реєстр каналів за рівнем ризику")
            f1, f2 = st.columns(2)
            with f1:
                selected_levels = st.multiselect(
                    "Рівні ризику",
                    ["Critical", "High", "Medium", "Low"],
                    default=["Critical", "High", "Medium"],
                )
            with f2:
                q_risk = st.text_input("Пошук каналу (назва або username)", value="", key="risk_search")

            filtered = scored_df[scored_df["risk_level"].isin(selected_levels)] if selected_levels else scored_df.copy()
            if q_risk.strip():
                q_low = q_risk.strip().lower()
                t_m = filtered["title"].fillna("").str.lower().str.contains(q_low, regex=False) if "title" in filtered.columns else False
                u_m = filtered["username"].fillna("").str.lower().str.contains(q_low, regex=False) if "username" in filtered.columns else False
                filtered = filtered[t_m | u_m]

            filtered = filtered.sort_values("risk_score", ascending=False)
            disp_cols = [
                c for c in [
                    "id", "title", "username", "participants_count",
                    "cluster_name", "risk_score", "risk_level", "risk_factors",
                ]
                if c in filtered.columns
            ]
            st.dataframe(filtered[disp_cols].head(500).reset_index(drop=True), use_container_width=True, height=380)
            st.download_button(
                "⬇️ Завантажити таблицю ризиків (CSV)",
                data=filtered[disp_cols].to_csv(index=False).encode("utf-8"),
                file_name="channel_risk_report.csv",
                mime="text/csv",
            )

    # ── TAB 2: SpikeDetector ──────────────────────────────────────────
    with tab2:
        if "sent_df" in st.session_state and not st.session_state["sent_df"].empty:
            spike_src = st.session_state["sent_df"]
            st.info("Використано результати аналізу тональності з поточної сесії.", icon="ℹ️")
        else:
            spike_src = generate_demo_spike_data()
            st.info("📌 Demo-режим: синтетичний часовий ряд із двома контрольними кризовими сплесками.", icon="ℹ️")

        s1, s2, s3 = st.columns(3)
        with s1:
            z_thr = st.slider("Поріг Z-score", 1.0, 3.0, 1.5, step=0.1)
        with s2:
            win = st.slider("Ковзне вікно (періоди)", 2, 6, 3, step=1)
        with s3:
            freq_label = st.selectbox("Гранулярність", ["Місяць (M)", "Тиждень (W)"], index=0)
            freq_code = "M" if "M" in freq_label else "W"

        detector = SpikeDetector()
        ts_df, alerts_df = detector.detect_spikes(
            spike_src,
            freq=freq_code,
            window=win,
            z_threshold=z_thr,
            min_posts=5,
        )

        group_present = "side" in ts_df.columns
        fig_spike = px.line(
            ts_df,
            x="period",
            y="neg_pct",
            color="side" if group_present else None,
            color_discrete_map=SIDE_COLORS if group_present else None,
            markers=True,
            height=400,
            labels={"period": "Період", "neg_pct": "% негативних постів", "side": "Сторона"},
        )
        if not alerts_df.empty:
            fig_spike.add_trace(
                go.Scatter(
                    x=alerts_df["period"],
                    y=alerts_df["neg_pct"],
                    mode="markers",
                    name="Аномальний сплеск",
                    marker=dict(color="#E74C3C", symbol="diamond", size=13, line=dict(width=1.5, color="#FFFFFF")),
                    text=[
                        f"{r.get('side', '')} | Z={r['z_score']} ({r['severity']})"
                        for _, r in alerts_df.iterrows()
                    ],
                    hoverinfo="text+x+y",
                )
            )
        fig_spike.update_layout(plot_bgcolor="rgba(0,0,0,0)", hovermode="x unified", margin=dict(t=20, b=20))
        fig_spike.update_xaxes(tickangle=45)
        st.plotly_chart(fig_spike, use_container_width=True)

        st.subheader(f"🚨 Зафіксовані алерти сплесків ({len(alerts_df)})")
        if alerts_df.empty:
            st.success("За обраним порогом Z-score аномальних сплесків не виявлено.")
        else:
            alert_cols = [
                c for c in ["period", "side", "neg_pct", "rolling_mean", "z_score", "severity", "post_count"]
                if c in alerts_df.columns
            ]
            st.dataframe(alerts_df[alert_cols], use_container_width=True)

    # ── TAB 3: Live Text Analyzer ─────────────────────────────────────
    with tab3:
        st.session_state.setdefault("live_text", LIVE_PRESETS["Токсична / маніпулятивна"])

        pcols = st.columns(3)
        for col, (label, sample_txt) in zip(pcols, LIVE_PRESETS.items()):
            col.button(
                f"📋 {label}",
                use_container_width=True,
                on_click=_set_live_preset,
                args=(sample_txt,),
            )

        user_text = st.text_area(
            "Введіть текст повідомлення для перевірки ризику",
            key="live_text",
            height=130,
        )
        use_xlm = st.toggle(
            "Використати XLM-RoBERTa (довше при першому запуску)",
            value=False,
        )

        if st.button("🔍 Проаналізувати текст", type="primary"):
            if not user_text.strip():
                st.warning("Введіть непорожній текст.")
            else:
                analyzer = None
                if use_xlm:
                    with st.spinner("Завантаження / запуск XLM-RoBERTa..."):
                        from core.sentiment_analyzer import SentimentAnalyzer
                        analyzer = st.session_state.get("_live_xlm_analyzer")
                        if analyzer is None:
                            analyzer = SentimentAnalyzer()
                            st.session_state["_live_xlm_analyzer"] = analyzer

                res = RiskScorer().analyze_text(user_text, use_transformer=use_xlm, analyzer=analyzer)
                st.caption(f"Рушій: **{res['engine']}** | Рівень: **{res['risk_level']}** | Тональність: **{res['sentiment']}** | Оцінка токсичності: **{res['toxicity_est']:.2f}**")

                gcol, bcol = st.columns(2)
                with gcol:
                    fig_g = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=res["risk_score"],
                            title={"text": f"Індекс ризику ({res['risk_level']})"},
                            gauge={
                                "axis": {"range": [0, 100]},
                                "bar": {"color": RISK_LEVEL_COLORS.get(res["risk_level"], "#333333")},
                                "steps": [
                                    {"range": [0, 35], "color": "#EAFAF1"},
                                    {"range": [35, 60], "color": "#FEF9E7"},
                                    {"range": [60, 80], "color": "#FDF2E9"},
                                    {"range": [80, 100], "color": "#FDEDEC"},
                                ],
                            },
                        )
                    )
                    fig_g.update_layout(height=280, margin=dict(t=40, b=10))
                    st.plotly_chart(fig_g, use_container_width=True)

                with bcol:
                    prob_df = pd.DataFrame({
                        "Клас": ["negative", "neutral", "positive"],
                        "Ймовірність": [res["neg"], res["neu"], res["pos"]],
                    })
                    fig_prob = px.bar(
                        prob_df,
                        x="Ймовірність",
                        y="Клас",
                        orientation="h",
                        color="Клас",
                        color_discrete_map={"negative": "#E74C3C", "neutral": "#95A5A6", "positive": "#2ECC71"},
                        range_x=[0, 1],
                        height=280,
                        title="Розподіл ймовірностей тональності",
                    )
                    fig_prob.update_layout(plot_bgcolor="rgba(0,0,0,0)", showlegend=False, margin=dict(t=40, b=10))
                    st.plotly_chart(fig_prob, use_container_width=True)

                st.markdown("**Очищений текст:**")
                st.code(res["clean_text"], language=None)
                st.markdown("**Виявлені фактори ризику:**")
                for factor in res["risk_factors"]:
                    st.markdown(f"- {factor}")


if __name__ == "__main__":
    st.set_page_config(page_title="Моніторинг ризиків", page_icon="⚠️", layout="wide")
    show_risk_page()
