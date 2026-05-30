# Import required libraries for the Streamlit app
import streamlit as st
import joblib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Import custom modules for calculations and plotting
import calculations
import plots


# Main function to run the Streamlit app
def main():
    st.set_page_config(layout="wide", page_title="Predykcja wyników meczów NBA", page_icon="🏀")

    base_path = Path(__file__).resolve().parent

    # Available models mapping: display name -> file name
    AVAILABLE_MODELS = {
        "CatBoost": "catboost_model.pkl",
        "LGBM": "lgbm_model.pkl"
    }

    # ── Resource / data loaders ──────────────────────────────────────────────
    @st.cache_resource
    def load_sklearn_model(model_filename):
        model_path = base_path / "data" / model_filename
        return joblib.load(model_path)


    @st.cache_resource
    def load_features():
        f_path = base_path / "data" / "features.json"
        with open(f_path, 'r') as f:
            return json.load(f)

    feature_names = load_features()

    # ── Data source selection ─────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Źródło danych")
        data_source = st.radio(
            "Jak chcesz załadować dane meczów?",
            ["🌐 Pobierz z NBA API", "💾 Wczytaj z lokalnego CSV"],
            index=0,
        )
        if data_source == "🌐 Pobierz z NBA API":
            season_options = {
                "2025/26": "2025-26",
                "2024-25": "2024-25",
                "2023-24": "2023-24",
                "2022-23": "2022-23",
                "2021-22": "2021-22",
                "2020-21": "2020-21"
            }
            selected_season = st.selectbox("Wybierz sezon", list(season_options.keys()), index=0)

        if data_source == "💾 Wczytaj z lokalnego CSV":
            uploaded_file = st.file_uploader("Wgraj plik CSV", type=["csv"])
        load_btn = st.button("🔄 Wczytaj dane")

    @st.cache_data
    def fetch_preprocessed_data(source: str, season_id: str = "", csv_bytes=None):
        if source == "csv" and csv_bytes is not None:
            import io
            raw = pd.read_csv(io.BytesIO(csv_bytes))
        else:
            print(f"Fetching and processing data from NBA API...{season_id}")
            raw = calculations.scrap_games(season_id=season_id)
        raw = calculations.transform_to_home_away_info(raw)
        raw = calculations.calculate_advanced_stats(raw)
        raw = calculations.calculate_win_loss_ratio(raw)
        df_raw = raw.copy()

        processed = calculations.stats_calc(raw)
        h_df = calculations.home_away(processed)
        a_df = calculations.away_home(processed)
        h_df, a_df = calculations.add_elo_ranking(h_df, a_df)
        df_final = calculations.final_calc(h_df, a_df)
        df_final = calculations.league_average(df_final)
        return df_final, df_raw, h_df

    if load_btn or "data_loaded" not in st.session_state:
        if data_source == "💾 Wczytaj z lokalnego CSV":
            if uploaded_file is None:
                st.warning("⚠️ Najpierw wgraj plik CSV.")
                st.stop()
            df, df_raw, h_df_eval = fetch_preprocessed_data("csv", csv_bytes=uploaded_file.read())
        else:
            df, df_raw, h_df_eval = fetch_preprocessed_data("scrape", season_id=season_options[selected_season])
        st.session_state["df"] = df
        st.session_state["df_raw"] = df_raw
        st.session_state["h_df_eval"] = h_df_eval
        st.session_state["data_loaded"] = True
    elif "df" in st.session_state:
        df = st.session_state["df"]
        df_raw = st.session_state["df_raw"]
        h_df_eval = st.session_state["h_df_eval"]
    else:
        st.info("👈 Wybierz źródło danych na pasku bocznym i kliknij **Wczytaj dane**.")
        st.stop()

    @st.cache_data
    def get_team_list(df):
        return sorted(df['team_name'].unique().tolist())

    team_names = get_team_list(df)

    # ── Session state ────────────────────────────────────────────────────────
    for key in ['prediction_home', 'prediction_away', 'home_color', 'away_color',
                'team_home', 'team_away', 'game', 'game_scaled', 'model_name']:
        if key not in st.session_state:
            st.session_state[key] = None

    @st.cache_data
    def compute_model_metrics(_h_df_eval, model_filename, _feature_names):
        from sklearn.metrics import accuracy_score, roc_auc_score
        X, y = calculations.build_eval_dataset(_h_df_eval, _feature_names)
        if X.empty or len(y.unique()) < 2:
            return None
        m = load_sklearn_model(model_filename)
        y_pred = m.predict(X)
        y_prob = m.predict_proba(X)[:, 1]
        return {
            'accuracy': round(accuracy_score(y, y_pred) * 100, 1),
            'roc_auc': round(roc_auc_score(y, y_prob), 3),
            'n_games': len(y),
        }

    # ── Main tabs ────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "🏀 Przewidywanie wyniku meczu",
        "📊 Statystyki drużyn",
        "📈 Analiza statystyczna",
    ])

    # ════════════════════════════════════════════════════════════════════════
    # TAB 1 – PRZEWIDYWANIE WYNIKU MECZU
    # ════════════════════════════════════════════════════════════════════════
    with tab1:
        st.title('🏀 Przewidywanie wyniku meczu NBA')

        model_options = list(AVAILABLE_MODELS.keys()) + ["Ensemble (Wszystkie modele)"]
        selected_model = st.selectbox(
            "🤖 Wybierz model predykcji:",
            model_options,
            key="model_selectbox",
        )

        col11, col12 = st.columns(2)
        with col11:
            team_home = st.selectbox("🏠 Drużyna gospodarz", team_names, key="team1_selectbox")
        with col12:
            team_away = st.selectbox(
                "✈️ Drużyna gości",
                [t for t in team_names if t != team_home],
                key="team2_selectbox",
            )

        if st.button("📈 Przewiduj", key='predict_button'):
            df_pred = df.drop_duplicates(subset=['team_name'], keep='first')
            try:
                game = calculations.create_game(df_pred, team_home, team_away)
                game_scaled = game[feature_names] #scaler.transform(game[feature_names])
                if selected_model == "Ensemble (Wszystkie modele)":
                    probs = []
                    for m_file in AVAILABLE_MODELS.values():
                        m_path = base_path / "data" / m_file
                        if m_path.exists():
                            m = load_sklearn_model(m_file)
                            probs.append(m.predict_proba(game_scaled)[0][1])
                    if not probs:
                        st.error("Nie znaleziono plików modelu.")
                        st.stop()
                    prediction_prob = float(np.mean(probs))
                    used_model = "Ensemble"
                else:
                    m_path = base_path / "data" / AVAILABLE_MODELS[selected_model]
                    if not m_path.exists():
                        st.error(f"Plik modelu '{AVAILABLE_MODELS[selected_model]}' nie został znaleziony.")
                        st.stop()
                    model = load_sklearn_model(AVAILABLE_MODELS[selected_model])
                    prediction_prob = float(model.predict_proba(game_scaled)[0][1])
                    used_model = selected_model

                prediction_home = round(prediction_prob * 100, 2)
                prediction_away = round(100 - prediction_home, 2)
                home_color = "green" if prediction_home > prediction_away else "red"
                away_color = "green" if prediction_away > prediction_home else "red"

                st.session_state.prediction_home = prediction_home
                st.session_state.prediction_away = prediction_away
                st.session_state.home_color = home_color
                st.session_state.away_color = away_color
                st.session_state.team_home = team_home
                st.session_state.team_away = team_away
                st.session_state.game = game
                st.session_state.game_scaled = game_scaled
                st.session_state.model_name = used_model

            except Exception as exc:
                st.error(f"Błąd predykcji: {exc}")


        if st.session_state.prediction_home is not None:
            hc = st.session_state.home_color
            ac = st.session_state.away_color
            h_prob = st.session_state.prediction_home
            a_prob = st.session_state.prediction_away

            st.markdown(f"""
            <div style="font-family:'Arial',sans-serif;font-size:24px;text-align:center;padding:20px 0;">
                <span style="font-weight:bold;color:{hc};">{st.session_state.team_home}</span>
                <span style="font-size:35px;font-weight:bold;color:{hc};"> {h_prob:.1f}%</span>
                <span style="font-size:25px;color:#888;"> vs </span>
                <span style="font-size:35px;font-weight:bold;color:{ac};">{a_prob:.1f}%</span>
                <span style="font-weight:bold;color:{ac};"> {st.session_state.team_away}</span>
            </div>
            """, unsafe_allow_html=True)

        if st.session_state.prediction_home is None:
            st.info("👈 Wybierz drużyny i model, a następnie kliknij **Przewiduj**.")
        else:
            shap, h2h = st.columns(2)
            with shap:
                st.subheader("🎯 Wyjaśnienie predykcji")
                used = st.session_state.model_name
                explain_model_name = used if used in AVAILABLE_MODELS else "CatBoost"
                explain_m_path = base_path / "data" / AVAILABLE_MODELS[explain_model_name]
                if explain_m_path.exists():
                    explain_model = load_sklearn_model(AVAILABLE_MODELS[explain_model_name])
                    plots.plot_shap_explanation(
                        explain_model,
                        explain_model_name,
                        st.session_state.game_scaled,
                        feature_names,
                        st.session_state.team_home,
                        st.session_state.team_away,
                        home_color=hc,
                        away_color=ac
                    )
                else:
                    st.warning("Nie znaleziono pliku modelu do wyjaśnienia.")

                with st.expander("📊 Skuteczność modelu - bieżący sezon", expanded=False):
                    eval_model_name = st.session_state.model_name if st.session_state.model_name in AVAILABLE_MODELS else "CatBoost"
                    eval_m_path = base_path / "data" / AVAILABLE_MODELS[eval_model_name]
                    if eval_m_path.exists():
                        metrics = compute_model_metrics(h_df_eval, AVAILABLE_MODELS[eval_model_name], feature_names)
                        if metrics:
                            mc1, mc2, mc3 = st.columns(3)
                            mc1.metric("Dokładność", f"{metrics['accuracy']}%")
                            mc2.metric("ROC-AUC", f"{metrics['roc_auc']}")
                            mc3.metric("Ocenionych meczów", f"{metrics['n_games']}")
                        else:
                            st.info("Za mało danych do obliczenia metryk.")
                    else:
                        st.warning("Nie znaleziono pliku modelu.")
                
                with h2h:
                    plots.plot_head_to_head(df_raw, [st.session_state.team_home, st.session_state.team_away], away_color=ac, home_color=hc)


    # ════════════════════════════════════════════════════════════════════════
    # TAB 2 – TEAM STATISTICS
    # ════════════════════════════════════════════════════════════════════════
    with tab2:
        df_display = calculations.col_rename(df.copy())

        column_categories = {
            "Statystyki ofensywne": [
                'Próby rzutów z gry', 'Trafione trójki',
                'Trafione rzuty wolne', 'Skuteczność rzutów %',
                'Próby trójek', 'Skuteczność trójek %',
                'Próby rzutów wolnych', 'Skuteczność wolnych %',
                'Trafione rzuty z gry', 'Asysty',
                'Straty', 'Punkty',
                'Posiadania', 'Efektywna %rzutów',
                'Prawdziwa skuteczność%', 'Pkt na rzut',
                'Wskaźnik prób trójek',
            ],
            "Statystyki defensywne": [
                'Zbiórki', 'Zbiórki ofensywne',
                'Zbiórki defensywne', 'Przechwyty',
                'Bloki', 'Faule osobiste',
                'Stracone punkty',
            ],
            "Pozostałe statystyki": [
                'Bilans (ostatnie 5 meczów)', 'Bilans (cały sezon)',
                'Ranking Elo',
            ],
        }

        wins_chart = {'Wykres postępu zwycięstw': ['Wykres postępu zwycięstw']}
        columns_for_chart = column_categories.copy()
        columns_for_chart.update(wins_chart)

        def generate_plot(df, y_col, x):
            return plots.custom_bar_plot(df, y_col=y_col, x=x)

        col1_t2, col2_t2 = st.columns([1, 1])

        with col1_t2:
            st.header('📊 Statystyki drużyn NBA')
            cat_col, sel_col = st.columns(2)
            with cat_col:
                selected_category = st.selectbox(
                    "📌 Kategoria:", list(columns_for_chart.keys()), index=0, key='stat_cat')
            with sel_col:
                if selected_category == 'Wykres postępu zwycięstw':
                    x_chart = st.selectbox("📌 Wybierz drużynę:", team_names, key='team_chart')
                    chart_y = 'Wykres postępu zwycięstw'
                else:
                    default_cols = columns_for_chart[selected_category]
                    chart_y = st.selectbox("📌 Wybierz kolumnę:", default_cols, key='stat_col')
                    x_chart = 'team_abbreviation'
            generate_plot(df_display, y_col=chart_y, x=x_chart)

        with col2_t2:
            st.header("📋 Przegląd danych NBA")
            selected_cat2 = st.selectbox(
                "📌 Kategoria:", list(column_categories.keys()), index=0, key='data_cat')
            default_cols2 = column_categories[selected_cat2]
            columns_to_show = st.multiselect(
                "📌 Kolumny:", default_cols2, default=default_cols2[:2])

            if columns_to_show:
                df_dedup_display = df_display.drop_duplicates(subset=['Drużyna'], keep='first')

                st.data_editor(
                    df_dedup_display[['Drużyna'] + columns_to_show],
                    use_container_width=True,
                    height=609,
                    hide_index=True,
                    column_config={"Drużyna": st.column_config.TextColumn(
                        width="medium", disabled=True)},
                )
            else:
                st.warning("⚠️ Wybierz co najmniej jedną kolumnę do wyświetlenia.")
    # ════════════════════════════════════════════════════════════════════════
    # TAB 3 – STATISTICAL ANALYSIS
    # ════════════════════════════════════════════════════════════════════════
    with tab3:
        st.title('📈 Analiza statystyczna')

        subtab_home, subtab_dist, subtab_tests = st.tabs([
            "🏠 Dom vs Wyjazd",
            "📦 Rozkłady metryk",
            "🧪 Testy statystyczne"
        ])

        with subtab_home:
            plots.plot_home_away_analysis(df_raw, team_names)

        with subtab_dist:
            plots.plot_key_metrics(df_raw, team_names)

        with subtab_tests:
            plots.plot_statistical_tests(df_raw)


if __name__ == "__main__":
    main()