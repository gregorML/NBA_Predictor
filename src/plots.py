import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import streamlit as st
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams.update({
    "figure.dpi": 130,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def custom_bar_plot(df, y_col, x='team_abbreviation', title='Bar Plot'):
    if y_col == 'Wykres postępu zwycięstw':
        # Filter data for the selected team and sort by game date
        selected_team = x
        sorted_df = df[df['Drużyna'] == selected_team].sort_values(by=['game_date'], ascending=False)

        # Create a figure and axis for the line plot
        fig, ax = plt.subplots(figsize=(10, 5))

        # Plot a line chart of wins over games
        sns.lineplot(data=sorted_df, x='games', y='wins', ax=ax, color='#3498db', linewidth=2)

        # Set axis labels and title
        ax.set_xlabel("Rozegrane mecze", fontsize=12)
        ax.set_ylabel("Zwycięstwa", fontsize=12)
        ax.set_title(f"Postęp zwycięstw - {x}", fontsize=14, fontweight="bold")

        # Clean axis limits starting at 0
        ax.set_ylim(0, sorted_df['wins'].max() * 1.1 if not sorted_df.empty else 1)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=10))
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))

        # Styling
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        # Display the plot in Streamlit
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    
    # Handle standard bar plot for other statistics
    else: 
        # Remove duplicate teams, keeping the first entry; drop rows with no value for this metric
        df = df.drop_duplicates(subset=[x], keep='first')
        sorted_df = df.dropna(subset=[y_col]).sort_values(by=y_col, ascending=False)

        # Create a figure and axis for the bar plot
        fig, ax = plt.subplots(figsize=(10, 5))
        # Generate a color palette for the bars
        colors = sns.color_palette("turbo_r", len(sorted_df))
        # Plot the bar chart
        ax.bar(sorted_df[x].to_numpy(), sorted_df[y_col].to_numpy(), color=colors)

        # Set axis labels and title
        ax.set_xlabel("Drużyna", fontsize=12)
        ax.set_ylabel(y_col, fontsize=12)
        ax.set_title(f"{y_col}", fontsize=14, fontweight="bold")

        # Adjust y-axis limits for better visualization
        y_min, y_max = sorted_df[y_col].min(), sorted_df[y_col].max()
        ax.set_ylim(y_min * 0.93, y_max * 1.02)
        # Rotate x-axis labels and set font size
        plt.xticks(rotation=60, ha="right", fontsize=10)
        # Add horizontal grid lines
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        # Remove top and right spines for cleaner look
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        # Display the plot in Streamlit
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

def _readable_feature_name(name):
    return (name
            .replace('is_home_diff', 'Dom/Wyjazd')
            .replace('elo_diff', 'Δ Elo')
            .replace('net_rating_avg_diff_adjusted', 'Net Rating')
            .replace('efg_avg_diff_adjusted', 'eFG%')
            .replace('fg3a_avg_diff_adjusted', 'Próby trójek')
            .replace('fg3_pct_avg_diff_adjusted', '3P%')
            .replace('oreb_avg_diff_adjusted', 'Zbiórki ofensywne')
            .replace('tov_avg_diff_adjusted', 'Straty')
            .title())


def plot_shap_explanation(model, model_name, game_scaled, feature_names,
                          home_team, away_team, away_color, home_color, top_n=5):
    shap_values = None

    if model_name in ("CatBoost", "LGBM"):
        try:
            import shap 
            explainer = shap.TreeExplainer(model)
            raw = explainer.shap_values(game_scaled)

            # Normalize to 1-D array of length n_features regardless of shap version:
            # - shap < 0.45  RF → list[class_0, class_1], each (n_samples, n_features)
            # - shap >= 0.45 RF / CatBoost → (n_samples, n_features) or (n_samples, n_features, n_classes)
            arr = np.array(raw[1] if isinstance(raw, list) else raw)
            if arr.ndim == 1:
                shap_values = arr                      # (n_features,)
            elif arr.ndim == 2:
                shap_values = arr[0]                   # (n_samples, n_features) → take sample 0
            elif arr.ndim == 3:
                shap_values = arr[0, :, 1]             # (n_samples, n_features, n_classes) → class 1
            else:
                shap_values = arr.flatten()[:len(feature_names)]
        except Exception as exc:
            st.warning(f"Obliczanie SHAP nie powiodło się: {exc}. Przełączono na widok odchyleń cech.")

    if shap_values is not None:
        _plot_shap_bar(shap_values, feature_names, home_team, away_team, top_n, away_color=away_color, home_color=home_color)
    else:
        _plot_feature_deviation(game_scaled[0], feature_names, home_team, away_team, top_n, away_color, home_color)


def _plot_feature_deviation(game_array, feature_names, home_team, away_team, top_n, away_color, home_color):
    indices = np.argsort(np.abs(game_array))[::-1][:top_n]
    vals = game_array[indices]
    labels = [_readable_feature_name(feature_names[i]) for i in indices]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [home_color if v > 0 else away_color for v in vals[::-1]]
    ax.barh(range(top_n), vals[::-1], color=colors)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(labels[::-1], fontsize=10)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel("Znormalizowana cecha  (+ = przewaga gospodarzy)", fontsize=12)
    ax.set_title(
        f"Wkład cech - {home_team}  vs  {away_team}\n"
        "(odchylenie znormalizowane; SHAP niedostępny dla tego modelu)",
        fontsize=12, fontweight='bold')
    green_p = mpatches.Patch(color=home_color, label=f'Faworyzuje {home_team}')
    red_p = mpatches.Patch(color=away_color, label=f'Faworyzuje {away_team}')
    ax.legend(handles=[green_p, red_p], fontsize=9)
    ax.grid(axis='x', linestyle='--', alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    _, col, _ = st.columns([0.05, 0.9, 0.05])
    with col:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(
        "Znormalizowane wartości wejściowe (skala z-score) - większe wartości bezwzględne "
        "wskazują cechy najbardziej odbiegające od średniej ligi."
    )


# ─────────────────────────────────────────────────────────────
#  Statistical Analysis tab helpers
# ─────────────────────────────────────────────────────────────

def plot_home_away_analysis(df_raw, team_names):
    """Win-rate breakdown (overall, home, away) for every team."""
    st.subheader("🏠 % zwycięstw: dom vs wyjazd")


    records = []
    for team in sorted(team_names):
        team_df = df_raw[df_raw['team_name'] == team]
        if team_df.empty:
            continue
        home_df = team_df[team_df['is_home'] == 1]
        away_df = team_df[team_df['is_home'] == 0]
        records.append({
            'Drużyna': team,
            'Ogółem': round(team_df['wl'].mean() * 100, 1),
            'Dom': round(home_df['wl'].mean() * 100, 1) if len(home_df) else np.nan,
            'Wyjazd': round(away_df['wl'].mean() * 100, 1) if len(away_df) else np.nan
        })

    summary = pd.DataFrame(records).sort_values('Ogółem', ascending=False)

    league_home_wr = df_raw[df_raw['is_home'] == 1]['wl'].mean() * 100
    league_away_wr = df_raw[df_raw['is_home'] == 0]['wl'].mean() * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("% zwycięstw u siebie", f"{league_home_wr:.1f}%")
    c2.metric("% zwycięstw na wyjeździe", f"{league_away_wr:.1f}%")
    c3.metric("Przewaga własnego parkietu", f"+{league_home_wr - league_away_wr:.1f} pp")

    abbrev_map = (
        df_raw[['team_name', 'team_abbreviation']]
        .drop_duplicates()
        .set_index('team_name')['team_abbreviation']
        .to_dict()
    )
    summary['Abbrev'] = summary['Drużyna'].map(abbrev_map).fillna(summary['Drużyna'])

    x = np.arange(len(summary))
    width = 0.28
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width, summary['Ogółem'], width, label='Ogółem', color="blue", alpha=0.85)
    ax.bar(x, summary['Dom'], width, label='Dom', color="green", alpha=0.85)
    ax.bar(x + width, summary['Wyjazd'], width, label='Wyjazd', color="red", alpha=0.85)
    ax.axhline(50, color='black', linewidth=0.8, linestyle='--')
    ax.set_xticks(x)
    ax.set_xticklabels(summary['Abbrev'], rotation=45, ha='right', fontsize=10)
    ax.set_ylabel("% zwycięstw", fontsize=12)
    ax.set_title("% zwycięstw wg lokalizacji rozgrywania meczu", fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    _, col, _ = st.columns([0.02, 0.96, 0.02])
    with col:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    with st.expander("📋 Szczegółowe dane procentowe"):
        st.dataframe(
            summary.drop(columns=['Abbrev']).reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
            column_config={
                'Ogółem': st.column_config.ProgressColumn('Ogółem %', min_value=0, max_value=100, format="%.1f%%"),
                'Dom': st.column_config.ProgressColumn('Dom %', min_value=0, max_value=100, format="%.1f%%"),
                'Wyjazd': st.column_config.ProgressColumn('Wyjazd %', min_value=0, max_value=100, format="%.1f%%"),
            }
        )


def plot_key_metrics(df_raw, team_names):
    """Box plots of per-game metric distributions for all teams."""
    st.subheader("📊 Rozkłady metryk na mecz")

    metric_map = {
        'Punkty zdobyte': 'pts',
        'Punkty stracone': 'pts_lost',
        'Asysty': 'ast',
        'Zbiórki': 'reb',
        'Straty': 'tov',
        'eFG%': 'eFG%',
        'Prawdziwa skuteczność %': 'TS%',
        'ORTG': 'ORTG',
        'DRTG': 'DRTG',
    }
    available = {k: v for k, v in metric_map.items() if v in df_raw.columns}
    selected_metric = st.selectbox("Wybierz metrykę", list(available.keys()), key='key_metric_sel')
    col_name = available[selected_metric]

    team_data = df_raw[df_raw['team_name'].isin(team_names)][['team_name', 'team_abbreviation', col_name]].dropna(subset=[col_name])
    abbrev_map = (
        team_data[['team_name', 'team_abbreviation']]
        .drop_duplicates()
        .set_index('team_name')['team_abbreviation']
        .to_dict()
    )
    order_names = (team_data.groupby('team_name')[col_name]
                   .median().sort_values(ascending=False).index.tolist())
    team_data = team_data.copy()
    team_data['abbrev'] = team_data['team_name'].map(abbrev_map)
    order_abbrev = [abbrev_map.get(t, t) for t in order_names]

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.boxplot(data=team_data, x='abbrev', y=col_name, order=order_abbrev,
                palette="turbo_r", ax=ax, showfliers=False)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    ax.set_xlabel("")
    ax.set_ylabel(selected_metric, fontsize=12)
    ax.set_title(f"Rozkład: {selected_metric}", fontsize=14, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    _, col, _ = st.columns([0.02, 0.96, 0.02])
    with col:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)



def plot_statistical_tests(df_raw):
    c11, c12 = st.columns(2)
    with c11:
        st.subheader("📐 Testy istotności statystycznej")
        home_df = df_raw[df_raw['is_home'] == 1].dropna(subset=['wl'])
        n_games = len(home_df)
        n_wins = int(home_df['wl'].sum())
        binom_result = scipy_stats.binomtest(n_wins, n_games, p=0.5, alternative='greater')

        c1, c2, c3 = st.columns(3)
        c1.metric("Zwycięstwa u siebie", f"{n_wins} / {n_games}")
        c2.metric("% zwycięstw u siebie", f"{n_wins / n_games * 100:.1f}%")
        c3.metric("p-value (vs 50%)", f"{binom_result.pvalue:.4f}")

        if binom_result.pvalue < 0.05:
            st.success("✅ Przewaga własnego parkietu jest **statystycznie istotna** (p < 0,05).")
        else:
            st.info("Przewaga własnego parkietu **nie jest statystycznie istotna** przy α = 0,05.")

        st.divider()

        st.subheader("Punkty dom vs wyjazd - t-test dla drużyn")
        team_list = sorted(df_raw['team_name'].dropna().unique().tolist())
        selected_team = st.selectbox("Wybierz drużynę", team_list, key='stat_test_team')

        team_data = df_raw[df_raw['team_name'] == selected_team]
        home_pts = team_data[team_data['is_home'] == 1]['pts'].dropna()
        away_pts = team_data[team_data['is_home'] == 0]['pts'].dropna()

        if len(home_pts) > 1 and len(away_pts) > 1:
            t_stat, t_pval = scipy_stats.ttest_ind(home_pts, away_pts)
            cc1, cc2, cc3, cc4 = st.columns(4)
            cc1.metric("Śr. punkty u siebie", f"{home_pts.mean():.1f}")
            cc2.metric("Śr. punkty na wyjeździe", f"{away_pts.mean():.1f}")
            cc3.metric("t-statistic", f"{t_stat:.3f}")
            cc4.metric("p-value", f"{t_pval:.4f}")

            diff = home_pts.mean() - away_pts.mean()
            if t_pval < 0.05:
                direction = "więcej" if diff > 0 else "mniej"
                st.success(f"✅ {selected_team} zdobywa istotnie {direction} punktów u siebie (p < 0,05).")
            else:
                st.info(f"Brak istotnej statystycznie różnicy w punktacji dom/wyjazd dla {selected_team} (p ≥ 0,05).")
                fig, ax = plt.subplots(figsize=(10, 5))
                #sns.kdeplot(home_pts, ax=ax, color='#27ae60', fill=True, alpha=0.35, label='Dom', linewidth=2)
                #sns.kdeplot(away_pts, ax=ax, color='#e74c3c', fill=True, alpha=0.35, label='Wyjazd', linewidth=2)
                #ax.axvline(home_pts.mean(), color='#1a7a45', linewidth=2, linestyle='--')
                #ax.axvline(away_pts.mean(), color='#a93226', linewidth=2, linestyle='--')
                sns.kdeplot(home_pts, ax=ax, color='green', fill=True, alpha=0.35, label='Dom', linewidth=2)
                sns.kdeplot(away_pts, ax=ax, color='red', fill=True, alpha=0.35, label='Wyjazd', linewidth=2)
                ax.axvline(home_pts.mean(), color='darkgreen', linewidth=2, linestyle='--')
                ax.axvline(away_pts.mean(), color='darkred', linewidth=2, linestyle='--')
                ax.set_xlabel("Zdobyte punkty", fontsize=12)
                ax.set_ylabel("Gęstość", fontsize=12)
                ax.set_title(f"{selected_team} - Rozkład punktów w meczu domowych i wyjazdowych",
                            fontsize=12, fontweight='bold')
                ax.legend()
                ax.grid(axis='y', linestyle='--', alpha=0.6)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                #_, col, _ = st.columns([0.1, 0.8, 0.1])
                with c12:
                    st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                plt.close(fig)  # intentional duplicate guard


# ─────────────────────────────────────────────────────────────
#  Head-to-Head comparison
# ─────────────────────────────────────────────────────────────

def plot_head_to_head(df_raw, team_names, away_color, home_color):
    """Side-by-side statistical comparison of two selected teams."""
    st.subheader("🆚 Bezpośrednie porównanie drużyn")

    team1, team2 = team_names

    STATS = {
        'Punkty zdobyte': 'pts',
        'Punkty stracone': 'pts_lost',
        'Asysty': 'ast',
        'Zbiórki': 'reb',
        'Straty': 'tov',
        'eFG%': 'eFG%',
        'Prawdziwa skuteczność %': 'TS%',
        'Off. Rating': 'ORTG',
        'Def. Rating': 'DRTG',
    }
    available = {k: v for k, v in STATS.items() if v in df_raw.columns}

    t1_df = df_raw[df_raw['team_name'] == team1]
    t2_df = df_raw[df_raw['team_name'] == team2]
    t1_avg = t1_df[list(available.values())].mean()
    t2_avg = t2_df[list(available.values())].mean()

    labels = list(available.keys())
    vals1 = [t1_avg.get(v, np.nan) for v in available.values()]
    vals2 = [t2_avg.get(v, np.nan) for v in available.values()]

    # Pre-compute per-team averages for every stat
    team_avgs = df_raw.groupby('team_name')[list(available.values())].mean()

    def _clamp_norm(val, lo, rng):
        if np.isnan(val):
            return np.nan
        n = (val - lo) / rng * 100
        if n <= 0:
            return 1.0
        if n >= 100:
            return 99.0
        return n

    norm1, norm2 = [], []
    for v1, v2, col_name in zip(vals1, vals2, available.values()):
        league_team_avgs = team_avgs[col_name].dropna()
        lo, hi = league_team_avgs.min(), league_team_avgs.max()
        rng = hi - lo
        if rng == 0:
            norm1.append(np.nan)
            norm2.append(np.nan)
        else:
            norm1.append(_clamp_norm(v1, lo, rng))
            norm2.append(_clamp_norm(v2, lo, rng))

    y = np.arange(len(labels))
    height = 0.35
    fig, ax = plt.subplots(figsize=(9,5))
    ax.barh(y + height / 2, norm1, height, label=team1, color=home_color, alpha=0.85)
    ax.barh(y - height / 2, norm2, height, label=team2, color=away_color, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentyl w lidze", fontsize=12)
    ax.set_title(f"{team1} vs {team2}", fontsize=12, fontweight='bold')
    green_p = mpatches.Patch(color=home_color, alpha=0.85, label=team1)
    red_p = mpatches.Patch(color=away_color, alpha=0.85, label=team2)
    ax.legend(handles=[green_p, red_p], fontsize=11)
    ax.grid(axis='x', linestyle='--', alpha=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    _, col, _ = st.columns([0.05, 0.9, 0.05])
    with col:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    rows = []
    for label, col_name in available.items():
        v1 = t1_avg.get(col_name, np.nan)
        v2 = t2_avg.get(col_name, np.nan)
        rows.append({'Statystyka': label, team1: round(v1, 2), team2: round(v2, 2)})

    with st.expander("📋 Szczegółowe dane liczbowe"):    
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _plot_shap_bar(shap_values, feature_names, home_team, away_team, top_n, away_color, home_color):
    shap_values = -1 * np.ravel(shap_values)[:len(feature_names)]
    indices = np.argsort(np.abs(shap_values))[::-1][:top_n]
    sv = shap_values[indices]
    labels = [_readable_feature_name(feature_names[i]) for i in indices]
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [away_color if v > 0 else home_color for v in sv[::-1]]
    ax.barh(range(top_n), sv[::-1], color=colors)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(labels[::-1], fontsize=10)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel(f"← {home_team}    Wartości SHAP    {away_team} →", fontsize=11)
    ax.set_title(
        f"{home_team}  vs  {away_team}\n",
        fontsize=12, fontweight='bold')
    ax.grid(axis='x', linestyle='--', alpha=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    _, col, _ = st.columns([0.05, 0.9, 0.05])
    with col:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)