import pandas as pd
import numpy as np
from nba_api.stats.endpoints import leaguegamefinder

# First date of the 2025-26 NBA regular season — update each season


# Fetches NBA game data for the 2024 season from the NBA API, filters for specific teams, and processes it into a home-away format. It corrects home/away assignments, merges home and away data, and returns a cleaned DataFrame.
def scrap_games(season_id):

    gamefinder = leaguegamefinder.LeagueGameFinder(season_nullable=season_id)
    df = gamefinder.get_data_frames()[0]    
    
    df.columns = df.columns.str.lower()
    df = df.drop(columns=['min'])
    df['game_date'] = pd.to_datetime(df['game_date']).dt.strftime('%Y-%m-%d 00:00:00')


    df['is_home'] = df['matchup'].apply(lambda x: 1 if 'vs.' in x else 0)

    team_names = ['Boston Celtics', 'Golden State Warriors', 'Detroit Pistons', 'Utah Jazz', 'Brooklyn Nets', 'Indiana Pacers', 
              'Sacramento Kings', 'Phoenix Suns', 'San Antonio Spurs', 'Minnesota Timberwolves', 'Toronto Raptors', 'Memphis Grizzlies', 
              'Miami Heat', 'Atlanta Hawks', 'Philadelphia 76ers', 'Los Angeles Lakers', 'Houston Rockets', 'Portland Trail Blazers', 'Charlotte Hornets', 
              'New York Knicks', 'Washington Wizards', 'Dallas Mavericks', 'Chicago Bulls', 'Milwaukee Bucks', 'Orlando Magic', 'Denver Nuggets', 
              'Oklahoma City Thunder', 'LA Clippers', 'New Orleans Pelicans', 'Cleveland Cavaliers']
    
    df = df[df['team_name'].isin(team_names)]
    df =  df[(df['team_id'] >= 1610612737) & (df['team_id'] <= 1610612766)]
    
    # Corrects home and away assignments in the NBA game DataFrame for duplicated game entries.
    # Uses team_id ordering as a deterministic tiebreaker (lower team_id = home).
    def fix_home_away(df):
        df = df.copy()
        duplicated = df[df.duplicated(subset=['game_id', 'matchup'], keep=False)]

        if duplicated.empty:
            return df
        for (game_id, matchup), group in duplicated.groupby(['game_id', 'matchup']):
            if len(group) == 2:
                sorted_group = group.sort_values('team_id')
                df.at[sorted_group.index[0], 'is_home'] = 1
                df.at[sorted_group.index[1], 'is_home'] = 0
        return df
    
    df = fix_home_away(df)
    
    home = df[df['is_home'] == 1].set_index('game_id')
    away = df[df['is_home'] == 0].set_index('game_id')

    df = home.add_suffix('_home').merge(
        away.add_suffix('_away'),
        left_index=True,
        right_index=True
    ).reset_index()
    
    df = df.rename(columns={'season_id_home':'season_id','game_date_home':'game_date'})
    df = df.drop(columns=['season_id_away','game_date_away','is_home_home','is_home_away'])
    
    return df

# Transforms the game data into separate home and away perspectives, renaming columns for consistency and adding an is_home indicator. It maps win/loss outcomes to binary values and prepares the data for further analysis.
def transform_to_home_away_info(df):
    home_columns = [col for col in df.columns if '_home' in col or col in ['team_id_home', 'team_name_home', 'game_id', 'game_date','pts_away','season_id']]
    away_columns = [col for col in df.columns if '_away' in col or col in ['team_id_away', 'team_name_away', 'game_id', 'game_date','pts_home','season_id']]

    df_home = df[home_columns].copy()
    df_away = df[away_columns].copy()

    df_home.columns = df_home.columns.str.replace('_home', '')
    df_home.rename(columns={'team_id_home': 'team_id', 'team_name_home': 'team_name', 'pts_away':'pts_lost'}, inplace=True)
    df_away.columns = df_away.columns.str.replace('_away', '')
    df_away.rename(columns={'team_id_away': 'team_id', 'team_name_away': 'team_name','pts_home':'pts_lost'}, inplace=True)

    df_home['is_home'] = 1
    df_away['is_home'] = 0

    df_combined = pd.concat([df_home, df_away], ignore_index=True)
    df_combined['wl'] = df_combined['wl'].map({'W': 1, 'L': 0})

    df_combined['game_date'] = pd.to_datetime(df_combined['game_date'])

    return df_combined

# Computes advanced basketball statistics for each game, such as possessions, offensive/defensive ratings, effective field goal percentage, true shooting percentage, and other metrics to enhance predictive modeling.
def calculate_advanced_stats(df):
    df['possessions'] = df['fga'] - df['oreb'] + df['tov'] + 0.44 * df['fta']
    df['ORTG'] = df['pts'] / df['possessions']
    df['DRTG'] = df['pts_lost'] / df['possessions']
    df['eFG%'] = (df['fgm'] + 0.5 * df['fg3m']) / df['fga']
    df['TS%'] = df['pts'] / (2 * (df['fga'] + 0.44 * df['fta']))
    df['AST%'] = df['ast'] / df['fgm']
    df['PF%'] = df['pf'] / (df['possessions'])
    df['TOV%'] = df['tov'] / df['possessions']
    df['FTR'] = df['fta'] / df['fga']
    df['PPS'] = df['pts'] / df['fga']
    df['3PAr'] = df['fg3a'] / df['fga']
    return df

# Splits the DataFrame by season and applies a provided function to each season's data, then recombines the results. Useful for season-specific calculations while maintaining data integrity.
def season_split(df, func):    
    unique_seasons = df['season_id'].unique()
    
    modified_frames = []
    
    for season in unique_seasons:
        subframe = df[df['season_id'] == season].copy()
        modified_subframe = func(subframe)
        modified_frames.append(modified_subframe)
        
    df = pd.concat(modified_frames, ignore_index=True)
    return df

# Calculates the cumulative win/loss ratio for each team by sorting games chronologically and tracking wins and games played, providing a measure of team performance over time.
def calculate_win_loss_ratio(df):
    df = df.sort_values(by=['team_id', 'game_date'])
    df['wins'] = (df.groupby('team_id')['wl'].transform(lambda group: group.cumsum()))
    df['games'] = (df.groupby('team_id')['wl'].transform(lambda group: group.expanding().count()))
    df['win_loss_ratio'] = df['wins'] / df['games'].replace(0, np.nan)
    return df

# Computes rolling averages for key statistics, dropping raw stats to focus on averaged metrics for predictive consistency.

def stats_calc(df):

    df_copy = df.copy()

    stats_columns = ['wl','fga','fg3m','ftm', 'fg_pct', 'fg3a', 'fg3_pct', 'dreb', 'plus_minus',
                    'fta', 'ft_pct','oreb','fgm', 'reb', 'ast', 'stl', 'blk', 
                    'tov', 'pf', 'pts','pts_lost', 'possessions', 'ORTG', 
                    'DRTG', 'eFG%', 'TS%', 'AST%', 'PF%','TOV%', 'FTR', 'PPS', 
                    '3PAr', 'net_rating', 'efg']

    # Compute intermediates on df_copy to avoid mutating the caller's DataFrame
    df_copy['poss'] = df_copy['fga'] + 0.44 * df_copy['fta'] - df_copy['oreb'] + df_copy['tov']
    df_copy['ortg'] = df_copy['pts'] / df_copy['poss'] * 100
    df_copy['drtg'] = df_copy['pts_lost'] / df_copy['poss'] * 100
    df_copy['efg'] = (df_copy['fgm'] + 0.5 * df_copy['fg3m']) / df_copy['fga']
    df_copy['net_rating'] = df_copy['ortg'] - df_copy['drtg']

    avg_stats = (
        df_copy.groupby('team_id')[stats_columns]
        .apply(lambda group: group.shift(1).ewm(span=7, min_periods=1, adjust=False).mean())
        .reset_index(level=0, drop=True)
    )
    df_copy = pd.concat([df_copy, avg_stats.add_suffix(f'_avg')], axis=1)

    columns_to_drop = ['fga', 'fg_pct', 'fg3a', 'fg3_pct', 'fgm', 'fg3m', 'ftm','dreb','plus_minus',
                     'fta', 'ft_pct','oreb', 'reb', 'ast', 'stl', 'blk', 
                     'tov', 'pf', 'pts','pts_lost', 'poss', 'ortg', 'drtg']
    df_copy = df_copy.drop(columns=columns_to_drop)

    return df_copy

# Creates a home-team perspective DataFrame by merging home and away game data, renaming columns to reflect opponent stats, and structuring it for home-team analysis.
def home_away(df):
    home_df = df[df['is_home'] == 1].add_suffix('_home')
    away_df = df[df['is_home'] == 0].add_suffix('_away')
    home_away = pd.merge(
        home_df, away_df, 
        left_on='game_id_home', right_on='game_id_away', 
        suffixes=('_home', '_away')
    )
    
    new_columns = {}
    for col in home_away.columns:
        if col.endswith('_home'):
            new_columns[col] = col.replace('_home', '')
        elif col.endswith('_away'):
            new_columns[col] = col.replace('_away', '_opp')
            
    home_away = home_away.rename(columns=new_columns)
    home_away = home_away.rename(columns={'is':'is_home'})
    home_away = home_away.drop(columns=['is_home_opp'])
    
    
    return home_away

def league_average(df):
    df = df.copy()

    stats_columns = [
        'net_rating_avg',
        'efg_avg',
        'fg3a_avg',
        'fg3_pct_avg',
        'oreb_avg',
        'tov_avg'
    ]
    game_level = (
        df.groupby('game_id')[stats_columns]
        .mean()
        .sort_index()
    )
    for col in stats_columns:
        game_level[f'{col}_league_avg'] = (
            game_level[col]
            .shift(1)
            .expanding()
            .mean()
        )

    league_cols = [
        f'{col}_league_avg'
        for col in stats_columns
    ]

    df = df.merge(
        game_level[league_cols],
        left_on='game_id',
        right_index=True,
        how='left'
    )

    return df

# Creates an away-team perspective DataFrame by merging away and home game data, renaming columns to reflect opponent stats, and structuring it for away-team analysis.
def away_home(df):
    home_df = df[df['is_home'] == 1].add_suffix('_home')
    away_df = df[df['is_home'] == 0].add_suffix('_away')
    away_home = pd.merge(
        away_df, home_df, 
        left_on='game_id_away', right_on='game_id_home', 
        suffixes=('_away', '_home'))
    
    new_columns = {}
    for col in away_home.columns:
        if col.endswith('_away'):
            new_columns[col] = col.replace('_away', '')
        elif col.endswith('_home'):
            new_columns[col] = col.replace('_home', '_opp')
            
    away_home = away_home.rename(columns=new_columns)
    away_home = away_home.rename(columns={'is_home_opp':'is_home'})
    away_home = away_home.drop(columns=['is_opp_opp'])

    return away_home

# Calculates Elo ratings for teams based on game outcomes, updating ratings after each game using expected probabilities and a k-factor to reflect performance changes.

def elo_calc(df, initial_elo=1500, k_factor=20): 
    df = df.sort_values(by='game_date').reset_index(drop=True)
    elo_ratings = {}
    home_elos, away_elos = [], []

    for _, row in df.iterrows():
        team = row['team_name']
        team_opp = row['team_name_opp']

        home_elo = elo_ratings.get(team, initial_elo)
        away_elo = elo_ratings.get(team_opp, initial_elo)

        home_elos.append(home_elo)
        away_elos.append(away_elo)

        outcome = row['wl']
        expected = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))
        expected_opp = 1 - expected

        elo_ratings[team] = home_elo + k_factor * (outcome - expected)
        elo_ratings[team_opp] = away_elo + k_factor * ((1 - outcome) - expected_opp)

    df['elo'] = home_elos
    df['elo_opp'] = away_elos
    df['elo_diff'] = df['elo'] - df['elo_opp']

    return df

# Applies Elo calculations to home and away DataFrames, ensuring consistent Elo ratings across perspectives by transferring opponent Elo scores and computing Elo differences.
def add_elo_ranking(df1, df2):
    df1 = elo_calc(df1)
    df1 = df1.sort_values(by=['game_date','game_id']).reset_index(drop=True)
    df2 = df2.sort_values(by=['game_date','game_id']).reset_index(drop=True)
    df2['elo'] = df1['elo_opp']
    df2['elo_opp'] = df1['elo']
    df2['elo_diff'] = -df1['elo_diff']
    return df1, df2

# Combines home and away DataFrames, removes opponent-specific columns and differences, sorts by date, and drops missing values to produce a final, clean DataFrame for analysis.
def final_calc(df1, df2):
    df1 = df1.drop(columns = ['game_id_opp', 'game_date_opp', 'wl_opp'])
    df2 = df2.drop(columns=['game_id_opp', 'game_date_opp', 'wl_opp'])
    
    df_final = pd.concat([df1,df2])
    df_final = df_final.sort_values(by=['game_date'], ascending=False).reset_index(drop=True)
    df_final = df_final.dropna()
    
    df_final = df_final.drop([col for col in df_final.columns if col.endswith('_opp') or col.endswith('_diff')], axis=1)
    return df_final

# Renames columns in the DataFrame to user-friendly names (e.g., "Field Goal Attempts") for better readability in the Streamlit app's display.
def col_rename(df):

    df = df.rename(columns={
        'team_name':'Drużyna',
        'fga_avg': 'Próby rzutów z gry',
        'fg3m_avg': 'Trafione trójki',
        'ftm_avg': 'Trafione rzuty wolne',
        'fg_pct_avg': 'Skuteczność rzutów %',
        'fg3a_avg': 'Próby trójek',
        'fg3_pct_avg': 'Skuteczność trójek %',
        'fta_avg': 'Próby rzutów wolnych',
        'ft_pct_avg': 'Skuteczność wolnych %',
        'fgm_avg': 'Trafione rzuty z gry',
        'ast_avg': 'Asysty',
        'tov_avg': 'Straty',
        'pts_avg': 'Punkty',
        'possessions_avg': 'Posiadania',
        'eFG%_avg': 'Efektywna %rzutów',
        'TS%_avg': 'Prawdziwa skuteczność%',
        'PPS_avg': 'Pkt na rzut',
        '3PAr_avg': 'Wskaźnik prób trójek',
        'reb_avg': 'Zbiórki',
        'oreb_avg': 'Zbiórki ofensywne',
        'dreb_avg': 'Zbiórki defensywne',
        'stl_avg': 'Przechwyty',
        'blk_avg': 'Bloki',
        'pf_avg': 'Faule osobiste',
        'pts_lost_avg': 'Stracone punkty',

        # Pozostałe statystyki
        'wl_avg': 'Bilans (ostatnie 5 meczów)',
        'win_loss_ratio': 'Bilans (cały sezon)',
        'elo' : 'Ranking Elo'
    })
    return df

# Prepares a single game prediction by selecting data for the specified home and away teams, calculating stat differences between them, and formatting the data for model input.
def create_game(df, home, away):
    home = df[df['team_name'] == home]
    away = df[df['team_name'] == away]
    
    # Calculates differences between team and opponent statistics for specified prefixes and time horizons, adding new columns for each difference.
    def calculate_stat_differences(df):
        df = df.sort_values(by=['game_date'])
        stats_prefixes = ['net_rating_avg', 'efg_avg', 'fg3a_avg', 'fg3_pct_avg', 'oreb_avg', 'tov_avg']
        
        for prefix in stats_prefixes:
            home_col = f"{prefix}"
            opp_col = f"{prefix}_opp"
            avg_col = f"{prefix}_league_avg"
            if home_col in df.columns and opp_col in df.columns:
                diff_col_name = f"{prefix}_diff_adjusted"
                df[diff_col_name] = df[home_col] - df[opp_col] + df[avg_col]
        
        return df
    

    
    if len(home) != 1 or len(away) != 1:
        raise ValueError("Each team must have exactly one row in the DataFrame.")
    home['game_date'] = pd.to_datetime(home['game_date'])
    away['game_date'] = pd.to_datetime(away['game_date'])
    away = away.add_suffix('_opp')

    game = pd.concat([home.reset_index(drop=True), away.reset_index(drop=True)], axis=1)
    game['elo_diff'] = game['elo'] - game['elo_opp']

    game = calculate_stat_differences(game)
    
    game = game.rename(columns={"is_home":"is_home_diff"}, errors="raise")
    game = game.drop(columns=['team_abbreviation_opp', 'team_id', 'game_id', 'game_id_opp', 'season_id_opp', 'is_home_opp', 'team_id_opp', 
                              'season_id', 'wl', 'team_name', 'game_date_opp', 'matchup_opp', 'wl_opp', 'team_abbreviation', 'team_name_opp',
                              'game_date', 'matchup'])
    return game


def build_eval_dataset(h_df, feature_names):
    """Build (X, y) for model evaluation from the home-perspective paired DataFrame.

    Uses the same feature engineering as create_game() so predictions are
    directly comparable to what the model sees at inference time.
    """
    df = league_average(h_df.copy())

    # Compute adjusted diff features (mirrors create_game logic)
    stats_prefixes = ['net_rating_avg', 'efg_avg', 'fg3a_avg', 'fg3_pct_avg', 'oreb_avg', 'tov_avg']
    for prefix in stats_prefixes:
        home_col, opp_col, avg_col = prefix, f"{prefix}_opp", f"{prefix}_league_avg"
        if all(c in df.columns for c in [home_col, opp_col, avg_col]):
            df[f"{prefix}_diff_adjusted"] = df[home_col] - df[opp_col] + df[avg_col]

    df = df.rename(columns={"is_home": "is_home_diff"}, errors="ignore")

    available = [f for f in feature_names if f in df.columns]
    X = df[available].dropna()
    y = df.loc[X.index, 'wl']
    return X, y