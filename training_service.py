from datetime import date
import logging
import os
from pathlib import Path
import pickle
import tempfile
import threading
import time

import pandas as pd
import requests


BASE_DIR = Path(__file__).resolve().parent
_RETRAIN_LOCK = threading.Lock()
logger = logging.getLogger(__name__)
FEATURE_COLS = [
    'HOME_PTS_LAST5', 'AWAY_PTS_LAST5', 'HOME_OPP_PTS_LAST5', 'AWAY_OPP_PTS_LAST5',
    'HOME_PACE_LAST5', 'AWAY_PACE_LAST5', 'HOME_FG_PCT_LAST5', 'AWAY_FG_PCT_LAST5',
    'HOME_FG3_PCT_LAST5', 'AWAY_FG3_PCT_LAST5', 'HOME_REB_LAST5', 'AWAY_REB_LAST5',
    'HOME_AST_LAST5', 'AWAY_AST_LAST5', 'HOME_TOV_LAST5', 'AWAY_TOV_LAST5',
    'HOME_STL_LAST5', 'AWAY_STL_LAST5', 'HOME_BLK_LAST5', 'AWAY_BLK_LAST5',
    'HOME_PTS_LAST10', 'AWAY_PTS_LAST10', 'HOME_OPP_PTS_LAST10', 'AWAY_OPP_PTS_LAST10',
    'HOME_PACE_LAST10', 'AWAY_PACE_LAST10', 'HOME_PTS_SEASON', 'AWAY_PTS_SEASON',
    'HOME_OPP_PTS_SEASON', 'AWAY_OPP_PTS_SEASON', 'HOME_PACE_SEASON', 'AWAY_PACE_SEASON',
    'EXPECTED_TOTAL', 'EXPECTED_TOTAL_10', 'PACE_AVG', 'DEF_AVG', 'HOME_REST', 'AWAY_REST',
    'HOME_B2B', 'AWAY_B2B', 'HOME_ADV', 'AWAY_ADV', 'PACE_DIFF', 'REST_DIFF', 'OFF_DIFF',
    'DEF_DIFF', 'FG3_AVG', 'TOV_TOTAL', 'AST_TOTAL', 'REB_TOTAL',
]
BASE_STATS = [
    'PTS', 'OPP_PTS', 'PACE', 'FG_PCT', 'FG3_PCT',
    'REB', 'AST', 'TOV', 'STL', 'BLK',
]


def seasons_to_fetch(today=None):
    today = today or date.today()
    current_season_start = today.year if today.month >= 10 else today.year - 1
    return [
        f'{year}-{(year + 1) % 100:02d}'
        for year in range(current_season_start - 4, current_season_start + 1)
    ]


def _build_training_data(games):
    games = games.copy()
    games['GAME_DATE'] = pd.to_datetime(games['GAME_DATE'])
    games = games.drop_duplicates(subset=['GAME_ID', 'TEAM_ID'], keep='first')

    home_games = games[games['MATCHUP'].str.contains('vs.', regex=False, na=False)]
    away_games = games[games['MATCHUP'].str.contains('@', regex=False, na=False)]
    merged = home_games.merge(
        away_games,
        on='GAME_ID',
        suffixes=('_HOME', '_AWAY'),
        how='inner',
    )
    merged['TOTAL_SCORE'] = merged['PTS_HOME'] + merged['PTS_AWAY']
    merged = merged[
        (merged['TOTAL_SCORE'] > 170) & (merged['TOTAL_SCORE'] < 280)
    ]
    if merged.empty:
        raise ValueError('NBA Stats returned no complete home/away game pairs.')

    long_rows = []
    feature_rows = []
    for _, game in merged.iterrows():
        game_id = game['GAME_ID']
        game_date = game['GAME_DATE_HOME']
        feature_rows.append({
            'GAME_ID': game_id,
            'GAME_DATE': game_date,
            'HOME_TEAM': game['TEAM_ABBREVIATION_HOME'],
            'AWAY_TEAM': game['TEAM_ABBREVIATION_AWAY'],
            'PTS_HOME': game['PTS_HOME'],
            'PTS_AWAY': game['PTS_AWAY'],
            'TOTAL_SCORE': game['TOTAL_SCORE'],
        })
        for side, is_home in (('HOME', 1), ('AWAY', 0)):
            pace = (
                game[f'FGA_{side}']
                + 0.44 * game[f'FTA_{side}']
                - game[f'OREB_{side}']
                + game[f'TOV_{side}']
            )
            long_rows.append({
                'GAME_ID': game_id,
                'GAME_DATE': game_date,
                'TEAM_ABBREVIATION': game[f'TEAM_ABBREVIATION_{side}'],
                'IS_HOME': is_home,
                'PTS': game[f'PTS_{side}'],
                'OPP_PTS': game[f'PTS_{"AWAY" if is_home else "HOME"}'],
                'PACE': pace,
                'FG_PCT': game[f'FG_PCT_{side}'],
                'FG3_PCT': game[f'FG3_PCT_{side}'],
                'REB': game[f'REB_{side}'],
                'AST': game[f'AST_{side}'],
                'TOV': game[f'TOV_{side}'],
                'STL': game[f'STL_{side}'],
                'BLK': game[f'BLK_{side}'],
            })

    history = pd.DataFrame(long_rows)
    history['SEASON'] = history['GAME_DATE'].dt.year.where(
        history['GAME_DATE'].dt.month >= 10,
        history['GAME_DATE'].dt.year - 1,
    )
    history = history.sort_values(
        ['TEAM_ABBREVIATION', 'GAME_DATE', 'GAME_ID']
    ).reset_index(drop=True)
    grouped = history.groupby(['TEAM_ABBREVIATION', 'SEASON'], sort=False)
    history['PREV_DATE'] = grouped['GAME_DATE'].shift(1)
    history['REST_DAYS'] = (
        history['GAME_DATE'] - history['PREV_DATE']
    ).dt.days.fillna(3)
    history['REST_FEATURE'] = history['REST_DAYS'].clip(lower=1)
    history['IS_B2B'] = (history['REST_DAYS'] == 1).astype(int)

    for column in BASE_STATS:
        grouped_column = history.groupby(
            ['TEAM_ABBREVIATION', 'SEASON'],
            sort=False,
        )[column]
        history[f'{column}_LAST5'] = grouped_column.transform(
            lambda values: values.shift(1).ewm(span=5, adjust=False).mean()
        )
        history[f'{column}_LAST10'] = grouped_column.transform(
            lambda values: values.shift(1).ewm(span=10, adjust=False).mean()
        )
        history[f'{column}_SEASON'] = grouped_column.transform(
            lambda values: values.shift(1).rolling(20, min_periods=1).mean()
        )

    feature_map = history.set_index(
        ['GAME_ID', 'TEAM_ABBREVIATION']
    ).to_dict('index')
    rows = []
    for game in feature_rows:
        home = feature_map.get((game['GAME_ID'], game['HOME_TEAM']))
        away = feature_map.get((game['GAME_ID'], game['AWAY_TEAM']))
        if home is None or away is None:
            continue
        row = dict(game)
        for stat in (
            'PTS_LAST5', 'OPP_PTS_LAST5', 'PACE_LAST5', 'FG_PCT_LAST5',
            'FG3_PCT_LAST5', 'REB_LAST5', 'AST_LAST5', 'TOV_LAST5',
            'STL_LAST5', 'BLK_LAST5', 'PTS_LAST10', 'OPP_PTS_LAST10',
            'PACE_LAST10', 'PTS_SEASON', 'OPP_PTS_SEASON', 'PACE_SEASON',
        ):
            row[f'HOME_{stat}'] = home[stat]
            row[f'AWAY_{stat}'] = away[stat]

        row['HOME_REST'] = home['REST_FEATURE']
        row['AWAY_REST'] = away['REST_FEATURE']
        row['HOME_B2B'] = home['IS_B2B']
        row['AWAY_B2B'] = away['IS_B2B']
        row['EXPECTED_TOTAL'] = row['HOME_PTS_LAST5'] + row['AWAY_PTS_LAST5']
        row['EXPECTED_TOTAL_10'] = row['HOME_PTS_LAST10'] + row['AWAY_PTS_LAST10']
        row['PACE_AVG'] = (row['HOME_PACE_LAST5'] + row['AWAY_PACE_LAST5']) / 2
        row['DEF_AVG'] = (
            row['HOME_OPP_PTS_LAST5'] + row['AWAY_OPP_PTS_LAST5']
        ) / 2
        row['HOME_ADV'] = row['HOME_PTS_LAST5'] - row['HOME_OPP_PTS_LAST5']
        row['AWAY_ADV'] = row['AWAY_PTS_LAST5'] - row['AWAY_OPP_PTS_LAST5']
        row['PACE_DIFF'] = abs(row['HOME_PACE_LAST5'] - row['AWAY_PACE_LAST5'])
        row['REST_DIFF'] = row['HOME_REST'] - row['AWAY_REST']
        row['OFF_DIFF'] = row['HOME_PTS_LAST5'] - row['AWAY_OPP_PTS_LAST5']
        row['DEF_DIFF'] = row['AWAY_PTS_LAST5'] - row['HOME_OPP_PTS_LAST5']
        row['FG3_AVG'] = (
            row['HOME_FG3_PCT_LAST5'] + row['AWAY_FG3_PCT_LAST5']
        ) / 2
        row['TOV_TOTAL'] = row['HOME_TOV_LAST5'] + row['AWAY_TOV_LAST5']
        row['AST_TOTAL'] = row['HOME_AST_LAST5'] + row['AWAY_AST_LAST5']
        row['REB_TOTAL'] = row['HOME_REB_LAST5'] + row['AWAY_REB_LAST5']
        rows.append(row)

    training_data = pd.DataFrame(rows).dropna(
        subset=FEATURE_COLS + ['PTS_HOME', 'PTS_AWAY', 'TOTAL_SCORE']
    )
    if training_data.empty:
        raise ValueError('Not enough complete games to build training features.')
    return history, training_data


def _save_artifact(value, filename):
    destination = BASE_DIR / filename
    with tempfile.NamedTemporaryFile(
        mode='wb',
        dir=BASE_DIR,
        prefix=f'.{filename}.',
        suffix='.tmp',
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
        pickle.dump(value, temporary_file)
    os.replace(temporary_path, destination)


def _save_history(history):
    destination = BASE_DIR / 'nba_5years_history.csv'
    with tempfile.NamedTemporaryFile(
        mode='w',
        encoding='utf-8',
        newline='',
        dir=BASE_DIR,
        prefix='.nba_5years_history.',
        suffix='.tmp',
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
        history.to_csv(temporary_file, index=False)
    os.replace(temporary_path, destination)


def _fetch_season_games(leaguegamefinder, season, progress_callback=None):
    for attempt in range(3):
        try:
            return leaguegamefinder.LeagueGameFinder(
                season_nullable=season,
                timeout=120,
            ).get_data_frames()[0]
        except requests.exceptions.Timeout as error:
            if attempt == 2:
                raise TimeoutError(
                    f"NBA Stats timed out fetching season {season} after 3 attempts."
                ) from error
            delay = 5 * (2 ** attempt)
            if progress_callback:
                progress_callback(
                    f"NBA Stats timed out for {season}; retrying "
                    f"(attempt {attempt + 2} of 3) in {delay}s."
                )
            logger.warning(
                "NBA Stats timed out fetching season %s; retrying in %s seconds.",
                season,
                delay,
            )
            time.sleep(delay)


def retrain_models(progress_callback=None):
    if not _RETRAIN_LOCK.acquire(blocking=False):
        raise RuntimeError('Model retraining is already running.')
    try:
        return _retrain_models(progress_callback)
    finally:
        _RETRAIN_LOCK.release()


def _retrain_models(progress_callback=None):
    from nba_api.stats.endpoints import leaguegamefinder
    import xgboost as xgb

    all_games = []
    seasons = seasons_to_fetch()
    for index, season in enumerate(seasons, start=1):
        if progress_callback:
            progress_callback(
                f"Fetching NBA Stats data for season {season} ({index}/{len(seasons)})..."
            )
        games = _fetch_season_games(
            leaguegamefinder,
            season,
            progress_callback=progress_callback,
        )
        all_games.append(games)
        if progress_callback:
            progress_callback(
                f"Fetched {len(games)} team-game rows for {season}."
            )
        time.sleep(1.5)

    if not all_games:
        raise RuntimeError('No NBA seasons were fetched.')
    if progress_callback:
        progress_callback("Building training features from the fetched games...")
    raw_games = pd.concat(all_games, ignore_index=True)
    raw_games['GAME_DATE'] = pd.to_datetime(raw_games['GAME_DATE'])
    raw_games = raw_games[
        raw_games['GAME_DATE'] < pd.Timestamp.now().normalize()
    ]
    history, training_data = _build_training_data(raw_games)
    features = training_data[FEATURE_COLS]

    params = {
        'n_estimators': 800,
        'max_depth': 4,
        'learning_rate': 0.02,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'random_state': 42,
        'n_jobs': -1,
    }
    models = {
        'home': xgb.XGBRegressor(**params),
        'away': xgb.XGBRegressor(**params),
        'total': xgb.XGBRegressor(**params),
        'winner': xgb.XGBClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            eval_metric='logloss',
        ),
    }
    if progress_callback:
        progress_callback("Training home-points model (1/4)...")
    models['home'].fit(features, training_data['PTS_HOME'])
    if progress_callback:
        progress_callback("Training away-points model (2/4)...")
    models['away'].fit(features, training_data['PTS_AWAY'])
    if progress_callback:
        progress_callback("Training total-points model (3/4)...")
    models['total'].fit(features, training_data['TOTAL_SCORE'])
    if progress_callback:
        progress_callback("Training winner model (4/4)...")
    winner_target = (
        training_data['PTS_HOME'] > training_data['PTS_AWAY']
    ).astype(int)
    models['winner'].fit(features, winner_target)

    if progress_callback:
        progress_callback("Saving model artifacts and updated game history...")
    _save_artifact(models, 'nba_total_model.pkl')
    _save_artifact(FEATURE_COLS, 'feature_cols.pkl')
    _save_history(history)

    return {
        'seasons': seasons,
        'training_games': int(len(training_data)),
        'history_rows': int(len(history)),
        'history_through': history['GAME_DATE'].max().date().isoformat(),
    }
