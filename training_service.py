# training_service.py - CORRECTED: Load 5 years from cache, fetch ONLY latest games
import time
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, accuracy_score
from nba_api.stats.endpoints import leaguegamefinder

MODEL_FILE = 'nba_total_model.pkl'
HISTORY_FILE = 'nba_5years_history.csv'
FEATURE_FILE = 'feature_cols.pkl'
RAW_FILE = 'nba_raw_games.csv'  # NEW: cache for raw games - this is the key

# Only current seasons fit fetch fresh. Old ones never change.
CURRENT_SEASONS = ['2025-26', '2026-27']
ALL_SEASONS = ['2021-22', '2022-23', '2023-24', '2024-25', '2025-26', '2026-27']

def seasons_to_fetch():
    return CURRENT_SEASONS

def _fetch_one_season(season, retries=5):
    last_err = None
    for attempt in range(retries):
        try:
            print(f"Fetching {season}... attempt {attempt+1}/{retries}")
            df = leaguegamefinder.LeagueGameFinder(
                season_nullable=season,
                season_type_nullable='Regular Season'
            ).get_data_frames()[0]
            return df
        except Exception as e:
            last_err = e
            wait = 10 * (2 ** attempt)  # 10, 20, 40, 80, 160
            print(f"Timeout {season}: retrying in {wait}s...")
            time.sleep(wait)
    raise TimeoutError(f"NBA Stats timed out fetching {season} after {retries} attempts") from last_err

def _load_or_fetch_raw_games(progress_callback=None):
    def log(msg):
        print(msg)
        if progress_callback:
            progress_callback(msg)

    # 1. FIRST TIME EVER: No cache -> fetch all once, save RAW
    if not Path(RAW_FILE).exists():
        log("No raw cache found - first run, fetching all seasons once...")
        all_df = []
        for season in ALL_SEASONS:
            df = _fetch_one_season(season)
            all_df.append(df)
            time.sleep(1.5)
        games = pd.concat(all_df, ignore_index=True)
        games.to_csv(RAW_FILE, index=False)
        log(f"Saved raw cache: {len(games)} rows -> {RAW_FILE}")
        return games, len(games)

    # 2. NORMAL RUN: Load cache, fetch ONLY current seasons
    games_old = pd.read_csv(RAW_FILE)
    old_ids = set(games_old['GAME_ID'].astype(str)) if 'GAME_ID' in games_old.columns else set()
    log(f"Loaded raw cache: {len(games_old)} rows | Max GAME_ID: {max(old_ids) if old_ids else 'none'}")

    new_rows = []
    for season in CURRENT_SEASONS:
        try:
            df_fresh = _fetch_one_season(season)
        except Exception as e:
            log(f"Could not fetch {season}, using cache only: {e}")
            continue
        # Keep only NEW GAME_IDs - this is how latest game enters
        if 'GAME_ID' in df_fresh.columns:
            mask_new = ~df_fresh['GAME_ID'].astype(str).isin(old_ids)
            df_new = df_fresh[mask_new]
            log(f"{season}: Fresh {len(df_fresh)} | New {len(df_new)}")
            if len(df_new):
                new_rows.append(df_new)
                old_ids.update(df_new['GAME_ID'].astype(str))
        time.sleep(1.5)

    if not new_rows:
        log("No new games. History is up to date.")
        return games_old, 0

    games = pd.concat([games_old] + new_rows, ignore_index=True)
    games.to_csv(RAW_FILE, index=False)
    log(f"Added {sum(len(x) for x in new_rows)} new rows. New total: {len(games)}")
    return games, sum(len(x) for x in new_rows)

def retrain_models(progress_callback=None, force_retrain=False):
    return _retrain_models(progress_callback, force_retrain=force_retrain)

def _retrain_models(progress_callback=None, force_retrain=False):
    def log(msg):
        print(msg)
        if progress_callback:
            progress_callback(msg)

    # ========== 1. FETCH DATA - INCREMENTAL ==========
    games, new_count = _load_or_fetch_raw_games(progress_callback)

    # If no new game and model already exists, skip retrain
    if not force_retrain and new_count == 0 and Path(MODEL_FILE).exists() and Path(HISTORY_FILE).exists():
        hist = pd.read_csv(HISTORY_FILE, parse_dates=['GAME_DATE'])
        return {
            "status": "skipped",
            "training_games": len(hist),
            "history_through": hist['GAME_DATE'].max().date().isoformat(),
            "history_rows": len(hist),
            "new_games": 0,
            "message": "No new games, model already up to date"
        }

    games['GAME_DATE'] = pd.to_datetime(games['GAME_DATE'])
    games = games.sort_values(['GAME_DATE','GAME_ID'])
    games = games.drop_duplicates(subset=['GAME_ID', 'TEAM_ID'], keep='first')

    home = games[games['MATCHUP'].str.contains('vs.', na=False)].copy()
    away = games[games['MATCHUP'].str.contains('@', na=False)].copy()
    home = home.add_suffix('_HOME')
    away = away.add_suffix('_AWAY')

    merged = pd.merge(home, away, left_on='GAME_ID_HOME', right_on='GAME_ID_AWAY', how='inner')
    merged['TOTAL_SCORE'] = merged['PTS_HOME'] + merged['PTS_AWAY']
    merged['PTS_HOME_TRUE'] = merged['PTS_HOME']
    merged['PTS_AWAY_TRUE'] = merged['PTS_AWAY']
    merged['GAME_DATE'] = merged['GAME_DATE_HOME']
    merged = merged.sort_values('GAME_DATE').reset_index(drop=True)
    merged = merged[(merged['TOTAL_SCORE'] > 170) & (merged['TOTAL_SCORE'] < 280)]

    merged['POSS_HOME'] = merged['FGA_HOME'] + merged['TOV_HOME'] + 0.44*merged['FTA_HOME'] - merged['OREB_HOME']
    merged['POSS_AWAY'] = merged['FGA_AWAY'] + merged['TOV_AWAY'] + 0.44*merged['FTA_AWAY'] - merged['OREB_AWAY']
    merged['GAME_PACE'] = (merged['POSS_HOME'] + merged['POSS_AWAY']) / 2

    # ========== 2. BUILD LONG FORMAT - YOUR EXACT CODE ==========
    long = []
    for _, r in merged.iterrows():
        long.append({'GAME_DATE': r['GAME_DATE'],'TEAM_ABBREVIATION': r['TEAM_ABBREVIATION_HOME'],'IS_HOME': 1,'PTS': r['PTS_HOME'], 'OPP_PTS': r['PTS_AWAY'],'PACE': r['POSS_HOME'],'FG_PCT': r['FG_PCT_HOME'], 'FG3_PCT': r['FG3_PCT_HOME'],'REB': r['REB_HOME'], 'AST': r['AST_HOME'], 'TOV': r['TOV_HOME'],'STL': r['STL_HOME'], 'BLK': r['BLK_HOME'],'GAME_ID': r['GAME_ID_HOME']})
        long.append({'GAME_DATE': r['GAME_DATE'],'TEAM_ABBREVIATION': r['TEAM_ABBREVIATION_AWAY'],'IS_HOME': 0,'PTS': r['PTS_AWAY'], 'OPP_PTS': r['PTS_HOME'],'PACE': r['POSS_AWAY'],'FG_PCT': r['FG_PCT_AWAY'], 'FG3_PCT': r['FG3_PCT_AWAY'],'REB': r['REB_AWAY'], 'AST': r['AST_AWAY'], 'TOV': r['TOV_AWAY'],'STL': r['STL_AWAY'], 'BLK': r['BLK_AWAY'],'GAME_ID': r['GAME_ID_HOME']})

    long_df = pd.DataFrame(long)
    long_df = long_df.drop_duplicates(subset=['GAME_ID', 'TEAM_ABBREVIATION'], keep='first')
    long_df = long_df.sort_values(['TEAM_ABBREVIATION','GAME_DATE']).reset_index(drop=True)
    long_df['SEASON'] = np.where(long_df['GAME_DATE'].dt.month >= 10, long_df['GAME_DATE'].dt.year, long_df['GAME_DATE'].dt.year - 1)
    long_df['PREV_DATE'] = long_df.groupby(['TEAM_ABBREVIATION','SEASON'])['GAME_DATE'].shift(1)
    long_df['REST_DAYS'] = (long_df['GAME_DATE'] - long_df['PREV_DATE']).dt.days.fillna(3)
    long_df['REST_CLIP'] = long_df['REST_DAYS'].clip(1, 4)
    long_df['IS_B2B'] = (long_df['REST_DAYS'] == 1).astype(int)

    BASE_COLS = ['PTS','OPP_PTS','PACE','FG_PCT','FG3_PCT','REB','AST','TOV','STL','BLK']
    for col in BASE_COLS:
        long_df[f'{col}_LAST5'] = long_df.groupby(['TEAM_ABBREVIATION','SEASON'])[col].transform(lambda x: x.shift(1).ewm(span=5, adjust=False).mean())
        long_df[f'{col}_LAST10'] = long_df.groupby(['TEAM_ABBREVIATION','SEASON'])[col].transform(lambda x: x.shift(1).ewm(span=10, adjust=False).mean())
        long_df[f'{col}_SEASON'] = long_df.groupby(['TEAM_ABBREVIATION','SEASON'])[col].transform(lambda x: x.shift(1).rolling(20, min_periods=1).mean())

    long_df.to_csv(HISTORY_FILE, index=False)
    log(f"Saved history: {len(long_df)} rows | Max date: {long_df['GAME_DATE'].max().date()}")

    # ========== 3. BUILD FEATURES - YOUR EXACT CODE ==========
    feat_map = long_df.set_index(['GAME_ID','TEAM_ABBREVIATION']).to_dict('index')
    def getf(gid, team, feat):
        try: return feat_map[(gid, team)][feat]
        except: return np.nan

    rows = []
    for _, r in merged.iterrows():
        f = {'TOTAL_SCORE': r['TOTAL_SCORE'],'PTS_HOME': r['PTS_HOME_TRUE'],'PTS_AWAY': r['PTS_AWAY_TRUE'],'GAME_DATE': r['GAME_DATE'],'HOME_TEAM': r['TEAM_ABBREVIATION_HOME'],'AWAY_TEAM': r['TEAM_ABBREVIATION_AWAY']}
        for col in ['PTS_LAST5','OPP_PTS_LAST5','PACE_LAST5','FG_PCT_LAST5','FG3_PCT_LAST5','REB_LAST5','AST_LAST5','TOV_LAST5','STL_LAST5','BLK_LAST5','PTS_LAST10','OPP_PTS_LAST10','PACE_LAST10','PTS_SEASON','OPP_PTS_SEASON','PACE_SEASON']:
            f[f'HOME_{col}'] = getf(r['GAME_ID_HOME'], r['TEAM_ABBREVIATION_HOME'], col)
            f[f'AWAY_{col}'] = getf(r['GAME_ID_HOME'], r['TEAM_ABBREVIATION_AWAY'], col)
        f['HOME_REST'] = getf(r['GAME_ID_HOME'], r['TEAM_ABBREVIATION_HOME'], 'REST_CLIP')
        f['AWAY_REST'] = getf(r['GAME_ID_HOME'], r['TEAM_ABBREVIATION_AWAY'], 'REST_CLIP')
        f['HOME_B2B'] = getf(r['GAME_ID_HOME'], r['TEAM_ABBREVIATION_HOME'], 'IS_B2B')
        f['AWAY_B2B'] = getf(r['GAME_ID_HOME'], r['TEAM_ABBREVIATION_AWAY'], 'IS_B2B')
        f['EXPECTED_TOTAL'] = f['HOME_PTS_LAST5'] + f['AWAY_PTS_LAST5']
        f['PACE_AVG'] = (f['HOME_PACE_LAST5'] + f['AWAY_PACE_LAST5'])/2
        f['DEF_AVG'] = (f['HOME_OPP_PTS_LAST5'] + f['AWAY_OPP_PTS_LAST5'])/2
        f['HOME_ADV'] = f['HOME_PTS_LAST5'] - f['HOME_OPP_PTS_LAST5']
        f['AWAY_ADV'] = f['AWAY_PTS_LAST5'] - f['AWAY_OPP_PTS_LAST5']
        f['PACE_DIFF'] = abs(f['HOME_PACE_LAST5'] - f['AWAY_PACE_LAST5'])
        f['REST_DIFF'] = f['HOME_REST'] - f['AWAY_REST']
        f['OFF_DIFF'] = f['HOME_PTS_LAST5'] - f['AWAY_OPP_PTS_LAST5']
        f['DEF_DIFF'] = f['AWAY_PTS_LAST5'] - f['HOME_OPP_PTS_LAST5']
        f['FG3_AVG'] = (f['HOME_FG3_PCT_LAST5'] + f['AWAY_FG3_PCT_LAST5'])/2
        f['TOV_TOTAL'] = f['HOME_TOV_LAST5'] + f['AWAY_TOV_LAST5']
        f['AST_TOTAL'] = f['HOME_AST_LAST5'] + f['AWAY_AST_LAST5']
        f['REB_TOTAL'] = f['HOME_REB_LAST5'] + f['AWAY_REB_LAST5']
        f['EXPECTED_TOTAL_10'] = f['HOME_PTS_LAST10'] + f['AWAY_PTS_LAST10']
        rows.append(f)

    df_final = pd.DataFrame(rows).dropna()
    df_final = df_final[(df_final['TOTAL_SCORE'] > 170) & (df_final['TOTAL_SCORE'] < 280)]
    df_final = df_final.sort_values('GAME_DATE').reset_index(drop=True)

    feature_cols = ['HOME_PTS_LAST5','AWAY_PTS_LAST5','HOME_OPP_PTS_LAST5','AWAY_OPP_PTS_LAST5','HOME_PACE_LAST5','AWAY_PACE_LAST5','HOME_FG_PCT_LAST5','AWAY_FG_PCT_LAST5','HOME_FG3_PCT_LAST5','AWAY_FG3_PCT_LAST5','HOME_REB_LAST5','AWAY_REB_LAST5','HOME_AST_LAST5','AWAY_AST_LAST5','HOME_TOV_LAST5','AWAY_TOV_LAST5','HOME_STL_LAST5','AWAY_STL_LAST5','HOME_BLK_LAST5','AWAY_BLK_LAST5','HOME_PTS_LAST10','AWAY_PTS_LAST10','HOME_OPP_PTS_LAST10','AWAY_OPP_PTS_LAST10','HOME_PACE_LAST10','AWAY_PACE_LAST10','HOME_PTS_SEASON','AWAY_PTS_SEASON','HOME_OPP_PTS_SEASON','AWAY_OPP_PTS_SEASON','HOME_PACE_SEASON','AWAY_PACE_SEASON','EXPECTED_TOTAL','EXPECTED_TOTAL_10','PACE_AVG','DEF_AVG','HOME_REST','AWAY_REST','HOME_B2B','AWAY_B2B','HOME_ADV','AWAY_ADV','PACE_DIFF','REST_DIFF','OFF_DIFF','DEF_DIFF','FG3_AVG','TOV_TOTAL','AST_TOTAL','REB_TOTAL']

    X = df_final[feature_cols]
    y_total = df_final['TOTAL_SCORE']; y_home = df_final['PTS_HOME']; y_away = df_final['PTS_AWAY']; y_win = (df_final['PTS_HOME'] > df_final['PTS_AWAY']).astype(int)
    test_mask = df_final['GAME_DATE'] >= '2025-10-01'
    X_train, X_test = X[~test_mask], X[test_mask]
    y_total_train, y_total_test = y_total[~test_mask], y_total[test_mask]
    y_home_train, y_home_test = y_home[~test_mask], y_home[test_mask]
    y_away_train, y_away_test = y_away[~test_mask], y_away[test_mask]
    y_win_train, y_win_test = y_win[~test_mask], y_win[test_mask]

    # ========== 4. TRAIN - YOUR EXACT PARAMS ==========
    params = dict(n_estimators=800, max_depth=4, learning_rate=0.02, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1)
    log("Training HOME..."); model_home = xgb.XGBRegressor(**params); model_home.fit(X_train, y_home_train)
    log("Training AWAY..."); model_away = xgb.XGBRegressor(**params); model_away.fit(X_train, y_away_train)
    log("Training TOTAL..."); model_total = xgb.XGBRegressor(**params); model_total.fit(X_train, y_total_train)
    log("Training WINNER..."); model_winner = xgb.XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1, eval_metric='logloss'); model_winner.fit(X_train, y_win_train)

    # ========== 5. EVALUATE ==========
    pred_home = np.clip(model_home.predict(X_test), 85, 145)
    pred_away = np.clip(model_away.predict(X_test), 85, 145)
    pred_total = np.clip(pred_home + pred_away, 180, 260)
    mae_new = mean_absolute_error(y_total_test, pred_total)
    log(f"NEW 2-Model MAE: {mae_new:.2f} | Test: {len(X_test)} games")

    # ========== 6. SAVE ==========
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump({'home': model_home, 'away': model_away, 'total': model_total, 'winner': model_winner}, f)
    with open(FEATURE_FILE, 'wb') as f:
        pickle.dump(feature_cols, f)
    log(f"Saved {MODEL_FILE} + {FEATURE_FILE}")

    return {
        "status": "success",
        "training_games": len(df_final),
        "history_through": long_df['GAME_DATE'].max().date().isoformat(),
        "history_rows": len(long_df),
        "new_games": new_count,
        "mae": round(float(mae_new), 2),
    }

if __name__ == "__main__":
    print(retrain_models())