from functools import lru_cache
from io import BytesIO
import json
import logging
from pathlib import Path
import pickle
import threading
import time

from nba_api.stats.static import teams as nba_teams
import pandas as pd
from pypdf import PdfReader
from pypdf.errors import PdfReadError
import requests


BASE_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)
NBA_INJURY_REPORT_PAGE = 'https://www.nba.com/players/injury-report'
NBA_TEAM_NAMES = {
    team['full_name']: team['abbreviation']
    for team in nba_teams.get_teams()
}
NBA_TEAM_NAMES.update({'LA Clippers': 'LAC', 'LA Lakers': 'LAL'})
INJURY_STATUSES = {'Out', 'Questionable', 'Probable', 'Available', 'Doubtful'}
ESPN_TO_NBA = {
    'GS': 'GSW',
    'WSH': 'WAS',
    'NO': 'NOP',
    'NY': 'NYK',
    'SA': 'SAS',
    'UTAH': 'UTA',
}
STAR_PLAYERS = {
    'Jayson Tatum': -4.0, 'Jaylen Brown': -3.0, 'Giannis Antetokounmpo': -4.5,
    'Joel Embiid': -4.0, 'Tyrese Maxey': -2.5, 'Jalen Brunson': -3.5,
    'Donovan Mitchell': -3.5, 'Evan Mobley': -2.0, 'Paolo Banchero': -3.0,
    'Franz Wagner': -2.5, 'Trae Young': -3.5, 'Cade Cunningham': -3.5,
    'Jalen Duren': -1.5, 'Tyrese Haliburton': -3.5, 'Pascal Siakam': -2.0,
    'Damian Lillard': -3.5, 'Jimmy Butler': -3.0, 'Tyler Herro': -2.5,
    'Brandon Ingram': -2.0, 'Scottie Barnes': -2.5, 'LaMelo Ball': -3.0,
    'Nikola Jokic': -5.0, 'Jamal Murray': -2.5, 'Shai Gilgeous-Alexander': -4.5,
    'Luka Doncic': -4.5, 'LeBron James': -3.5, 'Austin Reaves': -2.0,
    'Stephen Curry': -4.0, 'Kevin Durant': -4.0, 'Devin Booker': -3.0,
    'Anthony Edwards': -4.0, 'Julius Randle': -2.0, 'Anthony Davis': -3.5,
    'Kyrie Irving': -3.0, 'Kawhi Leonard': -3.5, 'James Harden': -3.0,
    'Victor Wembanyama': -4.0, "De'Aaron Fox": -2.5, 'Ja Morant': -3.5,
    'Jaren Jackson Jr.': -2.5, 'Lauri Markkanen': -2.5, 'Zion Williamson': -3.0,
    'Deandre Ayton': -1.5, 'Jalen Williams': -2.5, 'Chet Holmgren': -2.0,
    'Alperen Sengun': -2.5, 'Jalen Green': -2.0, 'Karl-Anthony Towns': -2.5,
}

_INJURY_CACHE_UNAVAILABLE = object()
_INJURY_CACHE = None
_INJURY_CACHE_TIME = 0
_INJURY_REPORT_UPDATED_AT = None
_CACHE_TTL = 900
_INJURY_CACHE_LOCK = threading.Lock()


def load_artifacts():
    artifact_paths = (
        BASE_DIR / 'nba_total_model.pkl',
        BASE_DIR / 'feature_cols.pkl',
        BASE_DIR / 'nba_5years_history.csv',
    )
    signature = tuple(
        (path.stat().st_mtime_ns, path.stat().st_size)
        for path in artifact_paths
    )
    return _load_artifacts(signature)


@lru_cache(maxsize=1)
def _load_artifacts(signature):
    with (BASE_DIR / 'nba_total_model.pkl').open('rb') as model_file:
        models = pickle.load(model_file)
    if not isinstance(models, dict):
        models = {'total': models}
    with (BASE_DIR / 'feature_cols.pkl').open('rb') as feature_file:
        feature_cols = pickle.load(feature_file)
    history = pd.read_csv(
        BASE_DIR / 'nba_5years_history.csv',
        parse_dates=['GAME_DATE'],
    )
    history = history.sort_values(['TEAM_ABBREVIATION', 'GAME_DATE'])
    return models, feature_cols, history


def get_team_live_features(team_abbr, hist_df, game_date=None):
    target_date = (
        pd.Timestamp(game_date).normalize()
        if game_date is not None
        else pd.Timestamp(pd.Timestamp.now(tz='America/New_York').date())
    )
    df = hist_df[hist_df['TEAM_ABBREVIATION'] == team_abbr].copy()
    df = df.sort_values('GAME_DATE').tail(25)
    if len(df) == 0:
        out = {}
        for col in ['PTS', 'OPP_PTS', 'PACE', 'FG_PCT', 'FG3_PCT', 'REB', 'AST', 'TOV', 'STL', 'BLK']:
            out[f'{col}_LAST5'] = 112.0 if col in ['PTS', 'OPP_PTS'] else (100.0 if col == 'PACE' else 0.46)
            out[f'{col}_LAST10'] = out[f'{col}_LAST5']
            out[f'{col}_SEASON'] = out[f'{col}_LAST5']
        out['REST'] = 2
        out['REST_GAP'] = None
        out['REST_REAL'] = None
        out['LAST_DATE'] = None
        out['B2B'] = 0
        return out

    out = {}
    base_cols = ['PTS', 'OPP_PTS', 'PACE', 'FG_PCT', 'FG3_PCT', 'REB', 'AST', 'TOV', 'STL', 'BLK']
    for col in base_cols:
        out[f'{col}_LAST5'] = df[col].ewm(span=5, adjust=False).mean().iloc[-1]
        out[f'{col}_LAST10'] = df[col].ewm(span=10, adjust=False).mean().iloc[-1]
        out[f'{col}_SEASON'] = df[col].rolling(20, min_periods=1).mean().iloc[-1]
    last_date = pd.Timestamp(df['GAME_DATE'].iloc[-1]).normalize()
    rest_gap = (target_date - last_date).days
    if rest_gap < 0:
        raise ValueError(
            f'{team_abbr} has a recorded game after the prediction date.'
        )
    rest = max(rest_gap, 1)
    out['REST'] = rest
    out['REST_GAP'] = rest_gap
    out['REST_REAL'] = max(rest_gap - 1, 0)
    out['B2B'] = 1 if rest_gap == 1 else 0
    out['LAST_DATE'] = last_date
    return out


def _parse_official_injury_report_pages(pages):
    injuries_by_team = {}
    team_status = {}
    current_team = None
    current_player = None
    surname_parts = []
    surname_complete = False
    team_parts = []
    team_row_y = None
    submission_words = []
    header_words = {
        'AM', 'Current', 'Date', 'Game', 'Injury', 'Matchup', 'Name', 'of',
        'Page', 'PM', 'Player', 'Reason', 'Report:', 'Status', 'Team', 'Time',
        '1', '2', '3',
    }

    def finish_player():
        nonlocal current_player
        if current_player and current_player.get('status') and current_team:
            reason = ' '.join(current_player['reason']).strip()
            reason_lower = reason.lower()
            if not reason_lower.startswith(('g league', 'not with team')):
                injuries_by_team.setdefault(current_team, []).append({
                    'name': current_player['name'],
                    'status': current_player['status'],
                    'reason': reason,
                })
        current_player = None

    def flush_team():
        nonlocal team_parts, team_row_y, current_team
        if team_parts:
            team_name = ' '.join(team_parts)
            if team_name in NBA_TEAM_NAMES:
                finish_player()
                current_team = NBA_TEAM_NAMES[team_name]
                team_status.setdefault(current_team, 'submitted')
                submission_words.clear()
            team_parts = []
            team_row_y = None

    for page in pages:
        fragments = []

        def collect_text(text, _, transform, __, ___):
            if text.strip():
                x = round(transform[4], 1)
                y = round(transform[5], 1)
                for token in text.replace('\n', ' ').split():
                    fragments.append((x, y, token))

        page.extract_text(visitor_text=collect_text)
        for x, y, token in fragments:
            if (
                y < 80
                or y > 530
                or (105 <= y <= 125 and token in header_words)
            ):
                continue
            if 250 <= x < 420:
                if team_parts and team_row_y is not None and abs(team_row_y - y) > 2:
                    flush_team()
                if not team_parts:
                    team_row_y = y
                team_parts.append(token)
                continue

            flush_team()
            if 420 <= x < 580:
                if token.endswith(','):
                    if current_player:
                        finish_player()
                    surname_parts.append(token.rstrip(','))
                    surname_complete = True
                elif surname_complete:
                    last_name = ' '.join(surname_parts).replace('- ', '-')
                    current_player = {
                        'name': f'{token} {last_name}',
                        'status': None,
                        'reason': [],
                    }
                    surname_parts = []
                    surname_complete = False
                else:
                    if not surname_parts:
                        finish_player()
                    surname_parts.append(token)
                continue

            if 580 <= x < 660 and current_player and token in INJURY_STATUSES:
                current_player['status'] = token
                continue

            if x >= 660:
                if current_player and current_player.get('status'):
                    current_player['reason'].append(token)
                else:
                    submission_words = (submission_words + [token.upper()])[-4:]
                    if submission_words[-3:] == ['NOT', 'YET', 'SUBMITTED']:
                        if current_team:
                            team_status[current_team] = 'not_submitted'
                    elif submission_words == ['NO', 'INJURIES', 'TO', 'REPORT']:
                        if current_team:
                            team_status[current_team] = 'submitted'

    finish_player()
    flush_team()
    if not team_status:
        raise ValueError('The official NBA report contained no team entries.')
    return {
        'players': injuries_by_team,
        'team_status': team_status,
    }


def _fetch_official_injury_report():
    response = requests.get(
        NBA_INJURY_REPORT_PAGE,
        headers={'User-Agent': 'Mozilla/5.0'},
        timeout=20,
    )
    response.raise_for_status()
    marker = '"injuryReports":'
    marker_index = response.text.find(marker)
    if marker_index < 0:
        raise ValueError('The official NBA injury report page has no report data.')
    report_data, _ = json.JSONDecoder().raw_decode(
        response.text[marker_index + len(marker):]
    )
    reports = report_data.get('reports')
    if not isinstance(reports, list) or not reports:
        raise ValueError('The official NBA injury report has no PDF reports.')
    latest_report = reports[-1]
    report_url = latest_report.get('url', '')
    if not report_url.startswith(
        'https://ak-static.cms.nba.com/referee/injury/'
    ):
        raise ValueError('The official NBA injury report PDF URL is invalid.')

    pdf_response = requests.get(
        report_url,
        headers={'User-Agent': 'Mozilla/5.0'},
        timeout=20,
    )
    pdf_response.raise_for_status()
    reader = PdfReader(BytesIO(pdf_response.content))
    parsed_report = _parse_official_injury_report_pages(reader.pages)
    return parsed_report, report_data.get('lastUpdated')


def load_injuries_real(force_refresh=False):
    global _INJURY_CACHE, _INJURY_CACHE_TIME, _INJURY_REPORT_UPDATED_AT
    with _INJURY_CACHE_LOCK:
        if (
            not force_refresh
            and _INJURY_CACHE is not None
            and (time.time() - _INJURY_CACHE_TIME) < _CACHE_TTL
        ):
            if _INJURY_CACHE is _INJURY_CACHE_UNAVAILABLE:
                return None
            return _INJURY_CACHE

        try:
            _INJURY_CACHE, _INJURY_REPORT_UPDATED_AT = (
                _fetch_official_injury_report()
            )
        except (requests.RequestException, PdfReadError, ValueError) as error:
            logger.warning('Could not load the official NBA injury report: %s', error)
            _INJURY_CACHE = _INJURY_CACHE_UNAVAILABLE
            _INJURY_CACHE_TIME = time.time()
            _INJURY_REPORT_UPDATED_AT = None
            return None
        _INJURY_CACHE_TIME = time.time()
        return _INJURY_CACHE


def get_injuries_live(team_abbr):
    injury_report = load_injuries_real()
    if injury_report is None:
        return 'Official NBA injury report unavailable', 0, 0.0
    status = injury_report['team_status'].get(team_abbr)
    if status != 'submitted':
        return 'Official NBA report not yet submitted', 0, 0.0
    players = injury_report['players'].get(team_abbr, [])
    if not players:
        return 'No injuries listed in official NBA report', 0, 0.0
    out_count = 0
    adjustment = 0.0
    parts = []
    for player in players:
        name = player['name']
        status = player['status']
        reason = player.get('reason', '')
        if reason.lower().startswith('injury/illness -'):
            reason = reason[len('Injury/Illness -'):].strip()
        status_detail = f'{status} - {reason}' if reason else status
        status_lower = status.lower()
        if 'out' in status_lower and 'doubt' not in status_lower:
            out_count += 1
            if name in STAR_PLAYERS:
                adjustment += STAR_PLAYERS[name]
                parts.append(
                    f'{name} ({status_detail} ⭐ {STAR_PLAYERS[name]:+.1f})'
                )
            else:
                adjustment -= 1.0
                parts.append(f'{name} ({status_detail})')
        elif 'day-to-day' in status_lower or 'questionable' in status_lower or 'doubtful' in status_lower or 'doubt' in status_lower:
            adjustment -= 0.5
            parts.append(
                f'{name} ({status_detail} ⭐)'
                if name in STAR_PLAYERS
                else f'{name} ({status_detail})'
            )
        else:
            parts.append(f'{name} ({status_detail})')
    adjustment = max(adjustment, -8.0)
    return ', '.join(parts), out_count, adjustment


def predict_game(home_abbr, away_abbr, line, game_date=None):
    models, feature_cols, history = load_artifacts()
    model_total = models.get('total')
    model_home = models.get('home')
    model_away = models.get('away')
    model_winner = models.get('winner')

    home_injuries, home_out, home_adjustment = get_injuries_live(home_abbr)
    away_injuries, away_out, away_adjustment = get_injuries_live(away_abbr)
    home_features = get_team_live_features(home_abbr, history, game_date)
    away_features = get_team_live_features(away_abbr, history, game_date)

    feature_dict = {}
    feature_names = [
        'PTS_LAST5', 'OPP_PTS_LAST5', 'PACE_LAST5', 'FG_PCT_LAST5', 'FG3_PCT_LAST5',
        'REB_LAST5', 'AST_LAST5', 'TOV_LAST5', 'STL_LAST5', 'BLK_LAST5',
        'PTS_LAST10', 'OPP_PTS_LAST10', 'PACE_LAST10', 'FG_PCT_LAST10', 'FG3_PCT_LAST10',
        'REB_LAST10', 'AST_LAST10', 'TOV_LAST10', 'STL_LAST10', 'BLK_LAST10',
        'PTS_SEASON', 'OPP_PTS_SEASON', 'PACE_SEASON', 'FG_PCT_SEASON', 'FG3_PCT_SEASON',
        'REB_SEASON', 'AST_SEASON', 'TOV_SEASON', 'STL_SEASON', 'BLK_SEASON',
    ]
    for name in feature_names:
        feature_dict[f'HOME_{name}'] = home_features.get(name, 112.0)
        feature_dict[f'AWAY_{name}'] = away_features.get(name, 112.0)
    feature_dict['HOME_REST'] = home_features['REST']
    feature_dict['AWAY_REST'] = away_features['REST']
    feature_dict['HOME_B2B'] = home_features['B2B']
    feature_dict['AWAY_B2B'] = away_features['B2B']
    feature_dict['EXPECTED_TOTAL'] = home_features['PTS_LAST5'] + away_features['PTS_LAST5']
    feature_dict['EXPECTED_TOTAL_10'] = (
        home_features['PTS_LAST10'] + away_features['PTS_LAST10']
    )
    feature_dict['PACE_AVG'] = (home_features['PACE_LAST5'] + away_features['PACE_LAST5']) / 2
    feature_dict['DEF_AVG'] = (home_features['OPP_PTS_LAST5'] + away_features['OPP_PTS_LAST5']) / 2
    feature_dict['HOME_ADV'] = (
        home_features['PTS_LAST5'] - home_features['OPP_PTS_LAST5']
    )
    feature_dict['AWAY_ADV'] = (
        away_features['PTS_LAST5'] - away_features['OPP_PTS_LAST5']
    )
    feature_dict['PACE_DIFF'] = abs(
        home_features['PACE_LAST5'] - away_features['PACE_LAST5']
    )
    feature_dict['REST_DIFF'] = home_features['REST'] - away_features['REST']
    feature_dict['OFF_DIFF'] = (
        home_features['PTS_LAST5'] - away_features['OPP_PTS_LAST5']
    )
    feature_dict['DEF_DIFF'] = (
        away_features['PTS_LAST5'] - home_features['OPP_PTS_LAST5']
    )
    feature_dict['FG3_AVG'] = (
        home_features['FG3_PCT_LAST5'] + away_features['FG3_PCT_LAST5']
    ) / 2
    feature_dict['TOV_TOTAL'] = (
        home_features['TOV_LAST5'] + away_features['TOV_LAST5']
    )
    feature_dict['AST_TOTAL'] = (
        home_features['AST_LAST5'] + away_features['AST_LAST5']
    )
    feature_dict['REB_TOTAL'] = (
        home_features['REB_LAST5'] + away_features['REB_LAST5']
    )
    for column in feature_cols:
        if column not in feature_dict:
            feature_dict[column] = 0.0
    features = pd.DataFrame([feature_dict])[feature_cols]

    base_prediction = float(model_total.predict(features)[0]) if model_total is not None else feature_dict['EXPECTED_TOTAL']
    predicted_total = base_prediction + home_adjustment + away_adjustment
    if model_home is not None and model_away is not None:
        predicted_home = float(model_home.predict(features)[0]) + home_adjustment
        predicted_away = float(model_away.predict(features)[0]) + away_adjustment
    else:
        predicted_home = predicted_total / 2 + 1.5
        predicted_away = predicted_total / 2 - 1.5

    winner = None
    winner_probability = None
    winner_agrees = None
    if model_winner is not None:
        probabilities = model_winner.predict_proba(features)[0]
        home_win_probability = float(probabilities[1]) if len(probabilities) > 1 else 0.5
        winner = home_abbr if home_win_probability >= 0.5 else away_abbr
        winner_probability = home_win_probability if home_win_probability >= 0.5 else 1 - home_win_probability
        predicted_by_score = home_abbr if predicted_home > predicted_away else away_abbr
        winner_agrees = winner == predicted_by_score

    edge = predicted_total - line
    return {
        'home_team': home_abbr,
        'away_team': away_abbr,
        'line': line,
        'predicted_home': predicted_home,
        'predicted_away': predicted_away,
        'predicted_total': predicted_total,
        'base_prediction': base_prediction,
        'home_adjustment': home_adjustment,
        'away_adjustment': away_adjustment,
        'edge': edge,
        'pick': 'OVER' if edge > 0 else 'UNDER',
        'winner': winner,
        'winner_probability': winner_probability,
        'winner_agrees': winner_agrees,
        'injuries': {
            'home': {'report': home_injuries, 'out_count': home_out},
            'away': {'report': away_injuries, 'out_count': away_out},
            'source': 'Official NBA',
            'updated_at': _INJURY_REPORT_UPDATED_AT,
        },
        'recent_points': {
            'home': home_features['PTS_LAST5'],
            'away': away_features['PTS_LAST5'],
        },
        'rest': {
            'home': {
                'days': home_features['REST'],
                'actual_days': home_features['REST_REAL'],
                'game_gap': home_features['REST_GAP'],
                'last_game_date': (
                    home_features['LAST_DATE'].date().isoformat()
                    if home_features['LAST_DATE'] is not None
                    else None
                ),
            },
            'away': {
                'days': away_features['REST'],
                'actual_days': away_features['REST_REAL'],
                'game_gap': away_features['REST_GAP'],
                'last_game_date': (
                    away_features['LAST_DATE'].date().isoformat()
                    if away_features['LAST_DATE'] is not None
                    else None
                ),
            },
        },
    }
