import streamlit as st
import pandas as pd
import pickle
import requests
import time
from datetime import datetime, timedelta
import pytz

st.set_page_config(page_title="NBA Total Predictor", layout="centered")
st.title("🏀 NBA Total Predictor")
st.caption("Model asks for Bet MAIN LINE - Type it, Model will predict")

# ===== LOAD MODEL - FIXED FOR 4 MODELS =====
@st.cache_resource
def load_stuff():
    models = pickle.load(open('nba_total_model.pkl','rb'))
    # Backward compat: if old file na single model, wrap am
    if not isinstance(models, dict):
        models = {'total': models}
    feature_cols = pickle.load(open('feature_cols.pkl','rb'))
    history = pd.read_csv('nba_5years_history.csv', parse_dates=['GAME_DATE'])
    history = history.sort_values(['TEAM_ABBREVIATION','GAME_DATE'])
    return models, feature_cols, history

models, feature_cols, history = load_stuff()
model_total = models.get('total')
model_home = models.get('home')
model_away = models.get('away')
model_winner = models.get('winner')
st.caption(f"Models loaded: {list(models.keys())} | Features: {len(feature_cols)} | History max: {history['GAME_DATE'].max().date()}")

# ===== STAR ADJUSTMENTS - SAME AS COLAB CELL 3 V3 =====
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

# ===== LIVE FEATURES - MUST MATCH TRAINING EWMA (CELL 2) =====
def get_team_live_features(team_abbr, hist_df):
    df = hist_df[hist_df['TEAM_ABBREVIATION'] == team_abbr].copy()
    df = df.sort_values('GAME_DATE')
    df = df.tail(25)
    if len(df) == 0:
        # Fallback - use league avg
        out = {}
        for col in ['PTS','OPP_PTS','PACE','FG_PCT','FG3_PCT','REB','AST','TOV','STL','BLK']:
            out[f'{col}_LAST5'] = 112.0 if col in ['PTS','OPP_PTS'] else (100.0 if col=='PACE' else 0.46)
            out[f'{col}_LAST10'] = out[f'{col}_LAST5']
            out[f'{col}_SEASON'] = out[f'{col}_LAST5']
        out['REST'] = 2; out['REST_REAL'] = 99; out['B2B'] = 0
        return out
    out = {}
    BASE_COLS = ['PTS','OPP_PTS','PACE','FG_PCT','FG3_PCT','REB','AST','TOV','STL','BLK']
    for col in BASE_COLS:
        out[f'{col}_LAST5'] = df[col].ewm(span=5, adjust=False).mean().iloc[-1]
        out[f'{col}_LAST10'] = df[col].ewm(span=10, adjust=False).mean().iloc[-1]
        out[f'{col}_SEASON'] = df[col].rolling(20, min_periods=1).mean().iloc[-1]
    last_date = df['GAME_DATE'].iloc[-1]
    rest_real = (pd.Timestamp.now().normalize() - last_date).days
    rest = max(1, min(rest_real, 3))
    out['REST'] = rest; out['REST_REAL'] = rest_real; out['B2B'] = 1 if rest == 1 else 0
    out['LAST_DATE'] = last_date
    return out

# ===== INJURIES - CELL 3 V3 - USE ATHLETE.TEAM, NOT GROUP NAME =====
INJURY_CACHE = {}
INJURY_CACHE_TIME = 0
CACHE_TTL = 3600

def load_injuries_real(force_refresh=False):
    global INJURY_CACHE, INJURY_CACHE_TIME
    if INJURY_CACHE and not force_refresh and (time.time() - INJURY_CACHE_TIME) < CACHE_TTL:
        return INJURY_CACHE
    INJURY_CACHE = {}
    try:
        data = requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries", timeout=15).json()
        for team_entry in data.get('injuries', []):
            for inj in team_entry.get('injuries', []):
                ath = inj.get('athlete', {})
                name = ath.get('displayName', 'Unknown')
                status = inj.get('status', 'Out')
                # KEY FIX: athlete's own team - 2026-proof (Kawhi = TOR, Ingram = LAC)
                abbr = ath.get('team', {}).get('abbreviation', '')
                if not abbr:
                    continue
                if abbr not in INJURY_CACHE:
                    INJURY_CACHE[abbr] = []
                INJURY_CACHE[abbr].append({'name': name, 'status': status})
        INJURY_CACHE_TIME = time.time()
    except Exception as e:
        st.warning(f"Injury fetch fail: {e}")
    return INJURY_CACHE

def get_injuries_live(team_abbr):
    cache = load_injuries_real()
    players = cache.get(team_abbr, [])
    if not players:
        return "Healthy", 0, 0.0
    out_count = 0; adj = 0.0; parts = []
    for p in players:
        name = p['name']; status = p['status']; sl = status.lower()
        if 'out' in sl and 'doubt' not in sl:
            out_count += 1
            if name in STAR_PLAYERS:
                adj += STAR_PLAYERS[name]; parts.append(f"{name} (Out ⭐ {STAR_PLAYERS[name]:+.1f})")
            else:
                adj += -1.0; parts.append(f"{name} (Out)")
        elif 'day-to-day' in sl or 'questionable' in sl or 'doubtful' in sl or 'doubt' in sl:
            adj += -0.5; parts.append(f"{name} ({status} ⭐)" if name in STAR_PLAYERS else f"{name} ({status})")
        else:
            parts.append(f"{name} ({status})")
    adj = max(adj, -8.0)
    if not parts:
        return "Healthy", 0, 0.0
    return ", ".join(parts), out_count, adj

# ===== GET GAMES FOR NEXT 24H =====
ESPN_TO_NBA = {'GS':'GSW','WSH':'WAS','NO':'NOP','NY':'NYK','SA':'SAS','UTAH':'UTA','PHX':'PHX'}
us_now = datetime.now(pytz.timezone('US/Eastern'))
today_us = us_now.strftime('%Y-%m-%d')
tomorrow_us = (us_now + timedelta(days=1)).strftime('%Y-%m-%d')
st.info(f"USA Now: {us_now.strftime('%Y-%m-%d %H:%M')} | Lagos: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

games_today = []
seen_ids = set()
for game_date in [today_us, tomorrow_us]:
    try:
        data = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={game_date.replace('-','')}", timeout=20).json()
    except:
        continue
    for ev in data.get('events', []):
        if ev.get('id') in seen_ids:
            continue
        seen_ids.add(ev.get('id'))
        status = ev.get('status', {}).get('type', {})
        if status.get('state') == 'post': continue
        if 'Final' in status.get('description',''): continue
        comps = ev.get('competitions', [{}])[0].get('competitors', [])
        home = next((c for c in comps if c.get('homeAway')=='home'), {})
        away = next((c for c in comps if c.get('homeAway')=='away'), {})
        h = ESPN_TO_NBA.get(home.get('team',{}).get('abbreviation','???'), home.get('team',{}).get('abbreviation','???'))
        a = ESPN_TO_NBA.get(away.get('team',{}).get('abbreviation','???'), away.get('team',{}).get('abbreviation','???'))
        games_today.append({'home':h,'away':a,'status':status.get('description','Scheduled')})

st.subheader(f"Next 24h: {len(games_today)} games")
if len(games_today) == 0:
    st.warning("No games for next 24h. Check later.")
    st.stop()

# ===== STEP 1: SHOW ALL GAMES + ASK LINE =====
lines = {}
for i, g in enumerate(games_today):
    # Use AWAY @ HOME like Colab - consistent
    display = f"{g['away']} @ {g['home']}"
    st.markdown(f"### {i+1}. {display}")
    st.caption(f"Status: {g['status']}")
    line = st.number_input(
        f"Bet MAIN LINE for {display}",
        min_value=180.0, max_value=260.0, value=226.5, step=0.5,
        key=f"line_{i}_{display}"
    )
    lines[display] = line
    st.divider()

# ===== STEP 2: PREDICT BUTTON =====
if st.button("🔮 PREDICT ALL GAMES", type="primary", use_container_width=True):
    st.subheader("Results")
    for g in games_today:
        home_abbr, away_abbr = g['home'], g['away']
        display = f"{away_abbr} @ {home_abbr}"
        line = lines[display]

        home_inj, home_out, home_adj = get_injuries_live(home_abbr)
        away_inj, away_out, away_adj = get_injuries_live(away_abbr)
        hf = get_team_live_features(home_abbr, history)
        af = get_team_live_features(away_abbr, history)

        # Build features EXACTLY like training - use feature_cols order, don't hardcode
        # Base dict - must contain every col in feature_cols, else fill with 0
        feat_dict = {}
        # Map Colab Cell 4 logic: HOME_XXX from hf, AWAY_XXX from af
        for col in ['PTS_LAST5','OPP_PTS_LAST5','PACE_LAST5','FG_PCT_LAST5','FG3_PCT_LAST5','REB_LAST5','AST_LAST5','TOV_LAST5','STL_LAST5','BLK_LAST5',
                    'PTS_LAST10','OPP_PTS_LAST10','PACE_LAST10','FG_PCT_LAST10','FG3_PCT_LAST10','REB_LAST10','AST_LAST10','TOV_LAST10','STL_LAST10','BLK_LAST10',
                    'PTS_SEASON','OPP_PTS_SEASON','PACE_SEASON','FG_PCT_SEASON','FG3_PCT_SEASON','REB_SEASON','AST_SEASON','TOV_SEASON','STL_SEASON','BLK_SEASON']:
            feat_dict[f'HOME_{col}'] = hf.get(col, 112.0)
            feat_dict[f'AWAY_{col}'] = af.get(col, 112.0)
        feat_dict['HOME_REST'] = hf['REST']; feat_dict['AWAY_REST'] = af['REST']
        feat_dict['HOME_B2B'] = hf['B2B']; feat_dict['AWAY_B2B'] = af['B2B']
        feat_dict['EXPECTED_TOTAL'] = hf['PTS_LAST5'] + af['PTS_LAST5']
        feat_dict['PACE_AVG'] = (hf['PACE_LAST5'] + af['PACE_LAST5'])/2
        feat_dict['DEF_AVG'] = (hf['OPP_PTS_LAST5'] + af['OPP_PTS_LAST5'])/2
        # Fill any missing feature_cols with 0
        for c in feature_cols:
            if c not in feat_dict:
                feat_dict[c] = 0.0
        X = pd.DataFrame([feat_dict])[feature_cols]

        # Total prediction
        if model_total is not None:
            base_pred = float(model_total.predict(X)[0])
        else:
            base_pred = feat_dict['EXPECTED_TOTAL']
        pred_total = base_pred + home_adj + away_adj
        # Home/Away split for winner check - if models exist
        if model_home is not None and model_away is not None:
            pred_home = float(model_home.predict(X)[0]) + home_adj
            pred_away = float(model_away.predict(X)[0]) + away_adj
        else:
            # Fallback: split total 50/50 with home advantage
            pred_home = pred_total/2 + 1.5; pred_away = pred_total/2 - 1.5

        # Winner model
        winner_text = ""; winner_agree = True
        if model_winner is not None:
            try:
                proba = model_winner.predict_proba(X)[0]
                # model_winner classes: [0=away win, 1=home win] - check training
                # If classes are [0,1], proba[1] = home win prob
                home_win_prob = float(proba[1]) if len(proba)>1 else 0.5
                winner = home_abbr if home_win_prob >= 0.5 else away_abbr
                winner_prob = home_win_prob if home_win_prob>=0.5 else 1-home_win_prob
                # Free check from total model
                free_winner = home_abbr if pred_home > pred_away else away_abbr
                winner_agree = (winner == free_winner)
                winner_text = f" | WINNER: {winner} {winner_prob*100:.0f}% {'✅' if winner_agree else '⚠️ DISAGREE'}"
            except Exception as e:
                winner_text = ""

        edge = pred_total - line
        pick = "OVER" if edge > 0 else "UNDER"
        if abs(edge) >= 7:
            badge = "✅ TOTAL STRONG BET - 1-2% bankroll"; color = "green"
        elif abs(edge) >= 4:
            badge = "⚠️ TOTAL SMALL EDGE - Skip or small"; color = "orange"
        else:
            badge = "❌ TOTAL NO BET - SKIP"; color = "red"

        with st.container():
            st.markdown(f"**{display}**")
            st.write(f"Pred: **{home_abbr} {pred_home:.1f} - {away_abbr} {pred_away:.1f} = Total {pred_total:.1f}** (Base {base_pred:.1f} + Adj {home_adj:+.1f}/{away_adj:+.1f}){winner_text}")
            st.write(f"Model: **{pred_total:.1f}** | Line: **{line}** | Edge: **{edge:+.1f}** | Pick: **{pick}**")
            st.write(f"Inj: HOME {home_inj} (OUT {home_out}) | AWAY {away_inj} (OUT {away_out})")
            st.write(f"Last5: HOME {hf['PTS_LAST5']:.1f} | AWAY {af['PTS_LAST5']:.1f} | Rest: {hf['REST']} ({hf['REST_REAL']}d) / {af['REST']} ({af['REST_REAL']}d)")
            st.markdown(f":{color}[{badge}]")
            st.divider()