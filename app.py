import hmac
import os
import time
from datetime import datetime, timedelta

import pytz
import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from prediction_service import ESPN_TO_NBA, load_artifacts, predict_game
from training_service import retrain_models


def get_setting(name):
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets.get(name, "")
    except StreamlitSecretNotFoundError:
        return ""


st.set_page_config(page_title="NBA Total Predictor", layout="centered")
st.title("🏀 NBA Total Predictor")
st.caption("Model asks for Bet MAIN LINE - Type it, Model will predict")

retrain_ui_token = get_setting("RETRAIN_UI_TOKEN")
st.subheader("Admin: Model retraining")
if not retrain_ui_token:
    st.info("Retraining is disabled. Configure RETRAIN_UI_TOKEN in the app settings to enable it.")
entered_retrain_token = st.text_input(
    "Admin key",
    type="password",
    help="Only the app administrator should enter this key.",
)
can_retrain = bool(retrain_ui_token) and hmac.compare_digest(
    entered_retrain_token,
    retrain_ui_token,
)
if st.button("Retrain models now", use_container_width=True):
    if not retrain_ui_token:
        st.error(
            "Retraining is disabled. Configure RETRAIN_UI_TOKEN in the app settings."
        )
        st.stop()
    if not can_retrain:
        st.error(
            "The admin key does not match RETRAIN_UI_TOKEN configured for this app. "
            "Check the Streamlit app settings and make sure you are not entering "
            "the separate API token."
        )
        st.stop()

    with st.status("Starting local model retraining...", expanded=True) as progress:
        try:
            training_result = retrain_models(
                progress_callback=lambda message: progress.update(label=message)
            )
            load_artifacts.cache_clear()
        except Exception as error:
            progress.update(label="Local model retraining failed", state="error")
            st.error(f"Local model retraining failed: {error}")
            st.stop()
        progress.update(label="Local model retraining completed", state="complete")

    st.success(
        f"Local model retrained with {training_result['training_games']} games "
        f"through {training_result['history_through']}."
    )
    api_url = get_setting("RETRAIN_API_URL").rstrip("/")
    api_token = get_setting("RETRAIN_API_TOKEN")
    if not api_url or not api_token:
        st.error(
            "The API model was not retrained. Configure RETRAIN_API_URL and "
            "RETRAIN_API_TOKEN in the Streamlit service environment."
        )
    else:
        try:
            response = requests.post(
                f"{api_url}/api/retrain",
                headers={"X-Retrain-Token": api_token},
                timeout=120,
            )
            response.raise_for_status()
            status = response.json()
            with st.spinner("Waiting for the prediction API model to finish retraining..."):
                deadline = time.monotonic() + 600
                while status.get("status") == "running" and time.monotonic() < deadline:
                    time.sleep(3)
                    response = requests.get(
                        f"{api_url}/api/retrain/status",
                        headers={"X-Retrain-Token": api_token},
                        timeout=15,
                    )
                    response.raise_for_status()
                    status = response.json()
            if status.get("status") == "completed":
                st.success(
                    "Prediction API model retrained through "
                    f"{status['result']['history_through']}."
                )
            elif status.get("status") == "failed":
                st.error(f"Prediction API retraining failed: {status.get('error')}")
            else:
                st.error(
                    "Prediction API retraining is still running. "
                    "Check again before triggering another retrain."
                )
        except (requests.RequestException, ValueError, KeyError) as error:
            st.error(f"Could not complete API retraining: {error}")

st.divider()


try:
    models, feature_cols, history = load_artifacts()
except Exception as error:
    st.error(f"Could not load the model or NBA history files: {error}")
    st.stop()
st.caption(f"Models loaded: {list(models.keys())} | Features: {len(feature_cols)} | History max: {history['GAME_DATE'].max().date()}")

# ===== GET GAMES FOR NEXT 24H =====
us_now = datetime.now(pytz.timezone('US/Eastern'))
today_us = us_now.strftime('%Y-%m-%d')
tomorrow_us = (us_now + timedelta(days=1)).strftime('%Y-%m-%d')
st.info(f"USA Now: {us_now.strftime('%Y-%m-%d %H:%M')} | Lagos: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

games_today = []
seen_ids = set()
for game_date in [today_us, tomorrow_us]:
    try:
        response = requests.get(
            f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={game_date.replace('-', '')}",
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get('events', []), list):
            raise ValueError("ESPN returned an invalid scoreboard response.")
    except (requests.RequestException, ValueError) as error:
        st.warning(f"Could not load games for {game_date}: {error}")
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
        games_today.append({
            'home': h,
            'away': a,
            'status': status.get('description', 'Scheduled'),
            'game_date': game_date,
        })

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
    st.caption(
        "Injuries come from the official NBA report, not model retraining. "
        "Teams that have not submitted a report are marked as such."
    )
    injury_report_caption_shown = False
    for g in games_today:
        home_abbr, away_abbr = g['home'], g['away']
        display = f"{away_abbr} @ {home_abbr}"
        line = lines[display]

        try:
            result = predict_game(
                home_abbr,
                away_abbr,
                line,
                game_date=g['game_date'],
            )
        except Exception as error:
            st.error(f"Could not predict {display}: {error}")
            continue
        if not injury_report_caption_shown:
            updated_at = result['injuries']['updated_at']
            if updated_at:
                st.caption(f"Official NBA injury report updated: {updated_at}")
            injury_report_caption_shown = True
        pred_home = result['predicted_home']
        pred_away = result['predicted_away']
        pred_total = result['predicted_total']
        edge = result['edge']
        pick = result['pick']
        home_inj = result['injuries']['home']['report']
        home_out = result['injuries']['home']['out_count']
        away_inj = result['injuries']['away']['report']
        away_out = result['injuries']['away']['out_count']
        home_injury_display = (
            home_inj
            if any(
                marker in home_inj.lower()
                for marker in ('unavailable', 'not yet submitted')
            )
            else f"{home_inj} (OUT {home_out})"
        )
        away_injury_display = (
            away_inj
            if any(
                marker in away_inj.lower()
                for marker in ('unavailable', 'not yet submitted')
            )
            else f"{away_inj} (OUT {away_out})"
        )
        hf_last5 = result['recent_points']['home']
        af_last5 = result['recent_points']['away']
        home_rest = result['rest']['home']
        away_rest = result['rest']['away']
        home_rest_text = (
            f"last game {home_rest['last_game_date']}; "
            f"gap {home_rest['game_gap']}d; {home_rest['actual_days']} off; "
            f"model input {home_rest['days']}"
            if home_rest['last_game_date']
            else 'last game date unavailable'
        )
        away_rest_text = (
            f"last game {away_rest['last_game_date']}; "
            f"gap {away_rest['game_gap']}d; {away_rest['actual_days']} off; "
            f"model input {away_rest['days']}"
            if away_rest['last_game_date']
            else 'last game date unavailable'
        )
        winner_text = ''
        if result['winner'] is not None:
            agreement = '✅' if result['winner_agrees'] else '⚠️ DISAGREE'
            winner_text = (
                f" | WINNER: {result['winner']} "
                f"{result['winner_probability'] * 100:.0f}% {agreement}"
            )
        if abs(edge) >= 7:
            badge = "✅ TOTAL STRONG BET - 1-2% bankroll"; color = "green"
        elif abs(edge) >= 4:
            badge = "⚠️ TOTAL SMALL EDGE - Skip or small"; color = "orange"
        else:
            badge = "❌ TOTAL NO BET - SKIP"; color = "red"

        with st.container():
            st.markdown(f"**{display}**")
            st.write(f"Pred: **{home_abbr} {pred_home:.1f} - {away_abbr} {pred_away:.1f} = Total {pred_total:.1f}** (Base {result['base_prediction']:.1f} + Adj {result['home_adjustment']:+.1f}/{result['away_adjustment']:+.1f}){winner_text}")
            st.write(f"Model: **{pred_total:.1f}** | Line: **{line}** | Edge: **{edge:+.1f}** | Pick: **{pick}**")
            st.write(
                f"Inj: HOME {home_injury_display} | "
                f"AWAY {away_injury_display}"
            )
            st.write(
                f"Last5: HOME {hf_last5:.1f} | AWAY {af_last5:.1f} | "
                f"Rest: HOME {home_rest_text} | AWAY {away_rest_text}"
            )
            st.markdown(f":{color}[{badge}]")
            st.divider()