import hmac
import logging
import os
import threading
from datetime import date

import requests
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from prediction_service import load_artifacts, predict_game
from training_service import retrain_models


logger = logging.getLogger(__name__)
_retrain_lock = threading.Lock()
_retrain_status = {'status': 'idle'}

NBA_TEAMS = {
    'ATL', 'BOS', 'BKN', 'CHA', 'CHI', 'CLE', 'DAL', 'DEN', 'DET', 'GSW',
    'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NOP', 'NYK',
    'OKC', 'ORL', 'PHI', 'PHX', 'POR', 'SAC', 'SAS', 'TOR', 'UTA', 'WAS',
}

app = FastAPI(title='NBA Total Predictor API', version='1.0.0')
allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        'CORS_ORIGINS',
        'http://localhost:3000,http://localhost:5173',
    ).split(',')
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=['GET', 'POST'],
    allow_headers=['Content-Type', 'Authorization'],
)


class PredictionRequest(BaseModel):
    home_team: str = Field(min_length=3, max_length=3, examples=['BOS'])
    away_team: str = Field(min_length=3, max_length=3, examples=['NYK'])
    line: float = Field(ge=180, le=260, examples=[226.5])
    game_date: date | None = None


def require_formly_access(authorization: str | None, sport: str):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Sign in to access this model.")

    website_url = os.getenv("FORMLY_API_URL", "").rstrip("/")
    if not website_url:
        raise HTTPException(status_code=503, detail="Model access service is not configured.")

    try:
        response = requests.post(
            f"{website_url}/api/access/check",
            headers={"Authorization": authorization},
            json={"sport": sport},
            timeout=10,
        )
    except requests.RequestException as error:
        raise HTTPException(status_code=503, detail="Could not verify subscription access.") from error

    if response.status_code == 401:
        raise HTTPException(status_code=401, detail="Sign in again.")
    if not response.ok:
        raise HTTPException(status_code=503, detail="Could not verify subscription access.")
    try:
        access = response.json()
    except requests.exceptions.JSONDecodeError as error:
        raise HTTPException(status_code=503, detail="Could not verify subscription access.") from error
    if not isinstance(access, dict) or access.get("active") is not True:
        raise HTTPException(status_code=403, detail="An active NBA subscription is required.")


def require_retrain_access(retrain_token: str | None):
    expected_token = os.getenv('RETRAIN_API_TOKEN', '')
    if not expected_token:
        raise HTTPException(status_code=503, detail='Model retraining is not configured.')
    if not retrain_token or not hmac.compare_digest(retrain_token, expected_token):
        raise HTTPException(status_code=401, detail='Invalid retraining token.')


def _run_retraining():
    global _retrain_status
    try:
        result = retrain_models()
        load_artifacts.cache_clear()
        _retrain_status = {'status': 'completed', 'result': result}
    except Exception as error:
        logger.exception('Model retraining failed.')
        _retrain_status = {'status': 'failed', 'error': str(error)}
    finally:
        _retrain_lock.release()


@app.get('/api/health')
def health():
    try:
        models, feature_cols, history = load_artifacts()
    except Exception as error:
        raise HTTPException(status_code=503, detail=f'Model data could not be loaded: {error}') from error
    return {
        'status': 'ok',
        'models': list(models.keys()),
        'feature_count': len(feature_cols),
        'history_through': history['GAME_DATE'].max().date().isoformat(),
    }


@app.post('/api/retrain', status_code=202)
def start_retraining(x_retrain_token: str | None = Header(default=None)):
    global _retrain_status
    require_retrain_access(x_retrain_token)
    if not _retrain_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail='Model retraining is already running.')
    _retrain_status = {'status': 'running'}
    try:
        worker = threading.Thread(target=_run_retraining, daemon=True)
        worker.start()
    except RuntimeError as error:
        _retrain_status = {'status': 'failed', 'error': str(error)}
        _retrain_lock.release()
        raise HTTPException(status_code=500, detail='Could not start model retraining.') from error
    return _retrain_status


@app.get('/api/retrain/status')
def retraining_status(x_retrain_token: str | None = Header(default=None)):
    require_retrain_access(x_retrain_token)
    return dict(_retrain_status)


@app.get('/api/teams')
def teams(authorization: str | None = Header(default=None)):
    require_formly_access(authorization, 'NBA')
    return sorted(NBA_TEAMS)


@app.post('/api/predict')
def predict(request: PredictionRequest, authorization: str | None = Header(default=None)):
    require_formly_access(authorization, 'NBA')
    home_team = request.home_team.strip().upper()
    away_team = request.away_team.strip().upper()
    if home_team not in NBA_TEAMS or away_team not in NBA_TEAMS:
        raise HTTPException(status_code=422, detail='Use valid NBA team abbreviations, such as BOS or NYK.')
    if home_team == away_team:
        raise HTTPException(status_code=422, detail='Home and away teams must be different.')
    try:
        return predict_game(
            home_team,
            away_team,
            request.line,
            game_date=request.game_date,
        )
    except Exception as error:
        raise HTTPException(status_code=502, detail=f'Prediction failed: {error}') from error
