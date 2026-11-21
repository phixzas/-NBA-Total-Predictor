import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from prediction_service import load_artifacts, predict_game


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


@app.post('/api/predict')
def predict(request: PredictionRequest):
    home_team = request.home_team.strip().upper()
    away_team = request.away_team.strip().upper()
    if home_team not in NBA_TEAMS or away_team not in NBA_TEAMS:
        raise HTTPException(status_code=422, detail='Use valid NBA team abbreviations, such as BOS or NYK.')
    if home_team == away_team:
        raise HTTPException(status_code=422, detail='Home and away teams must be different.')
    try:
        return predict_game(home_team, away_team, request.line)
    except Exception as error:
        raise HTTPException(status_code=502, detail=f'Prediction failed: {error}') from error
