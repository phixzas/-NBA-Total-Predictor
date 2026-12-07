# 🏀 NBA Total Predictor

An XGBoost machine-learning app that estimates total points for upcoming NBA games. Enter a bookmaker's points line to see the model's predicted total, the difference from that line, and a suggested over/under pick.

**Live app:** [NBA Total Predictor](https://rberemcqqkvtw3tnxfhcee.streamlit.app/)

## How It Works

1. **Upcoming games:** Retrieves NBA game listings from the ESPN Scoreboard API.
2. **Team form:** Builds features from recent team scoring, points allowed, pace, field-goal percentage, recent scoring averages, and the uncapped gap between game dates (minimum one day). The UI shows the last game date, actual date gap, full days off, and model input separately.
3. **Injuries:** Reads the latest official NBA injury-report PDF (refreshed every 15 minutes), including the reported injury reason. Teams that have not submitted a report are shown as pending, not healthy. G League assignments are excluded. Injury statuses are separate from model training; Out and Questionable statuses use the app's adjustment heuristic.
4. **Prediction:** Adds the home and away injury adjustments to the model's prediction.
5. **Edge:** Calculates `Predicted Total - Bookmaker Points Line`.

### Pick thresholds

| Absolute edge | App label |
| --- | --- |
| 4 points or more | ✅ Strong bet |
| 2 points or more, but less than 4 | ⚠️ Small edge |
| Less than 2 points | ❌ No bet |

**Example:** A predicted total of 217.2 against a points line of 225.5 gives an edge of -8.3, which the app labels as a strong UNDER.

## Data and Model

- **Training data:** NBA seasons 2021–22 through 2025–26, collected with `nba_api` and the NBA Stats `LeagueGameFinder`.
- **Live data:** ESPN Scoreboard and Injuries APIs.
- **Model:** XGBoost regressor with 800 estimators, maximum depth 5, learning rate 0.03, and subsample 0.8.
- **Evaluation split:** The notebook uses an 85/15 sequential train/test split.
- **Features:** Recent home and away scoring, points allowed, pace, field-goal percentage, 20-game scoring averages, expected total, average pace, average points allowed, rest days, and back-to-back indicators.

## How to Use

1. Open the live app.
2. Find an upcoming game and check your bookmaker's **total points line** (for example, `225.5`).
3. Enter that points line for the game. Decimal odds (such as `1.90`) are not the points line.
4. Click **PREDICT ALL GAMES**.
5. Review the predicted total, edge, pick, and injury report.

## Run Locally

Clone the repository and install its dependencies:

```powershell
git clone https://github.com/phixzas/-NBA-Total-Predictor.git nba-total-predictor
Set-Location nba-total-predictor
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

The app's **Model retraining** button starts a GitHub Actions workflow; it
never trains on the Streamlit or API service filesystem. The button is public:
any visitor can start a retraining run. To enable it, set a fine-grained
personal access token as `GITHUB_TOKEN`. On Streamlit Community Cloud, add it
under the app's **Settings → Secrets**:

```toml
GITHUB_TOKEN = "github_pat_your_fine_grained_token"
```

For Render, set `GITHUB_TOKEN` as an environment variable on the Streamlit
service. Keep the token private and restrict it to this repository. It needs
**Contents: Read and write** permission to dispatch the repository event, and
**Actions: Read** permission so the app can link directly to the created
workflow run. Actions write permission is not required by the app.

The workflow must exist on the repository's default branch and be named
`.github/workflows/daily-model-retraining.yml`. In GitHub, enable Actions and
allow repository workflows to have **read and write** access to repository
contents; the workflow uses that permission to commit updated model files.
If branch protection is enabled, allow the Actions bot to push to `main`.

Click **Retrain models now** and follow the linked workflow run in the
repository's **Actions** tab. A successful run commits
`nba_total_model.pkl`, `feature_cols.pkl`, and `nba_5years_history.csv` to
`main`; if none changed, the workflow succeeds without creating an empty
commit. Ensure the Streamlit app deploys from `main` and redeploys on pushes
(or redeploy it after the workflow commit). The Render services in `render.yaml`
are configured to deploy on each commit, so the new artifacts are picked up
after deployment. The app also detects changed artifact files rather than
retaining stale in-process copies.

## FastAPI

Run the prediction API for the FORMLY website:

```powershell
python -m uvicorn api:app --reload
```

- Interactive API docs: `http://127.0.0.1:8000/docs`
- Health check: `GET http://127.0.0.1:8000/api/health`
- Team list: `GET http://127.0.0.1:8000/api/teams`
- Prediction: `POST http://127.0.0.1:8000/api/predict`

Example request body:

```json
{
  "home_team": "BOS",
  "away_team": "NYK",
  "line": 226.5
}
```

The prediction response includes predicted team and total points, the line edge and pick, recent form, rest, and injury information. The API verifies bearer tokens and active NBA subscriptions through the FORMLY website before serving team lists or predictions. Set `FORMLY_API_URL` to the website URL before starting Uvicorn and send the website-issued token in the `Authorization: Bearer <token>` header.

For browser-based web apps, set `CORS_ORIGINS` to a comma-separated list of allowed origins before starting Uvicorn. The default allows local development on ports 3000 and 5173.

## Deploy on Render

The root `render.yaml` defines separate web services for the Streamlit app and FastAPI. Create a Render Blueprint from this repository to deploy both. For the API service, set `FORMLY_API_URL` to the FORMLY website URL and `CORS_ORIGINS` to the allowed frontend origins (comma-separated if there is more than one).

### Automatic daily retraining

The GitHub Actions workflow retrains the models every day at **5:00 PM
Africa/Lagos time** (16:00 UTC). It fetches the latest completed NBA games,
updates `nba_total_model.pkl`, `feature_cols.pkl`, and
`nba_5years_history.csv`, and commits those files to the repository only when
they change. GitHub's scheduled workflows can start a little after their
scheduled time. The same workflow also accepts the `retrain-nba-model`
repository-dispatch event used by the Streamlit button.

To enable it, ensure GitHub Actions is enabled for the repository and that
repository **Settings → Actions → General → Workflow permissions** allows
read/write access. The workflow must be on the default branch, and branch
protection must allow its Actions bot to push artifact commits. Both Render
services should be connected to this repository with automatic deploys
enabled; the Blueprint configures deployment on each commit. A successful
artifact commit then triggers both services to deploy the same updated model
and history. You can also run the workflow manually from GitHub's **Actions**
tab. Check that tab for training failures; a failed fetch or training run does
not commit artifacts.

Each committed model update adds to the repository's history. On Render, model
artifacts are otherwise stored on ephemeral, service-specific filesystems, so
the GitHub commit is what preserves and distributes each successful update.

### Configure the self-hosted Actions runner

The NBA Stats endpoint is reachable from the Windows development machine but
times out from GitHub-hosted runners. The retraining workflow therefore targets
a **self-hosted Windows x64 runner**. Training still runs as a GitHub Actions
job, but it uses the runner machine's network connection. The runner must be
online whenever a scheduled or manually dispatched job starts; otherwise the
job waits for a runner.

1. Push the workflow change to `main`.
2. In GitHub, open **Settings → Actions → Runners → New self-hosted runner**,
   select **Windows x64**, then follow the generated setup instructions on the
   Windows machine that can reach `stats.nba.com`.
3. Keep the runner process running. For a persistent Windows service, follow
   GitHub's instructions to install and start the runner service.
4. Confirm the repository's **Actions → Runners** page shows it as **Idle**,
   then click **Retrain models now**.

Do not share or commit the runner registration token. The retrain button is
public, so any visitor can trigger a job on this machine and consume its
resources. Restrict access to the app if that is not acceptable.

On macOS or Linux, activate the virtual environment with:

```bash
source .venv/bin/activate
```

## Project Structure

```text
.
├── app.py
├── api.py
├── prediction_service.py
├── NBA.ipynb
├── nba_total_model.pkl
├── feature_cols.pkl
├── nba_5years_history.csv
├── requirements.txt
├── README.md
└── LICENSE
```

## Built With

- Python
- Streamlit
- pandas
- scikit-learn
- XGBoost
- NBA Stats API (`nba_api`)
- ESPN APIs

## Disclaimer

This project is for educational and research purposes. Predictions are estimates, not guarantees of outcomes. If you choose to bet, do so responsibly and never wager more than you can afford to lose.

## License

See [LICENSE](LICENSE).