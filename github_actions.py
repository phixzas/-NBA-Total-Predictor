import time
import uuid

import requests


GITHUB_REPOSITORY = 'phixzas/-NBA-Total-Predictor'
WORKFLOW_FILE = 'daily-model-retraining.yml'
EVENT_TYPE = 'retrain-nba-model'
BRANCH = 'main'
API_URL = 'https://api.github.com'
POLL_INTERVAL_SECONDS = 1
POLL_TIMEOUT_SECONDS = 20


def dispatch_retraining(token):
    if not token:
        raise ValueError('GITHUB_TOKEN is not configured.')

    request_id = str(uuid.uuid4())
    headers = {
        'Accept': 'application/vnd.github+json',
        'Authorization': f'Bearer {token}',
        'X-GitHub-Api-Version': '2022-11-28',
    }
    repository_url = f'{API_URL}/repos/{GITHUB_REPOSITORY}'
    response = requests.post(
        f'{repository_url}/dispatches',
        headers=headers,
        json={
            'event_type': EVENT_TYPE,
            'client_payload': {'request_id': request_id},
        },
        timeout=15,
    )
    response.raise_for_status()

    workflow_url = (
        f'https://github.com/{GITHUB_REPOSITORY}/actions/workflows/'
        f'{WORKFLOW_FILE}'
    )
    runs_url = (
        f'{repository_url}/actions/workflows/{WORKFLOW_FILE}/runs'
        f'?event=repository_dispatch&branch={BRANCH}&per_page=10'
    )
    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        try:
            runs_response = requests.get(
                runs_url,
                headers=headers,
                timeout=10,
            )
            runs_response.raise_for_status()
            workflow_runs = runs_response.json().get('workflow_runs', [])
        except (requests.RequestException, ValueError):
            return workflow_url

        for run in workflow_runs:
            if request_id in (run.get('display_title') or ''):
                return run.get('html_url', workflow_url)
        time.sleep(POLL_INTERVAL_SECONDS)

    return workflow_url
