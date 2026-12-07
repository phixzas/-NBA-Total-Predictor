import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import github_actions
import prediction_service


class RetrainFlowTests(unittest.TestCase):
    @patch('github_actions.requests.get')
    @patch('github_actions.requests.post')
    def test_dispatch_returns_the_matching_workflow_run(self, post, get):
        post_response = Mock()
        post_response.ok = True
        post_response.raise_for_status.return_value = None
        post.return_value = post_response
        runs_response = Mock()
        runs_response.raise_for_status.return_value = None
        get.return_value = runs_response

        def workflow_runs():
            request_id = post.call_args.kwargs['json']['client_payload']['request_id']
            return {
                'workflow_runs': [{
                    'display_title': f'Retrain NBA models - {request_id}',
                    'html_url': 'https://github.com/example/run/123',
                }],
            }

        runs_response.json.side_effect = workflow_runs

        run_url = github_actions.dispatch_retraining('test-token')

        self.assertEqual(run_url, 'https://github.com/example/run/123')
        self.assertEqual(
            post.call_args.args[0],
            'https://api.github.com/repos/phixzas/-NBA-Total-Predictor/dispatches',
        )
        self.assertEqual(
            post.call_args.kwargs['json']['event_type'],
            'retrain-nba-model',
        )
        self.assertEqual(
            post.call_args.kwargs['headers']['Authorization'],
            'Bearer test-token',
        )

    @patch('github_actions.requests.post')
    def test_dispatch_error_includes_github_reason_and_permission_hint(self, post):
        response = Mock()
        response.ok = False
        response.status_code = 403
        response.json.return_value = {
            'message': 'Resource not accessible by personal access token'
        }
        response.headers = {
            'X-Accepted-GitHub-Permissions': 'contents=write'
        }
        post.return_value = response

        with self.assertRaisesRegex(
            ValueError,
            'Resource not accessible by personal access token.*'
            'required permissions: contents=write.*Contents: Read and write',
        ):
            github_actions.dispatch_retraining('test-token')

    def test_load_artifacts_reloads_when_deployed_files_change(self):
        prediction_service._load_artifacts.cache_clear()
        with tempfile.TemporaryDirectory() as directory:
            base_dir = Path(directory)
            (base_dir / 'nba_total_model.pkl').write_bytes(
                pickle.dumps({'total': 'old'})
            )
            (base_dir / 'feature_cols.pkl').write_bytes(
                pickle.dumps(['feature'])
            )
            (base_dir / 'nba_5years_history.csv').write_text(
                'GAME_DATE,TEAM_ABBREVIATION\n2026-01-01,BOS\n',
                encoding='utf-8',
            )

            with patch.object(prediction_service, 'BASE_DIR', base_dir):
                old_models, _, _ = prediction_service.load_artifacts()
                (base_dir / 'nba_total_model.pkl').write_bytes(
                    pickle.dumps({'total': 'new deployed model'})
                )

                new_models, _, _ = prediction_service.load_artifacts()

        self.assertEqual(old_models['total'], 'old')
        self.assertEqual(new_models['total'], 'new deployed model')
        prediction_service._load_artifacts.cache_clear()


if __name__ == '__main__':
    unittest.main()
