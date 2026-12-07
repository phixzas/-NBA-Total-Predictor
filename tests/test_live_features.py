import unittest
from unittest.mock import Mock, patch

import pandas as pd
import requests

import prediction_service


class LiveFeatureTests(unittest.TestCase):
    def setUp(self):
        prediction_service._INJURY_CACHE = None
        prediction_service._INJURY_CACHE_TIME = 0

    def tearDown(self):
        prediction_service._INJURY_CACHE = None
        prediction_service._INJURY_CACHE_TIME = 0

    def make_history(self, last_game_date):
        return pd.DataFrame([{
            'TEAM_ABBREVIATION': 'IND',
            'GAME_DATE': pd.Timestamp(last_game_date),
            'PTS': 110,
            'OPP_PTS': 108,
            'PACE': 99,
            'FG_PCT': 0.46,
            'FG3_PCT': 0.36,
            'REB': 42,
            'AST': 25,
            'TOV': 13,
            'STL': 7,
            'BLK': 5,
        }])

    def test_rest_uses_scheduled_game_date_and_training_cap(self):
        features = prediction_service.get_team_live_features(
            'IND',
            self.make_history('2026-12-02'),
            game_date='2026-12-07',
        )

        self.assertEqual(features['REST_REAL'], 5)
        self.assertEqual(features['REST'], 4)
        self.assertEqual(features['B2B'], 0)

    def test_back_to_back_is_measured_to_scheduled_game_date(self):
        features = prediction_service.get_team_live_features(
            'IND',
            self.make_history('2026-12-06'),
            game_date='2026-12-07',
        )

        self.assertEqual(features['REST_REAL'], 1)
        self.assertEqual(features['REST'], 1)
        self.assertEqual(features['B2B'], 1)

    @patch(
        'prediction_service.requests.get',
        side_effect=requests.Timeout('ESPN timeout'),
    )
    def test_injury_feed_failure_is_not_reported_as_healthy(self, get):
        report, out_count, adjustment = prediction_service.get_injuries_live('IND')

        self.assertEqual(report, 'ESPN injury report unavailable')
        self.assertEqual(out_count, 0)
        self.assertEqual(adjustment, 0.0)
        get.assert_called_once()

    @patch('prediction_service.requests.get')
    def test_espn_team_alias_is_normalized_for_injury_lookup(self, get):
        response = Mock()
        response.json.return_value = {
            'injuries': [{
                'injuries': [{
                    'athlete': {
                        'displayName': 'Tobias Harris',
                        'team': {'abbreviation': 'SA'},
                    },
                    'status': 'Out',
                }],
            }],
        }
        get.return_value = response

        report, out_count, adjustment = prediction_service.get_injuries_live('SAS')

        self.assertIn('Tobias Harris (Out)', report)
        self.assertEqual(out_count, 1)
        self.assertEqual(adjustment, -1.0)


if __name__ == '__main__':
    unittest.main()
