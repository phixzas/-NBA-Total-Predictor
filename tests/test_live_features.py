import unittest
from unittest.mock import patch

import pandas as pd
import requests

import prediction_service
import training_service


class LiveFeatureTests(unittest.TestCase):
    def setUp(self):
        prediction_service._INJURY_CACHE = None
        prediction_service._INJURY_CACHE_TIME = 0
        prediction_service._INJURY_REPORT_UPDATED_AT = None

    def tearDown(self):
        prediction_service._INJURY_CACHE = None
        prediction_service._INJURY_CACHE_TIME = 0
        prediction_service._INJURY_REPORT_UPDATED_AT = None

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

    def test_rest_uses_scheduled_game_date_and_uncapped_gap(self):
        features = prediction_service.get_team_live_features(
            'IND',
            self.make_history('2026-12-02'),
            game_date='2026-12-07',
        )

        self.assertEqual(features['REST_GAP'], 5)
        self.assertEqual(features['REST_REAL'], 4)
        self.assertEqual(features['REST'], 5)
        self.assertEqual(features['B2B'], 0)
        self.assertEqual(
            features['LAST_DATE'].date().isoformat(),
            '2026-12-02',
        )

    def test_training_features_keep_uncapped_rest_gap(self):
        games = []
        for game_id, game_date in [('one', '2026-12-01'), ('two', '2026-12-07')]:
            for team_id, team, matchup, points in (
                (1, 'AAA', 'AAA vs. BBB', 110),
                (2, 'BBB', 'BBB @ AAA', 100),
            ):
                games.append({
                    'GAME_ID': game_id,
                    'GAME_DATE': game_date,
                    'MATCHUP': matchup,
                    'TEAM_ID': team_id,
                    'TEAM_ABBREVIATION': team,
                    'PTS': points,
                    'FGA': 85,
                    'FTA': 20,
                    'OREB': 10,
                    'TOV': 12,
                    'FG_PCT': 0.46,
                    'FG3_PCT': 0.36,
                    'REB': 43,
                    'AST': 25,
                    'STL': 7,
                    'BLK': 5,
                })

        _, training_data = training_service._build_training_data(
            pd.DataFrame(games)
        )

        self.assertEqual(len(training_data), 1)
        self.assertEqual(training_data.iloc[0]['HOME_REST'], 6)
        self.assertEqual(training_data.iloc[0]['AWAY_REST'], 6)

    def test_back_to_back_is_measured_to_scheduled_game_date(self):
        features = prediction_service.get_team_live_features(
            'IND',
            self.make_history('2026-12-06'),
            game_date='2026-12-07',
        )

        self.assertEqual(features['REST_GAP'], 1)
        self.assertEqual(features['REST_REAL'], 0)
        self.assertEqual(features['REST'], 1)
        self.assertEqual(features['B2B'], 1)

    @patch(
        'prediction_service.requests.get',
        side_effect=requests.Timeout('official report timeout'),
    )
    def test_injury_feed_failure_is_not_reported_as_healthy(self, get):
        report, out_count, adjustment = prediction_service.get_injuries_live('IND')

        self.assertEqual(report, 'Official NBA injury report unavailable')
        self.assertEqual(out_count, 0)
        self.assertEqual(adjustment, 0.0)
        get.assert_called_once()

    def test_submitted_official_status_is_used_for_injury_adjustment(self):
        with patch.object(
            prediction_service,
            'load_injuries_real',
            return_value={
                'players': {
                    'MIA': [{
                        'name': 'Giannis Antetokounmpo',
                        'status': 'Questionable',
                        'reason': 'Injury/Illness - Left Toe Soreness',
                    }],
                },
                'team_status': {'MIA': 'submitted'},
            },
        ):
            report, out_count, adjustment = prediction_service.get_injuries_live(
                'MIA'
            )

        self.assertIn(
            'Giannis Antetokounmpo (Questionable - Left Toe Soreness',
            report,
        )
        self.assertEqual(out_count, 0)
        self.assertEqual(adjustment, -0.5)

    def test_official_report_parser_maps_teams_and_pending_submissions(self):
        fragments = [
            (265, 100, 'Miami'),
            (293, 100, 'Heat'),
            (426, 100, 'Antetokounmpo,'),
            (497, 100, 'Giannis'),
            (586, 100, 'Questionable'),
            (667, 100, 'Injury/Illness'),
            (727, 100, '-'),
            (745, 100, 'Left'),
            (762, 100, 'Toe'),
            (780, 100, 'Soreness'),
            (426, 122, 'Donaldson,'),
            (474, 122, 'Tre'),
            (586, 122, 'Out'),
            (667, 122, 'G'),
            (675, 122, 'League'),
            (265, 150, 'Boston'),
            (296, 150, 'Celtics'),
            (667, 150, 'NOT'),
            (687, 150, 'YET'),
            (704, 150, 'SUBMITTED'),
        ]

        class FakePage:
            def extract_text(self, visitor_text):
                for x, y, text in fragments:
                    visitor_text(
                        f'{text}\n',
                        None,
                        [1, 0, 0, 1, x, y],
                        None,
                        10,
                    )

        parsed = prediction_service._parse_official_injury_report_pages(
            [FakePage()]
        )

        self.assertEqual(parsed['team_status']['MIA'], 'submitted')
        self.assertEqual(parsed['team_status']['BOS'], 'not_submitted')
        self.assertEqual(
            parsed['players']['MIA'],
            [{
                'name': 'Giannis Antetokounmpo',
                'status': 'Questionable',
                'reason': 'Injury/Illness - Left Toe Soreness',
            }],
        )

    def test_unsubmitted_team_is_not_reported_as_healthy(self):
        with patch.object(
            prediction_service,
            'load_injuries_real',
            return_value={
                'players': {},
                'team_status': {'BOS': 'not_submitted'},
            },
        ):
            report, out_count, adjustment = prediction_service.get_injuries_live(
                'BOS'
            )

        self.assertEqual(report, 'Official NBA report not yet submitted')
        self.assertEqual(out_count, 0)
        self.assertEqual(adjustment, 0.0)


if __name__ == '__main__':
    unittest.main()
