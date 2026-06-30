from pathlib import Path
import sys
import tempfile
import unittest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from features import FEATURE_COLUMNS, load_dataset
from generate_synthetic_logs import make_logs


class FeatureTests(unittest.TestCase):
    def test_generated_data_has_expected_columns(self):
        frame = make_logs(100, seed=7)
        for column in FEATURE_COLUMNS + ["is_anomaly"]:
            self.assertIn(column, frame.columns)
        self.assertGreater(frame["is_anomaly"].sum(), 0)

    def test_load_dataset_returns_features_and_target(self):
        frame = make_logs(50, seed=9)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "logs.csv"
            frame.to_csv(path, index=False)
            x, y = load_dataset(path)
        self.assertEqual(list(x.columns), FEATURE_COLUMNS)
        self.assertEqual(len(x), len(y))


if __name__ == "__main__":
    unittest.main()
