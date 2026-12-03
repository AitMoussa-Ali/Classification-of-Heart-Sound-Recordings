import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from Data_pre_processing.Data_pipeline import build_recording_bags, upload_data
from Data_pre_processing.Signal_treatement import split_signals_and_build


class UploadDataTests(unittest.TestCase):
    def test_both_splits_use_requested_window_settings(self):
        data = pd.DataFrame(
            [
                ["a0001", -1, 1, "training-a"],
                ["e0001", 1, 1, "training-e"],
            ],
            columns=["file", "class", "sure", "folder name"],
        )
        window_settings = []

        def fake_split_signals_and_build(data, segment_duration, overlap, normalisation):
            window_settings.append((segment_duration, overlap, normalisation))
            return data.assign(start_sample=0, signal=[np.zeros(1) for _ in range(len(data))])

        with (
            patch(
                "Data_pre_processing.Data_pipeline.split_train_test",
                return_value=(data.iloc[:1], data.iloc[1:]),
            ),
            patch(
                "Data_pre_processing.Data_pipeline.data_cleaning",
                return_value=([], data),
            ),
            patch(
                "Data_pre_processing.Data_pipeline.split_signals_and_build",
                side_effect=fake_split_signals_and_build,
            ),
        ):
            upload_data(segment_duration=3, overlap=1.5, normalisation="min-max")

        self.assertEqual(window_settings, [(3, 1.5, "min-max"), (3, 1.5, "min-max")])

    def test_min_max_uses_recording_range_before_windowing(self):
        records = pd.DataFrame({
            "folder name": ["training-b"], "file": ["recording"], "class": [1], "sure": [1],
        })
        signal = np.linspace(-2, 6, 4000)
        with (
            patch("Data_pre_processing.Signal_treatement.sf.read", return_value=(signal, 2000)),
            patch("Data_pre_processing.Signal_treatement.bandpass_filter", return_value=signal),
        ):
            segments = split_signals_and_build(records, segment_duration=1, overlap=0, normalisation="min-max")

        np.testing.assert_allclose(np.concatenate(segments["signal"]), np.linspace(0, 1, 4000))

    def test_bags_follow_annotation_order_with_reused_file_names(self):
        records = pd.DataFrame({
            "folder name": ["training-a", "training-b"], "file": ["same", "same"], "class": [-1, 1],
        })
        segments = records.assign(start_sample=0, signal=[np.zeros(2), np.ones(2)]).iloc[::-1]
        bags, labels = build_recording_bags(records, segments)

        np.testing.assert_array_equal(labels, [0, 1])
        np.testing.assert_array_equal(bags[0], [[0, 0]])
        np.testing.assert_array_equal(bags[1], [[1, 1]])

    def test_tail_window_is_full_for_unaligned_recording(self):
        records = pd.DataFrame({
            "folder name": ["training-b"], "file": ["recording"], "class": [1], "sure": [1],
        })
        with patch("Data_pre_processing.Signal_treatement.sf.read", return_value=(np.ones(16000), 2000)):
            segments = split_signals_and_build(records, segment_duration=3, overlap=1.5)

        self.assertEqual(segments["start_sample"].tolist(), [0, 3000, 6000, 9000, 10000])
        self.assertEqual(segments["valid_samples"].tolist(), [6000] * 5)

    def test_short_recording_produces_one_padded_window(self):
        records = pd.DataFrame({
            "folder name": ["training-b"], "file": ["recording"], "class": [1], "sure": [1],
        })
        signal = np.sin(np.arange(2000))
        with patch("Data_pre_processing.Signal_treatement.sf.read", return_value=(signal, 2000)):
            segments = split_signals_and_build(records, segment_duration=3, overlap=1.5)

        self.assertEqual(segments["valid_samples"].tolist(), [2000])
        np.testing.assert_array_equal(segments.iloc[0]["signal"][2000:], np.zeros(4000))


if __name__ == "__main__":
    unittest.main()
