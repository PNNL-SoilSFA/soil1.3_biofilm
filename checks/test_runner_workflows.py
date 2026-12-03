#!/usr/bin/env python3
"""End-to-end runner checks using temporary files in the two published layouts.

Run with ``uv run python checks/test_runner_workflows.py``.  The synthetic
TIFFs are created in a temporary directory and deleted after every test.
"""

from __future__ import annotations

import os
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import tifffile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_experiment_1_3_1  # noqa: E402
import run_experiment_1_3_2  # noqa: E402
import experiment_analysis  # noqa: E402
from experiment_analysis import (  # noqa: E402
    BiofilmInputError,
    discover_experiment_1_3_1_replicates,
    discover_experiment_1_3_2_replicate,
    resolve_reviewer_output_directory,
)


TILE_WIDTH = 416
STITCHED_WIDTH = 4 * TILE_WIDTH - 3 * 233


def _write_synthetic_sample(directory: Path, sample_id: str, substrate: str) -> None:
    """Write one mask and all 24 source tiles using the published file names."""
    directory.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        directory / f"{sample_id}_{substrate}_1_w1SD_BF_stitched_mask.tif",
        np.zeros((4, STITCHED_WIDTH), dtype=np.uint8),
    )
    pixel_ramp = np.arange(TILE_WIDTH, dtype=np.uint16)
    for channel_index, channel in enumerate(("w4SD RFP", "w3SD GFP", "w2SD DAPI"), start=1):
        for tile_index in range(1, 9):
            tile = np.empty((2, 2, TILE_WIDTH), dtype=np.uint16)
            tile[0] = pixel_ramp + channel_index * 50 + tile_index
            tile[1] = pixel_ramp[::-1] + channel_index * 50 + tile_index
            tifffile.imwrite(directory / f"{sample_id}_{substrate}_1_{channel.replace(' ', '_')}_s{tile_index}.tif", tile)


class RunnerWorkflowTests(unittest.TestCase):
    def test_seed_is_optional_and_default_outputs_have_distinct_run_directories(self) -> None:
        with patch.object(sys, "argv", ["biofilm-experiment-1.3.1", "--data-dir", "download"]):
            self.assertIsNone(run_experiment_1_3_1.parse_args().seed)
        with patch.object(sys, "argv", ["biofilm-experiment-1.3.1", "--data-dir", "download", "--seed", "17"]):
            self.assertEqual(run_experiment_1_3_1.parse_args().seed, 17)
        with patch.object(sys, "argv", ["biofilm-experiment-1.3.1", "--data-dir", "download", "--seed", "none"]):
            self.assertIsNone(run_experiment_1_3_1.parse_args().seed)

        with tempfile.TemporaryDirectory() as temporary_directory:
            previous_directory = Path.cwd()
            try:
                os.chdir(temporary_directory)
                first = resolve_reviewer_output_directory(None, experiment="experiment_1.3.1", run_id="review-a")
                first.mkdir(parents=True)
                second = resolve_reviewer_output_directory(None, experiment="experiment_1.3.1", run_id="review-a")
                self.assertEqual(first.name, "review-a")
                self.assertEqual(second.name, "review-a-2")
                self.assertNotEqual(
                    resolve_reviewer_output_directory(None, experiment="experiment_1.3.1", run_id=None), first
                )
                with self.assertRaisesRegex(BiofilmInputError, "cannot be combined"):
                    resolve_reviewer_output_directory(Path("chosen-output"), experiment="experiment_1.3.1", run_id="review-a")
            finally:
                os.chdir(previous_directory)

    def test_experiment_1_3_1_runner_processes_the_substrate_first_convention(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            data_directory = temporary / "download"
            samples = [
                ("rep1", "11.22.21_17", "Chitin", 90, True),
                ("rep1", "11.19.21_20", "Chitin", 22, False),
                ("rep1", "11.21.21_15", "Nag", 66, True),
                ("rep2", "12.16.21_5PM", "Chitin", 66, True),
                ("rep3", "02.10.22_5PM", "Chitin", 66, True),
            ]
            metadata = {
                (replicate, sample_id, substrate): (time_hours, include_without_outlier)
                for replicate, sample_id, substrate, time_hours, include_without_outlier in samples
            }
            for replicate, sample_id, substrate, _, _ in samples:
                _write_synthetic_sample(
                    data_directory / f"Activity_1.3_{replicate}" / substrate / sample_id,
                    sample_id,
                    substrate,
                )
            output_directory = temporary / "outputs-1.3.1"
            with (
                patch.object(
                    sys,
                    "argv",
                    ["biofilm-experiment-1.3.1", "--data-dir", str(data_directory), "--output-dir", str(output_directory), "--seed", "17"],
                ),
                patch.object(experiment_analysis, "load_experiment_1_3_1_metadata", return_value=metadata),
            ):
                self.assertEqual(run_experiment_1_3_1.main(), 0)

            manifest = json.loads((output_directory / "run_manifest.json").read_text())
            self.assertEqual(manifest["parameters"]["seed"], 17)
            self.assertEqual(manifest["status"], "complete")
            for replicate_number, sample_id, substrate, _, _ in samples:
                replicate = replicate_number.removeprefix("rep")
                self.assertTrue(
                    (output_directory / "processed" / f"rep{replicate}" / f"{sample_id}_{substrate}_1_combined_processed.pkl").is_file()
                )
            without_output = output_directory / "PostAnalysis_spatial_sampling"
            with_output = output_directory / "PostAnalysis_with_outlier"
            self.assertTrue((without_output / "pop_volumes_wo_outliers.pkl").is_file())
            self.assertTrue((with_output / "pop_volumes.pkl").is_file())
            without_volumes = pd.read_pickle(without_output / "pop_volumes_wo_outliers.pkl")
            without_densities = pd.read_pickle(without_output / "pop_densities_wo_outliers.pkl")
            with_volumes = pd.read_pickle(with_output / "pop_volumes.pkl")
            with_densities = pd.read_pickle(with_output / "pop_densities.pkl")
            self.assertEqual(len(without_volumes), 4)
            self.assertEqual(len(without_densities), 4)
            self.assertEqual(len(with_volumes), 5)
            self.assertEqual(with_volumes["Time"].tolist(), [90, 22, 66, 66, 66])
            self.assertEqual(len(with_densities), 5)
            self.assertIn("Sample", without_volumes.columns)
            self.assertIn("Sample", without_densities.columns)
            self.assertNotIn("Sample", with_volumes.columns)
            self.assertNotIn("Sample", with_densities.columns)
            self.assertIn("N-acetylglucosamine", set(without_volumes["Growth Substrate"]))
            self.assertIn("NAG", set(with_volumes["Growth Substrate"]))
            self.assertNotIn(22, set(without_volumes["Time"]))
            random_windows = pd.read_pickle(
                without_output / "spatial" / "pop_vol_1d_df_480_wo_outliers.pkl"
            )
            self.assertEqual(len(random_windows), 400)  # 4 included samples × 100 trials × one valid position
            self.assertIn("Relative Volume", random_windows.columns)
            self.assertIn("Rhodococcus/ Volume", random_windows.columns)
            self.assertIn("Total / Volume", random_windows.columns)
            full_spatial = pd.read_pickle(with_output / "spatial" / "pop_vol_1d_df_500.pkl")
            full_delta = pd.read_pickle(with_output / "spatial" / "delta_pop_vol_1d_df_500.pkl")
            self.assertIn("Relative Volume", full_spatial.columns)
            self.assertIn("Total", full_spatial.columns)
            self.assertIn("Step", full_delta.columns)
            self.assertNotIn("delta", full_delta.columns)
            self.assertFalse(list(data_directory.rglob("*.pkl")))

    def test_experiment_1_3_2_runner_processes_the_acquisition_first_convention(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            data_directory = temporary / "download"
            replicate_directory = data_directory / "Activity_1.3_rep7"
            sample_id = "10.19.22_11AM_TP8"
            _write_synthetic_sample(replicate_directory / f"{sample_id}_Chitin", sample_id, "Chitin")
            root_output_directory = temporary / "outputs-1.3.2-root"
            with patch.object(
                sys,
                "argv",
                ["biofilm-experiment-1.3.2", "--data-dir", str(data_directory), "--output-dir", str(root_output_directory)],
            ):
                self.assertEqual(run_experiment_1_3_2.main(), 0)

            base = f"{sample_id}_Chitin_1_w4SD_RFP"
            tile = replicate_directory / f"{sample_id}_Chitin" / f"{base}_s1.tif"
            tifffile.imwrite(tile, np.full((2, 2, TILE_WIDTH), 1234, dtype=np.uint16))
            direct_output_directory = temporary / "outputs-1.3.2-direct"
            with patch.object(
                sys,
                "argv",
                ["biofilm-experiment-1.3.2", "--data-dir", str(replicate_directory), "--output-dir", str(direct_output_directory)],
            ):
                self.assertEqual(run_experiment_1_3_2.main(), 0)

            mosaic = Path("stitched") / f"{base}_stitched.TIF"
            self.assertNotEqual(tifffile.imread(root_output_directory / mosaic)[0, 0], 1234)
            self.assertEqual(tifffile.imread(direct_output_directory / mosaic)[0, 0], 1234)
            combined = root_output_directory / f"{sample_id}_Chitin_1_combined_processed.pkl"
            self.assertTrue(combined.is_file())
            self.assertTrue((direct_output_directory / combined.name).is_file())
            with combined.open("rb") as handle:
                self.assertEqual(pickle.load(handle).shape, (4, STITCHED_WIDTH, 3))
            self.assertEqual(discover_experiment_1_3_2_replicate(data_directory), replicate_directory.resolve())
            self.assertEqual(discover_experiment_1_3_2_replicate(replicate_directory), replicate_directory.resolve())
            self.assertFalse(list(data_directory.rglob("*.pkl")))

    def test_experiment_1_3_2_runner_processes_centralized_masks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            download = temporary / "download"
            replicate = download / "Activity_1.3_rep7"
            masks = replicate / "Activity_1.3_rep7_masks"
            masks.mkdir(parents=True)
            samples = ("10.14.22_3PM_TP5", "10.19.22_9AM_TP8", "10.22.22_10AM_TP9")
            for sample_id in samples:
                acquisition = replicate / f"{sample_id}_Nag"
                _write_synthetic_sample(acquisition, sample_id, "Nag")
                mask = acquisition / f"{sample_id}_Nag_1_w1SD_BF_stitched_mask.tif"
                mask.rename(masks / mask.name)
            original_files = {path.relative_to(download): path.read_bytes() for path in download.rglob("*") if path.is_file()}
            for label, input_root in (("root", download), ("direct", replicate)):
                output = temporary / f"outputs-centralized-{label}"
                with patch.object(sys, "argv", ["biofilm-experiment-1.3.2", "--data-dir", str(input_root), "--output-dir", str(output)]):
                    self.assertEqual(run_experiment_1_3_2.main(), 0)
                self.assertEqual(len(list(output.glob("*_combined_processed.pkl"))), 3)
                for sample_id in samples:
                    base = f"{sample_id}_Nag_1"
                    for channel in ("w4SD_RFP", "w3SD_GFP", "w2SD_DAPI"):
                        for directory, suffix in (("stitched", "stitched"), ("masks", "masked")):
                            product = output / directory / f"{base}_{channel}_{suffix}.TIF"
                            self.assertEqual(tifffile.imread(product).shape, (4, STITCHED_WIDTH))
                    self.assertTrue((output / f"{base}_preview.png").is_file())
                    with (output / f"{base}_combined_processed.pkl").open("rb") as handle:
                        self.assertEqual(pickle.load(handle).shape, (4, STITCHED_WIDTH, 3))
            self.assertEqual(original_files, {path.relative_to(download): path.read_bytes() for path in download.rglob("*") if path.is_file()})

    def test_mixed_download_roots_are_rejected_before_processing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "Activity_1.3_rep7").mkdir()
            for replicate in range(1, 4):
                (root / f"Activity_1.3_rep{replicate}").mkdir()
            with self.assertRaisesRegex(BiofilmInputError, "must not mix layouts"):
                discover_experiment_1_3_1_replicates(root)
            with self.assertRaisesRegex(BiofilmInputError, "must not mix layouts"):
                discover_experiment_1_3_2_replicate(root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
