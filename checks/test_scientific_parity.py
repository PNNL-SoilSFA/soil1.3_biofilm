#!/usr/bin/env python3
"""Contract tests for the historical-analysis and runner-analysis calculations.

Run with ``uv run python checks/test_scientific_parity.py``.  This module
deliberately reads, but never executes, the notebook-export scripts.
"""

from __future__ import annotations

import ast
import csv
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_analysis import (  # noqa: E402
    SampleRecord,
    _density,
    _normalize,
    _simple_stitch,
    _sliding_sum,
    full_spatial_tables,
    random_spatial_table,
    temporal_tables,
)


def _legacy_sample_lists(path: Path) -> dict[str, list[list[object]]]:
    """Read the literal replicate lists from a notebook export without running it."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    sample_lists: dict[str, list[list[object]]] = {}
    for statement in tree.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            continue
        target = statement.targets[0]
        if isinstance(target, ast.Name) and target.id in {"rep1_samples", "rep2_samples", "rep3_samples"}:
            sample_lists[target.id] = ast.literal_eval(statement.value)
    return sample_lists


class ScientificParityTests(unittest.TestCase):
    def test_metadata_is_a_lossless_transcription_of_the_post_analysis_lists(self) -> None:
        """The CSV preserves times and the sampling notebook's outlier exclusions."""
        with_outliers = _legacy_sample_lists(ROOT / "PostAnalysis_with_outlier.py")
        without_outliers = _legacy_sample_lists(ROOT / "PostAnalysis_spatial_sampling.py")
        with (ROOT / "experiment_1.3.1_metadata.csv").open(newline="", encoding="utf-8") as handle:
            metadata = list(csv.DictReader(handle))

        expected_with = {
            (f"rep{replicate}", sample_id, substrate): float(time_hours)
            for replicate in range(1, 4)
            for sample_id, substrate, time_hours in with_outliers[f"rep{replicate}_samples"]
        }
        expected_without = {
            (f"rep{replicate}", sample_id, substrate)
            for replicate in range(1, 4)
            for sample_id, substrate, _ in without_outliers[f"rep{replicate}_samples"]
        }
        observed = {
            (row["replicate"], row["sample_id"], row["substrate"]): (
                float(row["time_hours"]),
                row["include_without_outlier"].lower() == "true",
            )
            for row in metadata
        }

        self.assertEqual(set(observed), set(expected_with))
        self.assertEqual({key: value[0] for key, value in observed.items()}, expected_with)
        self.assertEqual({key for key, (_, include) in observed.items() if include}, expected_without)

    def test_raw_image_helpers_match_the_legacy_equations(self) -> None:
        """Check the legacy normalization and four-by-two stitch conventions."""
        image = np.array([[2, 8, 42], [10, 74, 106]], dtype=np.uint16)
        expected_normalized = np.asarray(
            (image - image.min()) / max(image.max() - image.min(), 32) * 65535,
            dtype=np.uint16,
        )
        np.testing.assert_array_equal(_normalize(image), expected_normalized)

        tiles = [np.full((2, 5), index, dtype=np.uint16) for index in range(8)]
        expected_stitched = np.vstack(
            (
                np.hstack([tile[:, :-1] if index < 3 else tile for index, tile in enumerate(tiles[:4])]),
                np.hstack([tile[:, :-1] if index < 3 else tile for index, tile in enumerate(tiles[4:])]),
            )
        )
        np.testing.assert_array_equal(
            _simple_stitch(tiles, horizontal_margin=1, vertical_margin=0), expected_stitched
        )

    def test_spatial_and_temporal_tables_match_legacy_volume_equations(self) -> None:
        """Exercise the shared temporal, full-spatial, and seeded-sampling formulas."""
        mask = np.zeros((2, 8), dtype=np.uint8)
        rgb = np.arange(48, dtype=np.uint16).reshape(2, 8, 3)
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            mask_file = temporary / "mask.tif"
            processed_file = temporary / "combined.pkl"
            tifffile.imwrite(mask_file, mask)
            with processed_file.open("wb") as handle:
                pickle.dump(rgb, handle)
            record = SampleRecord("rep1", "sample", "Chitin", 66, mask_file, processed_file, True)

            density, volume = temporal_tables([record], pixel_area=0.125**2)
            legacy_populations = rgb.sum(axis=(0, 1)) * 0.125**2
            self.assertEqual(volume.loc[0, "Volume"], mask.size * 0.125**2)
            np.testing.assert_allclose(volume.loc[0, ["Variovorax", "Sphingopyxis", "Rhodococcus"]], legacy_populations)
            np.testing.assert_allclose(
                density.loc[0, ["Variovorax", "Sphingopyxis", "Rhodococcus"]],
                legacy_populations / legacy_populations.sum(),
            )

            legacy_slides = np.asarray(
                [np.count_nonzero(rgb, axis=0)[index : index + 3].sum(axis=0) for index in range(5)]
            )
            np.testing.assert_array_equal(_sliding_sum(rgb, 3), legacy_slides)
            np.testing.assert_allclose(_density(legacy_slides), legacy_slides / legacy_slides.sum(axis=1, keepdims=True))

            full_volume, full_density, delta_volume, delta_density = full_spatial_tables(
                [record], pixel_area=0.125**2, pixel_size=0.125, window_size=3
            )
            self.assertEqual(len(full_volume), 5)
            self.assertEqual(len(full_density), 5)
            self.assertEqual(set(delta_volume["Step"]), {1})
            self.assertEqual(set(delta_density["Step"]), {1})
            self.assertIn("Relative Volume", full_volume.columns)
            self.assertIn("Total / Volume", full_volume.columns)
            self.assertIn("Relative Volume", full_density.columns)
            self.assertIn("Nutrient", delta_density.columns)
            self.assertNotIn("Growth Substrate", delta_density.columns)
            habitat_mask = (mask == 0).astype(np.uint8)
            legacy_mask_slides = np.asarray(
                [np.count_nonzero(habitat_mask, axis=0)[index : index + 3].sum() for index in range(5)]
            ) * 0.125**2
            expected_species_volumes = legacy_slides * 0.125**2
            np.testing.assert_allclose(full_volume.loc[:, ["Variovorax", "Sphingopyxis", "Rhodococcus"]], expected_species_volumes)
            np.testing.assert_allclose(full_volume["Volume"], legacy_mask_slides)
            np.testing.assert_allclose(full_volume["Total"], expected_species_volumes.sum(axis=1))
            np.testing.assert_allclose(full_volume["Relative Volume"], legacy_mask_slides / legacy_mask_slides.max())
            np.testing.assert_allclose(full_density["Relative Volume"], full_volume["Relative Volume"])
            np.testing.assert_allclose(
                delta_volume.loc[delta_volume["Step"] == 1, "Volume"],
                np.diff(legacy_mask_slides),
            )

            sampled_volume, sampled_density = random_spatial_table(
                [record], pixel_area=0.125**2, pixel_size=0.125, window_size=3, trials=2, seed=17
            )
            self.assertEqual(len(sampled_volume), 2)
            self.assertEqual(len(sampled_density), 2)
            self.assertEqual(sampled_volume["Trial"].tolist(), [0, 1])
            self.assertIn("Relative Volume", sampled_volume.columns)
            self.assertIn("Total", sampled_volume.columns)
            self.assertIn("Relative Volume", sampled_density.columns)


if __name__ == "__main__":
    unittest.main(verbosity=2)
