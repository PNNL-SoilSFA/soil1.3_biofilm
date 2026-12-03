"""Regression checks for the two published raw-data directory layouts."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType


def _install_analysis_import_stubs() -> None:
    """Keep path-discovery checks independent of the image-processing stack."""
    numpy = ModuleType("numpy")
    setattr(numpy, "ndarray", object)
    pandas = ModuleType("pandas")
    setattr(pandas, "DataFrame", object)
    skimage = ModuleType("skimage")
    setattr(skimage, "filters", ModuleType("skimage.filters"))
    setattr(skimage, "io", ModuleType("skimage.io"))
    setattr(skimage, "restoration", ModuleType("skimage.restoration"))
    sys.modules.setdefault("numpy", numpy)
    sys.modules.setdefault("pandas", pandas)
    sys.modules.setdefault("skimage", skimage)
    sys.modules.setdefault("skimage.filters", skimage.filters)
    sys.modules.setdefault("skimage.io", skimage.io)
    sys.modules.setdefault("skimage.restoration", skimage.restoration)
    sys.modules.setdefault("tifffile", ModuleType("tifffile"))


_install_analysis_import_stubs()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_analysis import (
    BiofilmInputError,
    discover_experiment_1_3_1_replicates,
    discover_experiment_1_3_2_replicate,
    discover_raw_samples,
)


def _write_sample(directory: Path, sample_id: str, substrate: str, *, mask_case: str) -> None:
    directory.mkdir(parents=True)
    base = f"{sample_id}_{substrate}_1"
    (directory / f"{base}_w1SD_BF_stitched_{mask_case}.tif").touch()
    for channel in ("w4SD RFP", "w3SD GFP", "w2SD DAPI"):
        for index in range(1, 9):
            (directory / f"{base}_{channel.replace(' ', '_')}_s{index}.TIF").touch()


def _write_central_sample(replicate: Path, *, suffix: str = "_1_w1SD_BF_stitched_mask.tif") -> tuple[Path, Path]:
    acquisition = replicate / "10.14.22_3PM_TP5_Nag"
    _write_sample(acquisition, "10.14.22_3PM_TP5", "Nag", mask_case="mask")
    mask_directory = replicate / "Activity_1.3_rep7_masks"
    mask_directory.mkdir()
    mask = mask_directory / f"10.14.22_3PM_TP5_Nag{suffix}"
    (acquisition / "10.14.22_3PM_TP5_Nag_1_w1SD_BF_stitched_mask.tif").rename(mask)
    return acquisition, mask


class LayoutDiscoveryTest(unittest.TestCase):
    def test_experiment_1_3_2_acquisition_first_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            replicate = root / "Activity_1.3_rep7"
            _write_sample(replicate / "10.11.22_10PM_TP1_Chito5", "10.11.22_10PM_TP1", "Chito5", mask_case="mask")
            self.assertEqual(discover_experiment_1_3_2_replicate(root), replicate.resolve())
            self.assertEqual(discover_experiment_1_3_2_replicate(replicate), replicate.resolve())
            records = discover_raw_samples(replicate, replicate="rep7")
            self.assertEqual([(record.sample_id, record.substrate) for record, *_ in records], [("10.11.22_10PM_TP1", "Chito5")])

    def test_rep7_centralized_masks_and_filename_variants(self) -> None:
        for suffix in ("_1_w1SD_BF_stitched_mask.tif", "_1_W1SD_BF_STITCHED_MASK.TIF"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                replicate = root / "Activity_1.3_rep7"
                acquisition, mask = _write_central_sample(replicate, suffix=suffix)
                # Match folders case-insensitively and ignore resource-fork files.
                acquisition = acquisition.rename(acquisition.with_name(acquisition.name.upper()))
                (mask.parent / f"._{mask.name}").touch()
                for input_root in (root, replicate):
                    raw = discover_experiment_1_3_2_replicate(input_root)
                    records = discover_raw_samples(raw, replicate="rep7")
                    self.assertEqual(len(records), 1)
                    record, *channels = records[0]
                    self.assertEqual(record.mask_file, mask)
                    self.assertEqual((record.sample_id, record.substrate), ("10.14.22_3PM_TP5", "Nag"))
                    self.assertEqual([len(tiles) for tiles in channels], [8, 8, 8])
                    self.assertTrue(all(tile.parent == acquisition for tiles in channels for tile in tiles))

    def test_rep7_rejects_incomplete_or_ambiguous_centralized_inputs(self) -> None:
        cases = {
            "missing_mask": "No BF stitched mask.*10.22.22_10am_tp9_nag",
            "orphan_mask": "Centralized mask has no matching acquisition",
            "missing_series": "No BF stitched masks",
            "misspelled": "No BF stitched masks",
            "inline_duplicate": "Duplicate mask",
            "missing_tile": "Missing w4SD RFP tile",
            "ambiguous_acquisition": "Ambiguous rep7 acquisition",
        }
        for case, error in cases.items():
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temporary:
                replicate = Path(temporary) / "Activity_1.3_rep7"
                acquisition, mask = _write_central_sample(replicate)
                if case == "missing_mask":
                    _write_sample(replicate / "10.22.22_10AM_TP9_Nag", "10.22.22_10AM_TP9", "Nag", mask_case="mask")
                    (replicate / "10.22.22_10AM_TP9_Nag" / "10.22.22_10AM_TP9_Nag_1_w1SD_BF_stitched_mask.tif").unlink()
                elif case == "orphan_mask":
                    mask.rename(mask.with_name(mask.name.replace("TP5", "TP99")))
                elif case == "missing_series":
                    mask.rename(mask.with_name(mask.name.replace("_1_w1SD", "_w1SD")))
                elif case == "misspelled":
                    mask.rename(mask.with_name(mask.name.replace("stitched", "stictched")))
                elif case == "inline_duplicate":
                    (acquisition / mask.name).touch()
                elif case == "missing_tile":
                    (acquisition / "10.14.22_3PM_TP5_Nag_1_w4SD_RFP_s1.TIF").unlink()
                else:
                    alternate = acquisition.with_name(acquisition.name.upper())
                    if alternate.exists():
                        self.skipTest("Case-only duplicate directories require a case-sensitive filesystem")
                    alternate.mkdir()
                with self.assertRaisesRegex(BiofilmInputError, error):
                    discover_raw_samples(replicate, replicate="rep7")

    def test_rep7_rejects_mixed_centralized_and_inline_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            replicate = Path(temporary) / "Activity_1.3_rep7"
            _write_central_sample(replicate)
            _write_sample(replicate / "10.22.22_10AM_TP9_Nag", "10.22.22_10AM_TP9", "Nag", mask_case="mask")
            with self.assertRaisesRegex(BiofilmInputError, "Mixed raw-data layouts"):
                discover_raw_samples(replicate, replicate="rep7")

    def test_experiment_1_3_1_substrate_first_layout_and_replicates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for index in range(1, 4):
                (root / f"Activity_1.3_rep{index}").mkdir()
            replicate = root / "Activity_1.3_rep1"
            _write_sample(replicate / "Chitin" / "11.18.21_23", "11.18.21_23", "Chitin", mask_case="MASK")
            # Resource-fork sidecars must not be mistaken for a second TIFF.
            (replicate / "Chitin" / "11.18.21_23" / "._11.18.21_23_Chitin_1_w1SD_BF_stitched_MASK.tif").touch()
            self.assertEqual(discover_experiment_1_3_1_replicates(root), [(root / f"Activity_1.3_rep{index}").resolve() for index in range(1, 4)])
            records = discover_raw_samples(replicate, replicate="rep1")
            self.assertEqual([(record.sample_id, record.substrate) for record, *_ in records], [("11.18.21_23", "Chitin")])

    def test_explicit_historical_skip_excludes_the_incomplete_rep3_acquisition(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            replicate = Path(temporary_directory) / "Activity_1.3_rep3"
            _write_sample(replicate / "Chitin" / "02.10.22_5PM", "02.10.22_5PM", "Chitin", mask_case="mask")
            # The published substrate-first layout uses a shortened directory
            # name, while the filename retains the acquisition and substrate.
            skipped = replicate / "Chito5" / "02.09.22_11"
            skipped.mkdir(parents=True)
            (skipped / "02.09.22_11AM_Chito5_1_w1SD_BF_stitched_mask.tif").touch()

            records = discover_raw_samples(
                replicate,
                replicate="rep3",
                excluded_acquisition_names={"02.09.22_11AM_Chito5"},
            )

            self.assertEqual([(record.sample_id, record.substrate) for record, *_ in records], [("02.10.22_5PM", "Chitin")])


if __name__ == "__main__":
    unittest.main()
