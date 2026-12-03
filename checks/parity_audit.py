"""Independent source-oracle checks. Execute only selected historical AST nodes."""
import ast
import copy
import io as streams
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import tifffile
from skimage import filters, restoration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import experiment_analysis as cli


def source_nodes(name, first, last, namespace):
    tree = ast.parse((ROOT / name).read_text())
    nodes = [node for node in tree.body if first <= node.lineno <= last
             and isinstance(node, (ast.Assign, ast.For, ast.FunctionDef))]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), name, 'exec'), namespace)


class SourceOracleAudit(unittest.TestCase):
    def test_raw_transforms_against_original_functions(self):
        ns = dict(np=np, copy=copy, filters=filters, restoration=restoration)
        source_nodes('RawImageProcessing.py', 91, 283, ns)
        rng = np.random.default_rng(25)
        for dtype in (np.uint8, np.uint16):
            image = rng.integers(0, 200, (9, 17)).astype(dtype)
            for threshold in (32, 48, 128):
                original = ns['normalize'](ns['filter'](image, threshold))
                actual = cli._normalize(cli._filter(image, minimum_threshold=threshold))
                np.testing.assert_array_equal(actual, original)
                np.testing.assert_array_equal(ns['sharping'](original, .01),
                    np.where(actual > int(actual.max() * .01), actual.max(), 0).astype(np.uint16))
        tiles = [rng.integers(0, 200, (2, 4, 240), dtype=np.uint16) for _ in range(8)]
        expected = ns['max_z'](ns['simple_stitch_z'](tiles))
        actual = np.max(np.asarray([cli._simple_stitch([t[z] for t in tiles],
                             horizontal_margin=233, vertical_margin=0) for z in range(2)]), axis=0)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(ns['remove_background'](expected, 7),
                                      actual - restoration.rolling_ball(actual, radius=7))

    def test_all_saved_tables_against_original_nodes(self):
        rng = np.random.default_rng(42)
        rgb = rng.integers(0, 4, (2, 140, 3), dtype=np.uint16)
        rgb[:, :8] = 0  # exercise undefined densities and delta NaNs
        mask = rng.integers(0, 2, (2, 140), dtype=np.int16)
        mask[:, :8] = 1  # zero habitat and signal exercise 0/0 ratios
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask_path, rgb_path = root / 'mask.tif', root / 'rgb.pkl'
            tifffile.imwrite(mask_path, mask)
            rgb_path.write_bytes(pickle.dumps(rgb))
            record = cli.SampleRecord('rep1', 'fixture', 'Nag', 37, mask_path, rgb_path, True)
            for sampling in (False, True):
                name = 'PostAnalysis_spatial_sampling.py' if sampling else 'PostAnalysis_with_outlier.py'
                ns = dict(np=np, pd=pd, pickle=pickle, work_dir='', result_dir='', analysis_dir='',
                          pixel_area=.015625, pixel_size=.125, slide_win=3, trials=3,
                          rep1_samples=[['fixture', 'Nag', 37]], rep2_samples=[], rep3_samples=[],
                          io=SimpleNamespace(imread=lambda _: mask.copy()),
                          open=lambda *args: streams.BytesIO(pickle.dumps(rgb)))
                source_nodes(name, 54, 63, ns)
                with np.errstate(invalid='ignore', divide='ignore'):
                    source_nodes(name, 168 if sampling else 155, 206 if sampling else 190, ns)
                    names = cli.SUBSTRATE_NAMES if sampling else cli.SUBSTRATE_NAMES_WITH_OUTLIERS
                    den, vol = cli.temporal_tables([record], pixel_area=.015625, substrate_names=names,
                        sample_column_in_density=sampling, sample_column_in_volume=sampling)
                    pd.testing.assert_frame_equal(den, ns['pop_den_df'])
                    pd.testing.assert_frame_equal(vol, ns['pop_vol_df'])
                    # Preserve source loops but omit side-effect expression statements (writes/mkdir).
                    if sampling:
                        with patch.object(np.random, 'choice', side_effect=np.random.default_rng(17).choice):
                            source_nodes(name, 253, 319, ns)
                        actual = cli.random_spatial_table([record], pixel_area=.015625, pixel_size=.125,
                            window_size=3, trials=3, seed=17, substrate_names=names)
                        expected = [ns['pop_vol_1d_df'], ns['pop_den_1d_df']]
                    else:
                        source_nodes(name, 364, 436, ns)
                        actual = cli.full_spatial_tables([record], pixel_area=.015625, pixel_size=.125,
                            window_size=3, substrate_names=names)
                        expected = [ns[k] for k in ('pop_vol_1d_df','pop_den_1d_df',
                                   'delta_pop_vol_1d_df','delta_pop_den_1d_df')]
                    for a, b in zip(actual, expected):
                        pd.testing.assert_frame_equal(a, b)

    def test_unsigned_mask_source_conflict_is_explicit(self):
        # This documents a scientific ambiguity; it does not bless wrapped habitat areas.
        for dtype, wrapped in ((np.uint8, 255), (np.uint16, 65535)):
            mask = np.array([0, 1], dtype=dtype)
            self.assertEqual(np.abs(mask - 1).tolist(), [wrapped, 0])
            self.assertEqual(np.abs(1 - mask).tolist(), [1, 0])

    def test_metadata_order_and_integer_times_match_source(self):
        ns = {}
        source_nodes('PostAnalysis_with_outlier.py', 83, 149, ns)
        expected = [(f'rep{i}', sample, carbon) for i in range(1, 4)
                    for sample, carbon, time in ns[f'rep{i}_samples']]
        metadata = cli.load_experiment_1_3_1_metadata()
        self.assertEqual(list(metadata), expected)
        self.assertTrue(all(isinstance(time, int) for time, included in metadata.values()))

    def test_cli_validation_and_unseeded_run_record(self):
        import argparse
        import json
        import run_experiment_1_3_1 as runner
        with self.assertRaises(argparse.ArgumentTypeError):
            runner.parse_seed('-1')
        for size in ('nan', 'inf', '-1'):
            with patch.object(sys, 'argv', ['runner', '--data-dir', 'absent', '--pixel-size', size]):
                with self.assertRaises(SystemExit):
                    runner.main()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(cli.BiofilmInputError):
                cli.validate_output_location(root / 'results', root)
            cli.write_run_manifest(root, experiment='1.3.1', parameters={'seed': None}, status='running')
            self.assertIsNone(json.loads((root / 'run_manifest.json').read_text())['parameters']['seed'])

    def test_preflight_rejects_late_dimension_error_without_outputs(self):
        from test_runner_workflows import _write_synthetic_sample
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for sample in ('a', 'b'):
                _write_synthetic_sample(root / 'input' / f'{sample}_Chitin', sample, 'Chitin')
            tifffile.imwrite(root / 'input/b_Chitin/b_Chitin_1_w2SD_DAPI_s8.tif',
                             np.zeros((2, 2, 420), dtype=np.uint16))
            with self.assertRaises(cli.BiofilmInputError):
                cli.process_raw_experiment(root / 'input', root / 'output', replicate='rep7')
            self.assertFalse((root / 'output').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
