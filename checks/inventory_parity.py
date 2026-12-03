"""Validate uploaded inventory paths against actual CLI discovery; no TIFF pixels read."""
import csv
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_analysis import (
    BiofilmInputError, MASK_NAME, _canonical_substrate, _channel_tile_name,
    discover_raw_samples, load_experiment_1_3_1_metadata,
    EXPERIMENT_1_3_1_REP3_SKIPPED_ACQUISITIONS,
)


def validate():
    metadata = load_experiment_1_3_1_metadata()
    summaries = {}
    with tempfile.TemporaryDirectory() as temporary:
        for number in (1, 2, 3, 7):
            label = f'Activity_1.3_rep{number}'
            folder = ROOT / 'ai' / ('activity_replicate_comparison_rep2_rep3' if number in (2, 3)
                                    else 'activity_replicate_comparison')
            rows = list(csv.DictReader((folder / f'{label}_files.tsv').open(), delimiter='\t'))
            paths = [row['relative_path'] for row in rows]
            assert len(paths) == len(set(paths)), f'{label}: duplicate inventory paths'
            base = (Path(temporary) / label).resolve()
            masks = []
            directories = set()
            for row in rows:
                relative = Path(row['relative_path'])
                assert not relative.is_absolute() and '..' not in relative.parts
                assert row['filename'] == relative.name
                # Original rep1/rep7 script used the filename as parent for root files.
                expected_parent = relative.name if number in (1, 7) and len(relative.parts) == 1 else str(relative.parent)
                assert row['parent_directory'] == expected_parent
                assert int(row['bytes']) >= 0, f'{label}: zero byte file {relative}'
                file = base / relative
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()  # Empty placeholders prove naming/discovery only.
                directories.update(str(p) for p in relative.parents if str(p) != '.')
                if not relative.name.startswith('._') and (match := MASK_NAME.match(relative.name)):
                    masks.append((relative, match))
            listed_dirs = set((folder / f'{label}_directories.txt').read_text().splitlines())
            assert directories <= listed_dirs
            for directory in listed_dirs:
                (base / directory).mkdir(parents=True, exist_ok=True)
            # Independently reproduce byte and file totals grouped by top-level path.
            totals = {}
            for row in rows:
                key = row['relative_path'].split('/')[0]
                count, size = totals.get(key, (0, 0))
                totals[key] = (count + 1, size + int(row['bytes']))
            saved = {r[0]: (int(r[1]), int(r[2])) for r in
                     csv.reader((folder / f'{label}_top_level.tsv').open(), delimiter='\t')}
            assert totals == saved
            required_sizes = {row['relative_path'].lower(): int(row['bytes']) for row in rows}
            missing = {}
            mask_keys = set()
            for relative, match in masks:
                assert required_sizes[str(relative).lower()] > 0
                substrate = _canonical_substrate(match['substrate'])
                key = (f'rep{number}', match['sample_id'], substrate)
                assert key not in mask_keys
                mask_keys.add(key)
                index = {p.name.lower() for p in (base / relative.parent).iterdir() if p.is_file()}
                absent = [name for channel in ('w4SD RFP', 'w3SD GFP', 'w2SD DAPI')
                          for site in range(1, 9)
                          if (name := _channel_tile_name(f'{match["sample_id"]}_{substrate}_1', channel, site)) not in index]
                for channel in ('w4SD RFP', 'w3SD GFP', 'w2SD DAPI'):
                    for site in range(1, 9):
                        name = _channel_tile_name(f'{match["sample_id"]}_{substrate}_1', channel, site)
                        if name in index:
                            assert required_sizes[str(relative.parent / name).lower()] > 0
                if absent:
                    missing[str(relative)] = absent
            if number != 7:
                expected = {key for key in metadata if key[0] == f'rep{number}'}
                assert mask_keys == expected, f'{label}: metadata/mask mismatch'
            exclusions = EXPERIMENT_1_3_1_REP3_SKIPPED_ACQUISITIONS if number == 3 else ()
            records = discover_raw_samples(base, replicate=f'rep{number}',
                                          metadata=metadata if number != 7 else None,
                                          excluded_acquisition_names=exclusions)
            if number == 3:
                assert len(missing) == 1
                assert len(next(iter(missing.values()))) == 11
                conflict_mask = Path(next(iter(missing)))
                prefix = '02.09.22_11AM_Chito5_2'
                series2 = [str(conflict_mask.parent / _channel_tile_name(prefix, channel, site)).lower()
                           for channel in ('w4SD RFP', 'w3SD GFP', 'w2SD DAPI') for site in range(1, 9)]
                assert all(required_sizes.get(path, 0) > 0 for path in series2)
                assert not any(p.lower().startswith(str(conflict_mask.parent).lower() + '/')
                               and '_2_w1sd_bf_stitched_mask.' in p.lower() for p in paths)
                try:
                    discover_raw_samples(base, replicate='rep3', metadata=metadata)
                except BiofilmInputError as error:
                    without_skip_error = str(error).replace(str(base), label)
                else:
                    raise AssertionError('Expected incomplete series-1 failure without historical skip')
            else:
                assert not missing
                without_skip_error = None
            summaries[label] = dict(files=len(rows), bytes=sum(int(r['bytes']) for r in rows),
                top_level=list(sorted(totals)), directories=len(listed_dirs), masks=len(masks),
                discovered=len(records), sampling_included=sum(r.include_without_outlier for r, *_ in records) if number != 7 else None,
                mask_parent_depths=dict(Counter(len(p.parent.parts) for p, _ in masks)),
                missing_tiles=missing, without_skip_error=without_skip_error,
                retained_pickles=sum(p.lower().endswith('.pkl') for p in paths))
    return summaries


if __name__ == '__main__':
    print(json.dumps(validate(), indent=2))
