# Historical-to-runner workflow parity

## Claim and boundary

The runners implement selected historical raw and table calculations. **Complete
parity is not established.** The independent 2026-10-13 audit found a
mask-dtype-dependent temporal volume discrepancy, the unresolved rep3
raw-skip/post-analysis-inclusion conflict, different random streams, and
omitted historical figures/statistics. It also fixed analysis row ordering,
Time dtype, seed recording, preflight checks and wheel metadata packaging.

Use the [fresh parity matrix and acceptance plans](parity_audit_2026-10-13.md)
and [complete active write-site inventory](historical_product_inventory.md)
as the current claim boundary. The mapping below describes implemented
calculations, not proof of equality to retained experimental outputs.
Experiment 1.3.2 remains raw-only.

## Evidence available as of 2026-10-15

The earlier rep1/rep7 inventories and newer rep2/rep3 inventories have the
same evidence boundary: they record paths, filenames, directories and byte
sizes. **None of the four inventories establishes TIFF dimensions, z-plane
counts, mask dtype or pixel values.** Those properties have not been measured
from the experimental TIFFs in this audit. This is an evidence gap for all
four replicates, not an indication that only rep2/rep3 source images are missing.

| Replicate | Recorded layout | Mask identities | Complete required filename sets after historical skip | TIFF headers and pixels examined in this audit? |
| --- | --- | ---: | ---: | --- |
| rep1 | Substrate-first | 18 | 18 | No |
| rep2 | Substrate-first | 18 | 18 | No |
| rep3 | Substrate-first | 18 | 17 | No |
| rep7 | Acquisition-first | 30 | 30 | No |

The 54 short-term mask identities match the metadata. The CLI therefore has
53 full-branch and 47 outlier-excluded records available at filename level.
The missing rep3 series-1 files are RFP sites 1–8 and GFP sites 6–8 for
`02.09.22_11AM_Chito5`. Its complete series-2 fluorescence set has no matching
stitched BF mask in the inventory. This supports the raw skip but does not
resolve the historical post-analysis inclusion.

The discovery check creates temporary empty files at inventoried paths; it
never reads them as TIFFs. Synthetic processing tests use constructed arrays.
Neither proves the properties or validity of the actual experimental images.
Similarly, the runners' dimension-validation code is a capability, not evidence
that a full experimental-data run has passed those checks.

### Evidence still needed for all four replicates

| Question | Required evidence | Acceptance check |
| --- | --- | --- |
| Dimensions, z planes and numeric dtype | TIFF header report for every required stack and mask, including series shape, axes, page count and dtype | Interpret axes rather than equating page count with z count; verify eight compatible tiles per channel and stitched image/mask shape compatibility |
| Habitat-mask representation | Decode masks; report shape, dtype, unique values with counts, and zero-valued pixel count | Verify habitat convention and calculate temporal habitat area with both historical and CLI inversions |
| Valid fluorescence pixels | Decode required stacks and record read failures and intensity summaries | Headers and positive byte sizes alone do not establish readable, scientifically valid pixels |
| Historical mask identity | Paths, hashes and provenance for separately curated post-analysis masks, compared with current raw-directory masks | Establish whether the same masks were used; do not infer equality from matching filenames |
| Numerical parity | Actual rerun arrays/tables and retained historical products, plus settings/software versions and random positions where available | Compare per-sample arrays, ordered table schemas/values and finite/NaN/Inf placement; explain approved differences |

The TIFFs on the cluster are the place to extract header and pixel evidence;
this does not require copying all raw images into Git. Keep source images and
generated scientific results outside version control. Record inspection reports
and provenance separately. For the unsigned-mask question, inspecting current
raw masks alone cannot establish the dtype of the curated masks actually used
by historical post-analysis. No retained `.pkl` is listed in these four
inventories; historical outputs may exist elsewhere on the cluster.

## Implementation map

### October 22 rep7 validation

A separate read-only check of the cluster `spatial_interactions/Activity_1.3_rep7`
package discovered all 30 centralized masks and 720 required fluorescence tile
paths. `validate_raw_dimensions` passed on all records with the default
233-pixel horizontal and zero vertical margins. This verifies two-dimensional
masks, matching three-dimensional tile shapes within each channel, and stitched
shape compatibility with the masks. It does not establish axis semantics,
mask dtype/values, decoded pixel validity, or numerical output parity.
Rep1–rep3 filename discovery with metadata checks returned 18, 18, and 17
samples after the historical skip; their TIFF headers were not checked here.
No scientific output products were generated from the cluster data.

The discovery, runner-workflow, scientific-parity, and independent-audit suites
passed (20 tests total), as did the inventory check. Centralized-mask synthetic
processing covered both accepted input roots and all three observed filename
exceptions. The October 15 evidence above remains the dated inventory baseline.

### Historical workflow mapping

| Historical workflow | Runner implementation | Parity evidence |
| --- | --- | --- |
| `RawImageProcessing.py`: three channels in `w4SD RFP`, `w3SD GFP`, `w2SD DAPI` order; eight tiles; 4×2 stitch with 233-pixel horizontal overlap; max-z projection | `experiment_analysis.process_raw_experiment`, `_stitch_z_stacks`, `_simple_stitch` | Defaults and channel order are retained. `checks/test_scientific_parity.py` checks the legacy normalization and stitch equations; `checks/test_runner_workflows.py` processes all required tiles through both runners. |
| `RawImageProcessing.py`: rolling-ball radii `[7, 9, 5]`, minimum thresholds `[32, 48, 128]`, normalization floor 32 / scale 65535, sharp cutoff 0.01 | `process_raw_experiment` defaults, `_filter`, `_normalize` | The values are explicit function defaults. The shared tests exercise normalization and the real processing path. |
| `RawImageProcessing.py`: mask convention is zero-valued habitat, and legacy processed TIFF/CSV/pickle products are emitted | `process_raw_experiment`, `_load_arrays`, `SampleRecord` | The runner reads the same mask semantics and writes the same per-channel and `*_combined_processed` product names, under reviewer-selected results directories. |
| `PostAnalysis_spatial_sampling.py`: outlier-excluded temporal and spatial tables, 480-pixel windows, 100 trials, 0.125-pixel length/0.015625-pixel area | `load_experiment_1_3_1_metadata`, `temporal_tables`, `random_spatial_table`; 1.3.1 runner defaults | The metadata test compares both historical lists and the end-to-end workflow test checks that flagged records are absent from temporal and random tables. The sampling branch keeps `N-acetylglucosamine`, adds `Sample` to both temporal tables, and retains historical spatial-derived fields. Omitting `--seed` requests a non-deterministic draw; an integer seed enables repeatable positions. |
| `PostAnalysis_with_outlier.py`: all-sample temporal tables and complete 500-pixel spatial/delta tables at steps 1, 10, and 100 | `temporal_tables`, `full_spatial_tables`; 1.3.1 runner defaults | The end-to-end workflow test checks all-record membership, the `NAG` substrate label, the absence of `Sample` from saved temporal tables, spatial-derived fields, and `Step`/`Nutrient` legacy columns. The historical notebook adds `Sample` only to an in-memory dataframe for a later mixed ANOVA. |
| Historical hard-coded dataset paths and manual file lists | `discover_experiment_1_3_1_replicates`, `discover_experiment_1_3_2_replicate`, `discover_raw_samples` | The historical raw script hard-codes space-separated `w1SD BF_stitched_{MASK|mask}.tif` paths, but the published inventories use underscore-separated `w1SD_BF_stitched_{MASK|mask}.tif` paths and underscore-separated channel names. Discovery follows the published convention, ignores macOS `._*` sidecars, skips replicate-3 acquisition `02.09.22_11AM_Chito5` as the raw script does, checks the two observed layouts separately, and fails a mixed root before processing. The two post-analysis lists also include that acquisition at 37 hours; see the source line map in the scientist guide. Outputs are written outside the download. |

## Layout contract exercised by tests

The tests create their files in temporary directories and delete them automatically. No downloaded data, image products, or test fixtures are committed.

| Experiment | Synthetic directory and filename convention | What is proved |
| --- | --- | --- |
| 1.3.1 | `Activity_1.3_rep1/Chitin/11.22.21_17/11.22.21_17_Chitin_1_w1SD_BF_stitched_mask.tif` (and equivalent rep2/rep3 files) | Substrate-first discovery, all three replicate runners, raw processing, both spatial branches, random-window output with optional integer seeding, and outputs outside the download. |
| 1.3.2 | `Activity_1.3_rep7/10.19.22_11AM_TP8_Chitin/10.19.22_11AM_TP8_Chitin_1_w1SD_BF_stitched_mask.tif` | Acquisition-first discovery from either the download root or rep7 itself, raw processing, legacy combined output naming, and outputs outside the download. |
| 1.3.2, centralized masks | `Activity_1.3_rep7/Activity_1.3_rep7_masks/<sample>_Nag[_1]_w1SD_BF_{stitched,stictched}_mask.tif`, paired with tiles in `Activity_1.3_rep7/<sample>_Nag/` | Both accepted input roots, observed mask-name exceptions, processed arrays and previews, unchanged synthetic inputs, and rejection of incomplete or ambiguous pairings. |

Each synthetic sample includes the mask plus all 24 required raw TIFF files: three channels times eight tiles. The tile dimensions deliberately create a stitched width of 965 pixels, which is sufficient to exercise the 480- and 500-pixel spatial defaults.

## Repeatable verification

After `uv sync`, run:

```bash
uv run python checks/layout_discovery.py
uv run python checks/inventory_parity.py
uv run python checks/parity_audit.py
uv run python checks/test_scientific_parity.py
uv run python checks/test_runner_workflows.py
uv run biofilm-experiment-1.3.1 --help
uv run biofilm-experiment-1.3.2 --help
uv run python -m compileall -q .
```

The tests provide code- and workflow-level evidence without the public download. A full reviewer-release validation additionally requires running each applicable command against its downloaded public package and comparing the generated data tables to the retained historical analysis outputs; the public inputs are intentionally not stored in this repository.

For the scientist-facing list of published inputs, generated outputs, and the
source-to-runner line map, see
[`scientist_workflow_guide.md`](scientist_workflow_guide.md).

## October 15 inventory evidence

The [uploaded-inventory validation](../ai/activity_replicate_comparison/validation_2026-10-15.md) confirms substrate-first rep2/rep3, exact metadata coverage, and the missing 11 series-1 tiles in the skipped acquisition. Actual CLI discovery succeeds on temporary replicas of all four inventories with the historical skip. This is filename validation, not numerical validation.
