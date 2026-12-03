# Scientist guide to the SoilChip CLI workflows

This guide describes the published input files, the analyses each command
runs, and the files it writes. The historical notebook exports
[`RawImageProcessing.py`](../RawImageProcessing.py),
[`PostAnalysis_spatial_sampling.py`](../PostAnalysis_spatial_sampling.py), and
[`PostAnalysis_with_outlier.py`](../PostAnalysis_with_outlier.py) remain the
record of the original analysis. The CLI runners reproduce selected raw-image
and data-table calculations; they do not reproduce every exploratory figure,
statistical test, or notebook display product.

## Choose the matching experiment

```mermaid
flowchart LR
  A[Experiment 1.3.1 download<br/>rep1, rep2, rep3] --> B[Raw image processing<br/>for each included acquisition]
  B --> C[Random spatial sampling<br/>metadata-flagged samples]
  B --> D[Full spatial analysis<br/>all processed samples]
  E[Experiment 1.3.2 download<br/>rep7] --> F[Raw image processing only]
```

| Experiment | Runner | Required download layout | Analysis performed |
| --- | --- | --- | --- |
| 1.3.1, short-term | `biofilm-experiment-1.3.1` | `Activity_1.3_rep1` through `Activity_1.3_rep3`; acquisition directories are below substrate directories | Raw processing, temporal tables, random 480-pixel spatial sampling, and complete 500-pixel spatial/delta tables |
| 1.3.2, long-term | `biofilm-experiment-1.3.2` | `Activity_1.3_rep7`; acquisition directories are directly below rep7 | Raw processing only; no spatial-analysis branch |

## Install and run

From the repository directory, install the locked dependencies once:

```bash
uv sync
```

Both commands require only `--data-dir` for a normal run. Experiment 1.3.1
example:

```bash
uv run biofilm-experiment-1.3.1 \
  --data-dir /path/to/unpacked/experiment_1.3.1_data
```

Experiment 1.3.2 accepts either the download root or the rep7 directory:

```bash
uv run biofilm-experiment-1.3.2 \
  --data-dir /path/to/unpacked/experiment_1.3.2_data
```

The default destination is a new, timestamped directory beneath
`./results/experiment_1.3.1/` or `./results/experiment_1.3.2/`, relative to
the current working directory. Use `--run-id NAME` to choose a readable child
directory, or `--output-dir /path/to/results` to choose an exact destination;
the two options cannot be combined. If a requested `--run-id` already exists,
the runner adds a numeric suffix rather than replacing that run. Results are
never written into the downloaded data directory by default.

For the random analysis in Experiment 1.3.1, the default is an unseeded random
draw (`None`). Supply an integer to repeat the same random-window selection,
for example:

```bash
uv run biofilm-experiment-1.3.1 \
  --data-dir /path/to/unpacked/experiment_1.3.1_data \
  --run-id analysis-20261007 \
  --seed 12345
```

Experiment 1.3.1 writes `run_manifest.json` with requested parameters, seed
(or null for unseeded), RNG/NumPy version and running/complete status. Keep it
with the tables and laboratory run record. Null does not replay random draws. `--seed` applies only to Experiment 1.3.1's random spatial
sampling; it has no effect on Experiment 1.3.2.

## Published input files

The package contains images and metadata beyond what these runners read. For
each included acquisition, a runner requires one two-dimensional stitched
bright-field mask and 24 multi-page fluorescence TIFF stacks: eight sites for
each of RFP, GFP, and DAPI. The source channel stacks must be three-dimensional
z-stacks; the eight stacks within a channel must have matching dimensions, and
the stitched channel image must match the mask dimensions. The mask and all 24
stacks must be together in the acquisition directory.

`<base>` means `<sample>_<substrate>_1`. The `_1` is the image-series number.
The runners use the published underscore-separated names, with case-insensitive
matching for the names and extensions:

| Required input | Published filename pattern | Example |
| --- | --- | --- |
| Stitched bright-field habitat mask | `<base>_w1SD_BF_stitched_mask.tif` | `11.22.21_17_Chitin_1_w1SD_BF_stitched_mask.tif` |
| RFP site z-stack | `<base>_w4SD_RFP_s<1..8>.tif` | `11.22.21_17_Chitin_1_w4SD_RFP_s1.tif` |
| GFP site z-stack | `<base>_w3SD_GFP_s<1..8>.tif` | `11.22.21_17_Chitin_1_w3SD_GFP_s1.tif` |
| DAPI site z-stack | `<base>_w2SD_DAPI_s<1..8>.tif` | `11.22.21_17_Chitin_1_w2SD_DAPI_s1.tif` |

The same pattern applies to all substrates and acquisition IDs. For example,
the long-term `Chitin` acquisition uses a filename prefix beginning
`10.19.22_11AM_TP8_Chitin_1`.

### Experiment 1.3.1 directory tree

The download root contains all three replicate directories. Each replicate is
organized by substrate and then acquisition:

```text
<download>/
├── Activity_1.3_rep1/
│   ├── Chitin/11.22.21_17/<mask and 24 channel TIFFs>
│   ├── Chito5/<acquisition>/<mask and 24 channel TIFFs>
│   └── NAG/<acquisition>/<mask and 24 channel TIFFs>
├── Activity_1.3_rep2/
│   └── <substrate>/<acquisition>/<mask and 24 channel TIFFs>
└── Activity_1.3_rep3/
    └── <substrate>/<acquisition>/<mask and 24 channel TIFFs>
```

The replicate-3 acquisition `02.09.22_11AM_Chito5` is explicitly skipped to
match `RawImageProcessing.py`. The October 15 cluster inventories confirm missing series-1 RFP sites 1–8
and GFP sites 6–8. Series 2 has all 24 fluorescence filenames but no matching
stitched mask. Rep2 and rep3 are confirmed substrate-first in those inventories.
See the [inventory validation](../ai/activity_replicate_comparison/validation_2026-10-15.md).
This confirms missing filenames, not image validity or a resolution of the
historical downstream inclusion conflict. No CLI row is produced.

### Experiment 1.3.2 directory tree

Rep7 is acquisition-first, unlike the short-term replicates:

```text
<download>/
└── Activity_1.3_rep7/
    ├── 10.19.22_10AM_TP8_Chito5/<mask and 24 channel TIFFs>
    ├── 10.19.22_11AM_TP8_Chitin/<mask and 24 channel TIFFs>
    └── <date_timepoint_substrate>/<mask and 24 channel TIFFs>
```

The runner ignores macOS `._*` resource-fork sidecars. Other supplied files,
such as acquisition metadata, bright-field stacks, thumbnails, composites,
series-2 files, and `random_windows` products, are not inputs to this raw
processing path. Do not rename source files into a different convention;
discovery follows the published underscore-separated mask and channel names.

## What has been validated in the experimental data

The rep1/rep7 and rep2/rep3 comparison reports all contain file inventories,
not TIFF-header or pixel inspections. For **all four replicates**, dimensions,
z-plane counts, mask dtype/values and actual pixel validity remain unverified
in this audit. The dimensions described above are runner requirements, not
measurements from those reports. Synthetic image tests do not fill this gap.

Inventory-based discovery finds 18/18/17 short-term samples after the rep3
skip and 30 rep7 samples. To validate processing, inspect TIFF headers and
decode masks/stacks on the cluster, then compare rerun outputs with retained
historical products. Identify the separately curated post-analysis masks as
well as the current raw-directory masks: the unsigned-mask discrepancy cannot
be settled by assuming these are identical. The
[evidence matrix and acceptance checks](reviewer_workflow_parity.md#evidence-available-as-of-2026-10-15)
list what remains to be collected for every replicate.

## What the runners calculate

### Raw image processing in both experiments

For each acquisition the runner reads the mask and eight sites per fluorescence
channel. It stitches each z-plane as a 4-by-2 tile layout, trims 233 pixels
from the right edge of the first three tiles in each row to remove overlap,
then takes a maximum-intensity projection through z. It uses zero-valued mask
pixels as habitat, applies rolling-ball background removal (radii 7, 9, and 5
for RFP, GFP, and DAPI), thresholds using Otsu with minimum thresholds 32, 48,
and 128, normalizes each channel to 16-bit values, and makes a 1% maximum
intensity sharp product. The channel order is RFP, GFP, DAPI; the combined
image stores those arrays as red, green, and blue planes, respectively.

The processing and numerical defaults follow the core of
`RawImageProcessing.py`. Current input filenames use underscores as published;
some generated legacy-style output names retain spaces in channel labels.

### Experiment 1.3.1 spatial branches

The sample, timepoint, and outlier flags come from
[`experiment_1.3.1_metadata.csv`](../experiment_1.3.1_metadata.csv), which
transcribes the historical post-analysis lists. The runner uses a pixel side
length of `0.125` and pixel area of `0.015625` by default.

- `PostAnalysis_spatial_sampling` is intended to represent
  `PostAnalysis_spatial_sampling.py`: metadata-flagged samples feed the random
  480-pixel-window calculation, with 100 trials by default. Each trial draws
  window positions without replacement. `--sampling-window-size` and
  `--trials` change those defaults.
- `PostAnalysis_with_outlier` represents
  `PostAnalysis_with_outlier.py`: all processed samples feed the complete
  500-pixel-window calculation and spatial differences at 1, 10, and 100
  positions. `--full-window-size` changes the default window.

The sampling branch uses `include_without_outlier=true` for both temporal
tables and random spatial tables. The full branch includes all raw-processed
records. The historical substrate label also differs by branch: the sampling
notebook writes `N-acetylglucosamine`, while the with-outlier notebook writes
`NAG`. The sampling notebook adds `Sample` to both temporal tables before
saving them. The with-outlier notebook saves both temporal tables without
`Sample`; it adds that identifier to the in-memory volume table later for its
mixed-ANOVA step, without resaving the pickle. The CLI table matches the saved
table and does not reproduce that statistical step.

One source-level exception limits exact parity: `RawImageProcessing.py`
explicitly skips replicate-3 acquisition `02.09.22_11AM_Chito5`, while both
post-analysis sample lists include it at 37 hours. The CLI preserves the raw
script's skip, so that acquisition has no CLI raw or downstream analysis row,
even though the metadata file retains the post-analysis assignment. The
historical scripts are not changed to hide this conflict.

### Experiment 1.3.2 scope

The 1.3.2 runner stops after raw processing. It does not make temporal tables,
random spatial windows, full spatial tables, or spatial plots.

## Output files

The `<run>` root below is the timestamped or user-named results directory
described above. All listed outputs are generated by the runner; they are not
part of the downloaded package.

### Raw-processing outputs per acquisition

Experiment 1.3.1 places files in `<run>/processed/rep1/`, `rep2/`, and `rep3/`.
Experiment 1.3.2 writes them directly under `<run>/`. For each acquisition,
the `<base>` prefix matches the source mask and TIFF prefix.

| Output pattern | Type and contents |
| --- | --- |
| `<base>_<channel>_masked.TIF` | 2D per-channel maximum-z projection after background subtraction and mask application; intermediate before thresholding and normalization. Output channel labels are `w4SD RFP`, `w3SD GFP`, and `w2SD DAPI`. |
| `<base>_<channel>_processed.TIF` | 2D thresholded and normalized 16-bit channel image. |
| `<base>_<channel>_processed.csv` | Headerless comma-separated numeric array for the matching processed channel image. |
| `<base>_<channel>_sharp.TIF` | 2D sharpened 16-bit channel image, retaining pixels above the 1% maximum cutoff. |
| `<base>_combined_processed.TIF` | Combined 3-channel TIFF in RFP/GFP/DAPI order (red/green/blue planes). |
| `<base>_combined_processed_sharp.TIF` | Combined TIFF made from the three sharpened channel arrays. |
| `<base>_combined_processed.pkl` | Python pickle containing the unsharpened combined NumPy array with shape `(height, width, 3)`; used by Experiment 1.3.1 post-analysis. |
| `<base>_preview.png` | Two-panel preview: combined processed RGB image and width-wise relative-abundance profiles for Variovorax, Sphingopyxis, and Rhodococcus. |

Each output channel label in these legacy-style names contains a literal space,
for example `11.22.21_17_Chitin_1_w4SD RFP_processed.TIF`. The input channel
names remain underscore-separated as shown above. The current CLI writes four
per-channel products for each of three channels, plus four combined/preview
files per acquisition. It does not write the historical
`*_combined_processed_small.TIF` or `*_combined_processed_1d*.png` display
products.

### Experiment 1.3.1 analysis outputs

The output directory contains `PostAnalysis_spatial_sampling/` and
`PostAnalysis_with_outlier/`. Every analysis table is written twice:
`.pkl` is a pandas pickle and `.tsv` is a tab-separated text file with column
headers and no saved dataframe index. In the sampling branch, `_wo_outliers`
denotes rows selected by the metadata outlier flag.

| Directory and file stem | Contents |
| --- | --- |
| `PostAnalysis_spatial_sampling/pop_densities_wo_outliers` | One row per included sample; replicate, growth substrate, time, relative signal fractions, habitat volume, and `Sample`. |
| `PostAnalysis_spatial_sampling/pop_volumes_wo_outliers` | One row per included sample; replicate, substrate, time, each species' integrated signal, habitat volume, `Total`, species signal per habitat volume, and `Sample`. |
| `PostAnalysis_spatial_sampling/spatial/pop_vol_1d_df_480_wo_outliers` | Random-window rows with radius, habitat volume, three species signal volumes, starting window position, trial number, `Relative Volume`, species/volume ratios, `Total`, and `Total / Volume`. |
| `PostAnalysis_spatial_sampling/spatial/pop_den_1d_df_480_wo_outliers` | Matching random-window rows with relative species signal fractions and `Relative Volume`. |
| `PostAnalysis_with_outlier/pop_densities` | Temporal relative-signal fractions and habitat volume for all raw-processed samples; no `Sample` column. |
| `PostAnalysis_with_outlier/pop_volumes` | Temporal species signal volumes, habitat volume, `Total`, and species signal per habitat volume for all raw-processed samples; the saved table has no `Sample` column. |
| `PostAnalysis_with_outlier/spatial/pop_vol_1d_df_500` | Complete sliding 500-pixel windows with radius, habitat volume, three species signal volumes, `Relative Volume`, species/volume ratios, `Total`, and `Total / Volume`. |
| `PostAnalysis_with_outlier/spatial/pop_den_1d_df_500` | Matching complete sliding windows with relative species signal fractions and `Relative Volume`. |
| `PostAnalysis_with_outlier/spatial/delta_pop_vol_1d_df_500` | Differences between spatial volume rows at separations of 1, 10, or 100 positions; the step field is `Step`. |
| `PostAnalysis_with_outlier/spatial/delta_pop_den_1d_df_500` | Matching differences between spatial relative-abundance rows; retains the historical `Nutrient` column spelling. |

Both analysis directories also contain `plots/temporal_biomass.png` and
`plots/spatial_biomass.png`. These are static summaries of mean total signal
by time/substrate and by spatial radius/substrate; they are generated for
review without Jupyter. The sampling branch's temporal plot uses the
outlier-excluded records. The replicate-3 raw-processing skip described above
also affects these tables and plots.

The CLI writes the selected data tables and two PNG summaries per branch. It
does not recreate the historical notebooks' many exploratory PDF plots,
ANOVA/ANCOVA outputs, or other downstream figure-production files.

## Source line map for parity

These links point to the original calculation and the corresponding CLI code.
The historical scripts remain unchanged; `experiment_analysis.py` is the
shared implementation called by the runners.

| Workflow step | Historical source lines | CLI workflow lines | Parity detail |
| --- | --- | --- | --- |
| Raw image transforms | [`RawImageProcessing.py`: normalization and thresholding](../RawImageProcessing.py#L91), [background subtraction and max-z](../RawImageProcessing.py#L134), [4-by-2 stitching](../RawImageProcessing.py#L177), [mask and channel processing](../RawImageProcessing.py#L264), [replicate-1 processing loop](../RawImageProcessing.py#L303) | [`experiment_analysis.py`: normalization, thresholding, stitching](../experiment_analysis.py#L282), [raw processing and output products](../experiment_analysis.py#L318), [1.3.1 processor call](../run_experiment_1_3_1.py#L98), and [1.3.2 processor call](../run_experiment_1_3_2.py#L36) | The channel order, overlap trim, projection, mask convention, rolling-ball radii, minimum thresholds, normalization floor/scale, and sharp cutoff are carried into the shared processor. |
| 1.3.1 sample, time, and outlier assignments | [Sampling branch sample lists](../PostAnalysis_spatial_sampling.py#L96), [temporal table structure](../PostAnalysis_spatial_sampling.py#L198), [`Sample` assignment and saved tables](../PostAnalysis_spatial_sampling.py#L205), [with-outlier sample lists](../PostAnalysis_with_outlier.py#L83), [with-outlier temporal pickle writes](../PostAnalysis_with_outlier.py#L191), [later in-memory `Sample` for mixed ANOVA](../PostAnalysis_with_outlier.py#L201) | [Metadata transcribed from those lists](../experiment_1.3.1_metadata.csv#L1), [metadata lookup and input validation](../experiment_analysis.py#L115), [branch-specific temporal tables and writes](../run_experiment_1_3_1.py#L116), [temporal table calculations](../experiment_analysis.py#L536) | Tests compare the metadata keys, times, and outlier membership to both original lists. The sampling branch filters and saves `Sample` in both tables. The with-outlier CLI tables match the saved notebook tables, which have no `Sample`; the later ANOVA-only in-memory column is not serialized. |
| Random spatial sampling | [Historical slide and density helpers](../PostAnalysis_spatial_sampling.py#L54), [480-pixel/100-trial selection and table columns](../PostAnalysis_spatial_sampling.py#L249) | [Random spatial table implementation](../experiment_analysis.py#L572), [runner filter and branch output](../run_experiment_1_3_1.py#L112) | The runner uses the same window length, trial count, non-replacement draw, area scaling, density calculation, and derived table fields. An integer `--seed` provides reproducible positions; the historical notebook used an unseeded draw. |
| Complete spatial and delta analysis | [With-outlier 500-pixel windows and differences](../PostAnalysis_with_outlier.py#L362), [derived spatial columns and legacy delta schema](../PostAnalysis_with_outlier.py#L417) | [Full spatial table implementation](../experiment_analysis.py#L614), [runner output routing](../run_experiment_1_3_1.py#L138) | The tables retain `Relative Volume`, species/volume ratios, `Total`, the `Step` field, step sizes 1/10/100, and the historical `Nutrient` column name in delta-density output. |
| Replicate-3 excluded acquisition | [Raw-processing skip](../RawImageProcessing.py#L471), [sampling-list entry at 37 h](../PostAnalysis_spatial_sampling.py#L153), [with-outlier-list entry at 37 h](../PostAnalysis_with_outlier.py#L140) | [Explicit skip setting](../experiment_analysis.py#L61), [runner validation and raw-processing calls](../run_experiment_1_3_1.py#L75) | The original files disagree: both post-analysis lists include `02.09.22_11AM_Chito5`, but raw processing skips it. The CLI follows the raw script, and its downstream parity excludes this one acquisition. |

The line map describes correspondence, not complete parity. The fresh audit
found that original post-analysis `abs(mask - 1)` wraps unsigned masks while
the CLI uses a binary habitat mask; temporal Volume and its ratios can differ
by 255 or 65535. Actual curated mask dtypes and retained outputs are needed to
resolve this. The CLI now preserves notebook sample order and integer hours.
See the [dated parity matrix](parity_audit_2026-10-13.md) for evidence and
acceptance checks, and the [product inventory](historical_product_inventory.md)
for every active historical write site and omitted product.

## Download completed results from a cluster

Run the following in a terminal on the local computer. Replace the example
SSH user, cluster login host, remote absolute path, and local destination. Use
the output directory printed by the completed job for `REMOTE_RUN`. The
transfer copies the named run directory and does not remove anything from the
cluster. Do not add `--delete` to the `rsync` command.

```bash
CLUSTER_USER='your_cluster_username'
CLUSTER_HOST='login.cluster.example.edu'
REMOTE_RUN='/absolute/cluster/path/results/experiment_1.3.1/run-YYYYMMDDTHHMMSS'
LOCAL_PARENT="$HOME/SoilChip-results/experiment_1.3.1"

mkdir -p "$LOCAL_PARENT"
rsync -avh --progress --partial --dry-run \
  "$CLUSTER_USER@$CLUSTER_HOST:$REMOTE_RUN" \
  "$LOCAL_PARENT/"
```

Check the dry-run listing. If it names the expected completed run, repeat the
command after removing `--dry-run`:

```bash
rsync -avh --progress --partial \
  "$CLUSTER_USER@$CLUSTER_HOST:$REMOTE_RUN" \
  "$LOCAL_PARENT/"
```

For Experiment 1.3.2, set `REMOTE_RUN` to the completed
`results/experiment_1.3.2/<run-id>` directory and `LOCAL_PARENT` to a local
`SoilChip-results/experiment_1.3.2` directory. `--partial` allows an
interrupted transfer to be resumed. The command uses SSH authentication
configured for the cluster; do not put a password, token, or private key
contents in the command line. If the cluster requires a transfer/login node,
use the host specified by its site instructions.

## Input checks and further detail

The runners report missing required masks or site TIFFs and reject mixed
1.3.1/1.3.2 roots. They preflight stack dimensionality, tile dimensions and mask/image shape
from TIFF headers before raw products are written (all three replicates first
for 1.3.1). Pixel-payload corruption can still fail later. Inspect errors and
the 1.3.1 manifest status before treating a run as complete. Both commands
reject output inside the supplied download directory.

For implementation parity boundaries, see
[`reviewer_workflow_parity.md`](reviewer_workflow_parity.md). For the observed
differences between the rep1 and rep7 layouts, see
[`ai/activity_replicate_comparison/README.md`](../ai/activity_replicate_comparison/README.md).
