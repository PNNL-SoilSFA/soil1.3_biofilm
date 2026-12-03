# Code for soil1.3_biofilm papers

Released under the Creative Commons 0 Public Domain Dedication

## Reproducible command-line workflows

Install the locked project environment with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

`RawImageProcessing.py`, `PostAnalysis_spatial_sampling.py`, and `PostAnalysis_with_outlier.py` are notebook exports retained unchanged as the record of the original work. The executable files below use a shared non-interactive implementation of their core processing steps; they do not alter or replace the notebooks.

For the scientist-facing guide to published input names, calculations, output
files, branch filtering, source discrepancies, and safe cluster-to-local
transfers, see
[docs/scientist_workflow_guide.md](docs/scientist_workflow_guide.md).

### Paper / Experiment 1.3.1 — three-replicate processing and spatial analysis

This paper accepts the path to its unpacked data download, which contains the three conventional `Activity_1.3_rep1`, `Activity_1.3_rep2`, and `Activity_1.3_rep3` directories. Each of these stores acquisition folders below the substrate directory (for example, `Chitin/11.22.21_17`). For each replicate, the command runs the core of `RawImageProcessing.py`, then performs both Experiment 1.3.1 spatial workflows: the random outlier-excluded analysis represented by `PostAnalysis_spatial_sampling.py` and the full, outlier-inclusive analysis represented by `PostAnalysis_with_outlier.py`.

The published TIFFs use underscore-separated image names, for example `11.22.21_17_Chitin_1_w1SD_BF_stitched_MASK.tif` and `11.22.21_17_Chitin_1_w4SD_RFP_s1.TIF`. macOS `._*` resource-fork sidecars are ignored.

To match `RawImageProcessing.py`, the runner skips the incomplete replicate-3 acquisition `02.09.22_11AM_Chito5`; it writes no raw or downstream record for that acquisition.

The Experiment 1.3.1 runner prints flushed progress messages while it checks
the input files, processes every included acquisition and fluorescence
channel, and writes the spatial-analysis outputs. These messages are retained
in a batch job's standard-output log.

```bash
uv run biofilm-experiment-1.3.1 \
  --data-dir /path/to/unpacked/experiment_1.3.1_data
```

### Paper / Experiment 1.3.2 — raw image processing

This paper uses only raw image processing from this repository. Supply either the unpacked data-download root or its `Activity_1.3_rep7` directory. Experiment 1.3.2 stores acquisition folders directly beneath that replicate directory (for example, `10.19.22_11AM_TP8_Chitin`). The executable discovers the published mask and TIFF filenames, then writes processed TIFFs, per-channel data, combined pickles, and one `<sample>_preview.png` for every processed image. The PNG combines a viewable RGB result with its population-density profile, so it can be reviewed without opening Jupyter. No spatial-analysis workflow is assumed for Experiment 1.3.2.

```bash
uv run biofilm-experiment-1.3.2 \
  --data-dir /path/to/unpacked/experiment_1.3.2_data
```

Rep7 masks may be stored within each acquisition folder or centrally in
`Activity_1.3_rep7/Activity_1.3_rep7_masks/`. For the centralized layout, the
runner pairs each mask with the acquisition folder having the same sample
and substrate name, matching case-insensitively:

```text
Activity_1.3_rep7/
├── Activity_1.3_rep7_masks/
│   └── 10.14.22_3PM_TP5_Nag_1_w1SD_BF_stitched_mask.tif
└── 10.14.22_3PM_TP5_Nag/
    └── 10.14.22_3PM_TP5_Nag_1_<channel>_s<1..8>.TIF
```

Rep7 masks use the series-1 suffix `_1_w1SD_BF_stitched_mask.tif`. Missing masks, masks with
no matching acquisition, duplicate masks, and mixed centralized/inline mask
layouts are rejected. Do not move or rename downloaded inputs. If the data
parent also contains rep1–rep3, pass `Activity_1.3_rep7` directly to avoid
the mixed-experiment input check.

By default, each run creates a timestamped child directory beneath
`./results/experiment_1.3.1/` or `./results/experiment_1.3.2/`. Use
`--run-id NAME` for a readable child directory or `--output-dir PATH` for an
exact destination. Experiment 1.3.1 writes raw products beneath
`processed/rep1` through `processed/rep3` and creates separate
`PostAnalysis_spatial_sampling/` and `PostAnalysis_with_outlier/` directories.
Each branch includes `plots/temporal_biomass.png` and
`plots/spatial_biomass.png`. The default spatial parameters are 480-pixel
windows and 100 random trials for sampling, and 500-pixel windows for the full
analysis.

The Experiment 1.3.1 sample/timepoint/outlier assignments are bundled in
[experiment_1.3.1_metadata.csv](experiment_1.3.1_metadata.csv), transcribed
from the two original post-analysis notebooks. Reviewers do not edit this
file. Omit `--seed` for an unseeded draw, or supply a non-negative integer to
repeat the CLI random-window selection. Experiment 1.3.1 writes
`run_manifest.json` with the seed (null when unseeded), requested parameters,
NumPy version, generator, and running/complete status. Keep the manifest with
the output tables; an unseeded draw cannot be replayed from null alone.
Required files, mixed layouts, and TIFF header dimensions are checked before
raw products are written. Pixel-payload failures can still leave partial outputs.
Both commands reject output directories inside the supplied download.

Complete historical parity is not established: unsigned-mask temporal volume,
the skipped rep3 acquisition, historical random draws, and omitted statistical
and figure products remain unresolved. See the
[independent audit and resolution matrix](docs/parity_audit_2026-10-13.md) and
[historical product inventory](docs/historical_product_inventory.md).

The rep1/rep7 and rep2/rep3 comparison reports establish filenames and file
sizes only. A separate 2026-10-22 check of the cluster rep7 package passed
the runner's TIFF header dimension checks for all 30 masks and 720 required
tiles. Rep1–rep3 header dimensions and all four replicates' pixel validity,
mask values, and numerical output parity remain unverified. The header check
did not process fluorescence pixels or audit axis semantics. See the
[rep7 validation update](docs/reviewer_workflow_parity.md#october-22-rep7-validation)
and the
[current evidence matrix and next validation steps](docs/reviewer_workflow_parity.md#evidence-available-as-of-2026-10-15).


## Workflow verification

[`docs/reviewer_workflow_parity.md`](docs/reviewer_workflow_parity.md) maps the historical notebook exports to the runner implementation and records the scope and limitations of the parity claim. The existing synthetic filename/layout checks can be run after `uv sync` without downloading public data:

```bash
uv run python checks/layout_discovery.py
uv run python checks/test_scientific_parity.py
uv run python checks/test_runner_workflows.py
```

See [`checks/README.md`](checks/README.md) for the complete check command list,
the temporary input directory trees, and the temporary output locations. See
[`docs/file_category_provenance.md`](docs/file_category_provenance.md) for the
origin and role of downloaded versus runner-generated filename categories.

Released under the Creative Commons 0 Public Domain Dedication:
https://creativecommons.org/publicdomain/zero/1.0/

This material is free to use, and attribution is always appreciated. Attribution may be as follows:

Authored by Song Feng at the Pacific Northwest National Laboratory, operated by Battelle for the U.S. Department of Energy.<br>
Please cite the following in your work:<br>

> Song Feng, Natalie Sadler, Arunima Bhattacharjee, Ryan McClure, Kirsten Hofmockel. (2026) Imaging and analysis data of short-term co-culture in a SoilChip.<br>
> PNNL DataHub: https://data.pnnl.gov/group/nodes/dataset/34902<br>
> DOI: https://doi.org/10.25584/3375157<br>

### Disclaimer:

This material was prepared as an account of work sponsored by an agency of the United States Government. Neither the United States Government nor the United States Department of Energy, nor the Contractor, nor any or their employees, nor any jurisdiction or organization that has cooperated in the development of these materials, makes any warranty, express or implied, or assumes any legal liability or responsibility for the accuracy, completeness, or usefulness or any information, apparatus, product, software, or process disclosed, or represents that its use would not infringe privately owned rights.
Reference herein to any specific commercial product, process, or service by trade name, trademark, manufacturer, or otherwise does not necessarily constitute or imply its endorsement, recommendation, or favoring by the United States Government or any agency thereof, or Battelle Memorial Institute. The views and opinions of authors expressed herein do not necessarily state or reflect those of the United States Government or any agency thereof.

<div align="center">

PACIFIC NORTHWEST NATIONAL LABORATORY<br>
operated by<br>
BATTELLE<br>
for the<br>
UNITED STATES DEPARTMENT OF ENERGY<br>
under Contract DE-AC05-76RL01830<br>

</div>

### Inventory the rep2 and rep3 source directories

Copy `replicate_comparison.sh` to the cluster's `spatial_interactions` directory
and run `bash replicate_comparison.sh`. It defaults to `Activity_1.3_rep2` and
`Activity_1.3_rep3`, writing `activity_replicate_comparison_rep2_rep3`.
For different directory names, pass them explicitly:

```bash
bash replicate_comparison.sh /path/to/rep2 /path/to/rep3 /path/to/new-comparison
```

The October 15 inventories confirm substrate-first rep2/rep3 layouts. The
script now counts mask-bearing acquisition directories at any depth. Existing
output directories are
refused, preserving previous inventories. This inventories names and sizes;
it does not inspect TIFF pixels, dimensions or dtypes.

The [October 15 inventory validation](ai/activity_replicate_comparison/validation_2026-10-15.md) confirms discovery coverage and the missing series-1 tiles in the skipped rep3 sample. TIFF contents and numerical parity remain unverified.

## Fluorescence stitching and masking outputs

Both reviewer runners read the selected acquisition’s eight raw site TIFFs per fluorescence channel on each run. Each raw results directory contains `stitched/` for RFP, GFP, and DAPI maximum-z mosaics before background correction, and `masks/` for the corresponding background-corrected, masked intensity images. The supplied bright-field habitat mask is an input. Per-channel output names use underscores, for example `masks/<base>_w4SD_RFP_masked.TIF`. Use a fresh run directory when comparing revisions so older files in a reused output directory cannot be mistaken for current products.
