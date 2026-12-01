# AI helper materials

These materials provide repository context for Codex and other AI assistants. They are supporting documentation, not the reviewer-facing instructions; the reviewer workflow is documented in the repository `README.md`.

## Contents

- `activity_replicate_comparison/`: generated inventories and summaries that show why the short-term and long-term data downloads need separate discovery logic.
- `questions/`: running questions about the reviewer implementation, analysis behavior, and follow-up work.
- `codex_reviewer_workflow.md`: concise decision guide for work on the two reviewer runners.
- `../docs/file_category_provenance.md`: source-versus-generated filename-category guide for the downloaded data, runner processing, and 1.3.1 analysis products.
- `../docs/reviewer_workflow_parity.md`: implementation map and test evidence for the historical-to-runner scientific core.

## Maintenance

Keep questions factual and tied to a file, workflow decision, or scientific assumption. Record answers or resolved decisions alongside the question when they become known. Do not place downloaded experimental data, credentials, or data-hosting access details in this directory.

## Rep7 input troubleshooting (2026-10-22)

The inspected cluster package stores all 30 rep7 masks in
`Activity_1.3_rep7/Activity_1.3_rep7_masks/`, inside the replicate directory
alongside the acquisition folders. It is not a sibling of the replicate
directory. All 30 masks pair with acquisitions containing the expected
24 fluorescence tiles (720 tile paths total).
The existing `validate_raw_dimensions` check also passed on those 30 masks
and 720 tiles. Current rep1–rep3 discovery, with metadata validation and the
historical skip, returned 18, 18, and 17 samples respectively. No real-data
processing outputs were written; fluorescence pixel payloads were not decoded.

The October package used irregular names for three Nag masks. The current package and CLI use the corrected series-1 names documented below.
Discovery must keep the mask path separate from its acquisition tile path,
reject missing or duplicate masks, and preserve the rep1–rep3 metadata checks.
Use the direct rep7 directory when its parent also contains rep1–rep3.

The stash review found that output protection, TIFF dimension validation,
the rep3 historical skip, and the 1.3.1 `run_manifest.json` already existed.
Keep those implementations and the scientific-parity tests. The stashed
`run_record.json` is not part of the integrated change; 1.3.2 still has no
run manifest. Discovery coverage alone does not establish TIFF pixel validity
or numerical parity with the historical analysis.

## Fluorescence stitching and masking outputs

Both reviewer runners read the selected acquisition’s eight raw site TIFFs per fluorescence channel on each run. Each raw results directory contains `stitched/` for RFP, GFP, and DAPI maximum-z mosaics before background correction, and `masks/` for the corresponding background-corrected, masked intensity images. The supplied bright-field habitat mask is an input. Per-channel output names use underscores, for example `masks/<base>_w4SD_RFP_masked.TIF`. Use a fresh run directory when comparing revisions so older files in a reused output directory cannot be mistaken for current products.

The December 1, 2026 rep7 filename listing supersedes the October observations for the current remote layout. The TP5, TP8, and TP9 Nag masks now all end in `_Nag_1_w1SD_BF_stitched_mask.tif`. The listing contains 30 masks in `Activity_1.3_rep7_masks/` and 30 bright-field mosaics in `Activity_1.3_rep7_stitched/`. All 720 selected series-1 fluorescence tile paths also occur in the retained inventory. Replaying discovery against empty files named from the new listing paired 30 acquisitions with all 720 tiles. This check covers paths only.
