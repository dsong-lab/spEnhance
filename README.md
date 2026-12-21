# spEnhance

spEnhance reconstructs spatial molecular expression from histology and spatial
molecular measurements. It supports RNA enhancement, RNA with protein or
metabolite co-enhancement, RNA-ATAC modeling, isoform/APA enhancement, and
cell-type prediction.

```text
Histology + registered molecular observations
    → histology features + optional single-cell reference expression features
    → spatial graph learning
    → spatial molecular maps
```

## Choose a branch

All branches use the shared image and geometry files:
`"he-raw.png"`, `"radius-raw.txt"`, `"pixel-size-raw.txt"`, and `"pixel-size.txt"`.
Each modality has its own `"cnts.csv"` and `"locs-raw.csv"`. These are default
names that can be overridden with file-path arguments. The directory prefixes
below distinguish modalities; use the corresponding arguments to specify their
locations.

| Branch | Molecular input files |
| --- | --- |
| RNA | `"rna/cnts.csv"`, `"rna/locs-raw.csv"` |
| RNA + protein | `"rna/cnts.csv"`, `"rna/locs-raw.csv"`, `"protein/cnts.csv"`, `"protein/locs-raw.csv"` |
| RNA + metabolite | `"rna/cnts.csv"`, `"rna/locs-raw.csv"`, `"metabolite/cnts.csv"`, `"metabolite/locs-raw.csv"` |
| RNA + ATAC | `"rna/cnts.csv"`, `"rna/locs-raw.csv"`, `"atac/cnts.csv"`, `"atac/locs-raw.csv"` |
| Isoform / APA | `"rna/cnts.csv"`, `"rna/locs-raw.csv"`, `"isoform/cnts.csv"` or `"apa/cnts.csv"`, the corresponding `"locs-raw.csv"`, `"feature_to_gene.tsv"` |
| Cell-type prediction | `"rna/cnts.csv"`, `"rna/locs-raw.csv"`, `"reference.h5ad"` |

Use `run_final.sh prepare-inputs` to map custom raw files into a new working
directory and rescale the image, coordinates, and radius. This step does not
split counts, extract features, or train a model. The RNA quick start includes
all subsequent steps. Additional preparation requirements for each branch are described in its workflow section. RNA-ATAC
requires a simulated-count profile and registered geometry.

Paths may be absolute or relative to the input directory. File extensions do
not determine modality: the argument does. Count and location tables must
contain CSV data even when their filenames have another extension.

```bash
bash run_final.sh prepare-inputs /data/sample --output-dir /data/prepared \
  --image "H and E.png" \
  --rna-counts RNA.csv --rna-locations RNA.location \
  --protein-counts Proteins.csv --protein-locations Proteins.location \
  --radius-raw radius-raw.txt --pixel-size-raw pixel-size-raw.txt \
  --pixel-size pixel-size.txt
```

The same preparation command accepts `--metabolite-counts`/`--metabolite-locations`,
`--atac-counts`/`--atac-locations`, `--isoform-counts`/`--isoform-locations`, and
`--apa-counts`/`--apa-locations`. Specify both files for each additional modality.
RNA files default to `cnts.csv` and `locs-raw.csv` relative to the input directory.
No folder names or modality-specific filenames are inferred.

Models use histology features, optionally supplemented with expression features
extracted from a single-cell reference. Spatial molecular measurements provide
the training targets. The RNA branch supports both image-based preparation and
training from precomputed features.

All source files are in the repository root. `run_final.sh --modality ...`
selects a model workflow. `run_spEnhance_commands.sh` includes upstream
histology-only RNA preparation; `core_pipeline.py` includes the reference route.

## Installation

Use Python 3.11 on Linux with PyTorch and torchvision builds compatible with
your CUDA driver.

After installing PyTorch and torchvision, install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

RNA-ATAC also uses the dependencies in `requirements-atac.txt`. Count splitting
uses Python by default. For optional R count splitting or RCTD, install the
corresponding packages listed in `requirements-r.txt`.

Configure your interpreter and image-model resources:

```bash
export PYTHON=/absolute/environment/bin/python
export SPENHANCE_VIT_DIR=/data/weights/hipt
export HF_HOME=/data/model_cache
export RSCRIPT=/usr/bin/Rscript  # optional for Python workflows
```

`SPENHANCE_VIT_DIR` contains `vit256_small_dino.pth` and `vit4k_xs_dino.pth`.
UNI requires access to the pretrained model and a populated Hugging Face cache.
Configure credentials through your environment or Hugging Face login. Weights
and credentials are not distributed with this source release.

GPU execution is recommended for feature extraction and model training.

## Quick start: RNA branch

Start from `he-raw.png`, `cnts.csv`, `locs-raw.csv`, `radius-raw.txt`,
`pixel-size-raw.txt`, and `pixel-size.txt`:

```bash
bash run_spEnhance_commands.sh --raw /data/rna_input /data/rna_run
```

Custom raw files use the same arguments as `prepare-inputs`:

```bash
bash run_spEnhance_commands.sh --raw /data/sample /data/rna_run \
  --image HNE.png --rna-counts RNA.csv --rna-locations RNA.location \
  --radius-raw radius.dat --pixel-size-raw image-spacing.txt \
  --pixel-size target-resolution.txt
```

Set `UNI_TILING` to select a different feature extraction preset.

### Starting from prepared inputs

This example uses histology features without a single-cell reference.

For preprocessed images and coordinates, prepare the following files:

```text
rna_input/
    he.jpg
    cnts.csv
    locs.csv
    radius.txt
```

Run feature extraction, gene grouping, count splitting, training, and prediction:

```bash
bash run_spEnhance_commands.sh /data/rna_input /data/rna_run overlap-average
```

This command uses 300 epochs, one model state, seed 1, and CUDA. Its input image
and coordinates are already prepared in the same image coordinate system; it
does not perform raw-image rescaling. The output directory is a new experiment
workspace. Edit the script's training settings when a different configuration
is needed.

To run the same RNA branch with existing features and a frozen count split:

```bash
bash run_final.sh --modality rna /data/rna_work/ \
  --rna-train cnts_train_seed_1.csv \
  --rna-val cnts_val_seed_1.csv \
  --features vit,uni --graph-model gcn \
  --epochs 300 --n_states 1 --device cuda
```

The RNA training command writes results into its working directory. Use a
separate working directory for each experiment.

### RNA uncertainty quantification

Uncertainty quantification (UQ) adds a prediction interval for each gene's
**mean expression within a spot-sized circle** centered at each grid point.
Wider intervals indicate greater uncertainty in that local mean. The original
pixel-level predictions in `Prediction_val_baseline/cnts-super/` stay unchanged.

Append `--uq` to an RNA training command or run UQ on saved predictions
without retraining. Choose one of the following commands.

```bash
# New RNA run with UQ
bash run_spEnhance_commands.sh --raw /data/rna_input /data/rna_run --uq

# Existing RNA run
bash run_final.sh uq /data/rna_run
```

For saved predictions, keep the original validation counts, spot locations,
radius, image and tissue mask in the run directory. If `uq/` already exists,
pass `--output-dir /data/rna_run/uq_new` to the second command.

spEnhance sums predicted counts within each measured spot and compares those
sums with validation counts to calibrate the intervals. The nominal 95% level
applies to spot totals. It does not guarantee 95% coverage for individual pixels.

By default, spEnhance writes the following files under `/data/rna_run/uq/`.

| File | Contents |
| --- | --- |
| `example_maps/<gene>_circular_local_maps.npz` | One NumPy archive per calibrated gene with the local mean (`local_prediction`), interval bounds (`lower`, `upper`) and tissue mask (`tissue`). |
| `intervals_per_gene.csv` | Per-gene coverage on spots held out from UQ calibration, median interval width and fraction of tissue locations with a positive lower bound. |
| `circular_calibration.csv`, `skipped_genes.csv` | Calibration parameters, spot counts and reasons for skipping genes. |
| `circular_kernel_geometry.csv`, `run_configuration.json` | Spot radius, number of grid pixels per circle, input paths and UQ settings. |

In `intervals_per_gene.csv`, a `heldout_spot_coverage` of 0.93 means that 93%
of the spot counts reserved for evaluation fell within their intervals.
In each gene's archive, `selected` marks locations where `lower > 0`. Use
`tissue & selected` to restrict those locations to tissue.

## Input formats

### Shared raw inputs

| File | Contents |
| --- | --- |
| `"he-raw.png"` | Original H&E image. |
| `"cnts.csv"` | Modality-specific molecular counts; rows are observations and columns are molecular features. |
| `"locs-raw.csv"` | Observation IDs and their `x`, `y` coordinates in the original H&E image, in pixels. |
| `"radius-raw.txt"` | Observation radius in original-image pixels. |
| `"pixel-size-raw.txt"` | Original H&E pixel size, in micrometers per pixel. |
| `"pixel-size.txt"` | Desired enhancement resolution, in micrometers per output pixel. |

Provide one counts table and one location table for each modality. All locations
refer to the same H&E coordinate system. The shared preparation command and
RNA-protein/metabolite model use one radius for all modalities. Datasets with
different observation footprints require a separate geometry adaptation.

The model grid has a 16-image-pixel stride. The raw-input entry point therefore
uses `target resolution / 16` as the internal image pixel size. It stores this
internal value in the working directory's `pixel-size.txt`, preserves the target
in `output-pixel-size.txt`, and records source paths, hashes, and both scales in
`input_manifest.json`. Existing prepared inputs are not rescaled.

The reference pipeline accepts the same raw-file arguments, using
`--pixel-size-file` for the target-resolution file. Its numeric
`--pixel-size` option specifies processed-image micrometers per pixel. Without
either option it reads the input `pixel-size.txt`; if that file is absent, the
default image pixel size is 0.5 micrometers (8-micrometer output spacing).

### Molecular tables and coordinates

Molecular CSV files have a header, spot IDs in the first column, and one molecular
feature per remaining column:

```csv
spot_id,GeneA,GeneB
spot_001,12,3
spot_002,4,9
```

Coordinate tables use image-pixel `x` and `y` values:

```csv
spot_id,x,y
spot_001,128,256
spot_002,384,256
```

For RNA and isoform/APA inputs, observation IDs and row order match their coordinate
tables. Multimodal inputs are aligned by the workflow's ID mapping. The `paired`
sampling mode requires matching observations across modalities.
`radius.txt` contains the spot radius in pixels at the same image scale.

Feature-group files contain a JSON list of lists:

```json
[["GeneA", "GeneB"], ["GeneC"]]
```

Flattened group order determines model-head and output order. Histology embedding
pickles contain named channel-first arrays (`channels × height × width`).

### Intermediate files

Preprocessing produces rescaled images and coordinates, TRAIN/VAL count tables,
feature groups, histology embeddings, and branch-specific geometry. These are
intermediate files, not additional raw inputs in the table above.

Isoform/APA mappings use columns `feature_id,gene_id`. Supply full molecular
identifiers rather than inferring parent genes from ambiguous feature names.
The optional single-cell reference is supplied as `"reference.h5ad"`.

The raw preparation output uses stable internal names:

| Input role | Prepared count file | Prepared location file |
| --- | --- | --- |
| RNA | `"cnts.csv"` | `"locs.csv"` and `"locs_RNA.csv"` |
| Protein | `"proteins.csv"` | `"locs_proteins.csv"` |
| Metabolite | `"metabolite.csv"` | `"locs_metabolite.csv"` |
| ATAC | `"atac.csv"` | `"locs_atac.csv"` |
| Isoform | `"isoform.csv"` | `"locs_isoform.csv"` |
| APA | `"apa.csv"` | `"locs_apa.csv"` |

Only explicitly supplied additional modalities are written. Count tables remain
unsplit and unnormalized. The shared prepared image and radius are `"he.jpg"`
and `"radius.txt"`. These filenames do not rename or modify the source files.

### Custom prepared files

| Branch | Count/target arguments | Coordinate arguments |
| --- | --- | --- |
| RNA | `--rna-train`, `--rna-val` | `--rna-locations` |
| RNA + protein/metabolite | `--rna-train`, `--rna-val`, `--modality-train`, `--modality-val` | `--rna-locations`, `--modality-locations` |
| Isoform / APA preparation | `--feature-train`, `--feature-val` | `--feature-locations` |
| Cell-type prediction | `--celltype-targets` | `--celltype-locations` |

These paths refer to prepared tables and coordinates at the processed image
scale, not raw-image coordinates. Each entry point also accepts `--image`,
`--embeddings`, and `--radius`. The reference pipeline also accepts
these RNA file selectors in `--mode prepared`, copying external TRAIN/VAL files
to its canonical working filenames.
RNA-ATAC uses its prepared bundle through `--prepared` and its feature and
geometry directories through `--features` and `--geometry`.

## UNI tiling

| Preset | Tile size | Stride | Fusion |
| --- | --- | --- | --- |
| `non-overlapping` | 224 pixels | 224 pixels | One contribution per token |
| `overlap-average` **(default)** | 224 pixels | 112 pixels | Equal-weight average |
| `overlap-hann` | 224 pixels | 112 pixels | Hann weights, minimum 0.05 |
| `overlap-gaussian` | 224 pixels | 112 pixels | Gaussian weights, sigma 3.5 tokens |

```bash
"$PYTHON" extract_features_uni.py /data/work/ \
  --uni-tiling overlap-average --device cuda
```

All presets return features on a 16-image-pixel token grid. Physical resolution
therefore depends on the image pixel size. Changing a preset requires regenerating
its dependent features and training the model with that preprocessing.

## RNA with protein or metabolite

```bash
bash run_final.sh --modality protein /data/protein_input \
  --output-dir /data/protein_run --features vit,uni \
  --sampling paired --epochs 300 --n_states 1 --seed 1 --device cuda
```

Protein defaults use `proteins_train_seed_1.csv`, `proteins_val_seed_1.csv`,
`locs_proteins.csv`, and `protein-names-group.txt`. RNA defaults use
`cnts_train_seed_1.csv`, `cnts_val_seed_1.csv`, `locs_RNA.csv`, and
`gene-names-group.txt`.

For metabolites, select `--modality metabolite` and specify the second-modality
filenames with `--modality-train`, `--modality-val`,
`--modality-locations`, and `--modality-groups`. Select `independent-cycle`
when modalities have different registered observations. The second-modality loss
can be `mse` or `huber`. These interfaces consume existing TRAIN/VAL inputs and
do not generate a validation split for continuous intensities.

## Isoform and APA

Prepare the feature cache, then train the gene/usage stages and calibrate:

```bash
bash run_final.sh --modality isoform prepare \
  --input-dir /data/isoform_input \
  --groups /data/isoform_input/groups.json \
  --mapping /data/isoform_input/feature_to_gene.tsv \
  --output-dir /data/isoform_cache

bash run_final.sh --modality isoform run \
  --cache /data/isoform_cache --output-dir /data/isoform_run \
  --gene-epochs 30 --usage-epochs 30 --calibration-epochs 30 \
  --batch-size 16 --n_states 1 --seed 1 --device cuda
```

Use `--modality apa` with an APA site-to-gene mapping for the APA workflow.
Both routes use `spEnhanceIsoform`, predicting gene expression multiplied by
within-gene feature usage. `prepare` consumes existing histology features and
count splits; it does not extract image features.

Inference with an existing calibrated model:

```bash
bash run_final.sh --modality isoform predict \
  --checkpoint /data/isoform_run/calibration/inference.ckpt \
  --histology-npy /data/new_slide/histology.npy \
  --output-dir /data/isoform_prediction --device cuda
```

## RNA with ATAC

Extract histology-only features:

```bash
"$PYTHON" extract_features_atac_histology.py \
  --image /data/atac/he.png --vit-weights-dir "$SPENHANCE_VIT_DIR" \
  --output-dir /data/atac/features \
  --uni-tiling overlap-average --device cuda
```

Import prepared observations with the simulated-count profile:

```bash
bash run_final.sh --modality rna-atac prepare \
  --source-prepared /data/atac/source_prepared \
  --output-dir /data/atac/prepared
```

Run RNA training, ATAC adaptation, spatial recovery, and export:

```bash
bash run_final.sh --modality rna-atac run \
  --prepared /data/atac/prepared --features /data/atac/features \
  --geometry /data/atac/geometry --output-dir /data/atac/run \
  --rna-epochs 250 --atac-epochs 300 \
  --batch-size 128 --states 1 --seed 11 --device cuda
```

The prepared source contains observation arrays, feature identities, scaling
parameters, and a manifest. Supply registered geometry separately. Stage B uses
early stopping, so `--atac-epochs` is an upper limit.
Add `--checkpoint /data/model/B/best.ckpt` to `run` to skip training.

## Optional single-cell reference expression features

```bash
"$PYTHON" core_pipeline.py /data/raw_input \
  --output-dir /data/reference_run --mode full \
  --reference /data/reference.h5ad --reference-backend python \
  --qmat /data/qmat.npz --vit-weights-dir "$SPENHANCE_VIT_DIR" \
  --uni-tiling overlap-average --epochs 300 --n-states 1 \
  --celltype-epochs 100 --celltype-states 1 --device cuda
```

This route adds RCTD deconvolution, cell-type prediction, and reference feature
assignment. To train only the cell-type model from prepared compositions:

```bash
bash run_final.sh --modality celltype /data/celltype_work/ \
  --epochs 300 --n_states 1 --device cuda
```

## Outputs and interpretation

| Workflow | Main expression output |
| --- | --- |
| RNA | `Prediction_val_baseline/cnts-super/<gene>.pickle` |
| Protein/metabolite | `Prediction_val_transcript_<modality>_bimodal_input/{transcript,<modality>}/cnts-super/` |
| Isoform/APA | `prediction/cnts-super/<feature_id>.pickle` |
| RNA-ATAC | `expression/native8/{rna,atac}_expression.npy` |
| Cell-type prediction | `Cell_proportion/cnts-super/<cell_type>.pickle` |

RNA, protein/metabolite, and isoform/APA outputs follow their workflow-specific
inverse scaling and disk-size conversion. RNA-ATAC native8 maps are spot-equivalent
full-depth intensities sampled on an 8-micron grid, not counts per 8-micron bin.

RNA uses normalized spot-mean MSE with separate TRAIN/VAL min-max statistics.
Protein/metabolite also defaults to separate VAL normalization; use
`--val-normalization train` to select TRAIN statistics. RNA multi-state
inference exports the first state's expression map. Saved cell-type
maps include output scaling; they are not raw softmax probabilities.
Count-split validation measures reconstruction within the sampled specimen;
it is not independent biological replication.

## Single-script workflow examples

The companion `run_workflow.sh` exposes one action per invocation. Set its paths
at the top or pass environment variables. Additional CLI arguments are forwarded
to the selected entry point:

```bash
REPO=/path/to/spEnhance INPUT_DIR=/data/rna_work \
  bash run_workflow.sh rna

REPO=/path/to/spEnhance INPUT_DIR=/data/protein_input \
  OUTPUT_DIR=/data/protein_run bash run_workflow.sh protein

REPO=/path/to/spEnhance INPUT_DIR=/data/raw OUTPUT_DIR=/data/new_run \
  bash run_workflow.sh rna-raw --rna-counts RNA.csv --rna-locations RNA.location

bash run_workflow.sh help
```

Each invocation runs one selected action. The `rna` and `celltype` actions write
to `INPUT_DIR`; other model actions write to `OUTPUT_DIR`. `rna-raw` and
`rna-full` use 300 epochs, one state, seed 1, and CUDA. The direct RNA/CellType
training commands do not expose a model-seed parameter. For the reference
pipeline, `SEED` controls count splitting.

## Example data

[RNA example data are available on Figshare](https://doi.org/10.6084/m9.figshare.30827999).
Prepare the files according to the input requirements for the selected workflow.

## Third-party notices

Third-party attribution and applicable notices are provided in
[`THIRD_PARTY.txt`](THIRD_PARTY.txt). The accompanying Apache 2.0 license text is
provided in [`LICENSE-Apache-2.0.txt`](LICENSE-Apache-2.0.txt).
