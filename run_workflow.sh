#!/usr/bin/env bash
set -euo pipefail

ACTION=${1:-help}
if [[ $# -gt 0 ]]; then shift; fi
REPO=${REPO:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}
PYTHON=${PYTHON:-python3}
INPUT_DIR=${INPUT_DIR:-/data/input}
OUTPUT_DIR=${OUTPUT_DIR:-/data/new_run}
CACHE_DIR=${CACHE_DIR:-/data/cache}
FEATURE_DIR=${FEATURE_DIR:-/data/features}
PREPARED_DIR=${PREPARED_DIR:-/data/prepared}
SOURCE_PREPARED_DIR=${SOURCE_PREPARED_DIR:-/data/source_prepared}
GEOMETRY_DIR=${GEOMETRY_DIR:-/data/geometry}
CHECKPOINT=${CHECKPOINT:-/data/model/inference.ckpt}
GROUPS_FILE=${GROUPS_FILE:-$INPUT_DIR/groups.json}
MAPPING_FILE=${MAPPING_FILE:-$INPUT_DIR/feature_to_gene.tsv}
HISTOLOGY_NPY=${HISTOLOGY_NPY:-$INPUT_DIR/histology.npy}
IMAGE=${IMAGE:-$INPUT_DIR/he.png}
REFERENCE=${REFERENCE:-/data/reference.h5ad}
QMAT=${QMAT:-/data/qmat.npz}
DEVICE=${DEVICE:-cuda}
UNI_TILING=${UNI_TILING:-overlap-average}
if [[ "$ACTION" == rna-benchmark ]]; then
    EPOCHS=${EPOCHS:-400}
else
    EPOCHS=${EPOCHS:-300}
fi
STATES=${STATES:-1}
SEED=${SEED:-1}
GENE_EPOCHS=${GENE_EPOCHS:-30}
USAGE_EPOCHS=${USAGE_EPOCHS:-30}
CALIBRATION_EPOCHS=${CALIBRATION_EPOCHS:-30}
RNA_EPOCHS=${RNA_EPOCHS:-250}
ATAC_EPOCHS=${ATAC_EPOCHS:-300}
ATAC_SEED=${ATAC_SEED:-11}
SAMPLING=${SAMPLING:-paired}
VAL_NORMALIZATION=${VAL_NORMALIZATION:-separate}
MODALITY_LOSS=${MODALITY_LOSS:-mse}
export PYTHON
export SPENHANCE_VIT_DIR=${SPENHANCE_VIT_DIR:-/data/weights/hipt}
export HF_HOME=${HF_HOME:-/data/model_cache}
export RSCRIPT=${RSCRIPT:-/usr/bin/Rscript}

if [[ "$ACTION" == help || "$ACTION" == --help ]]; then
    printf '%s\n' \
      'Usage: bash run_workflow.sh ACTION [OPTIONS]' \
      'Actions:' \
      '  prepare-inputs, rna-raw, uni, rna-full, rna, rna-benchmark, uq, protein, metabolite, reference, celltype' \
      '  isoform-prepare, isoform-run, isoform-predict' \
      '  apa-prepare, apa-run, apa-predict' \
      '  atac-features, atac-prepare, atac-train, atac-run, atac-predict' \
      'Configure paths and parameters through environment variables; append workflow-specific CLI options.' \
      'One action runs per invocation. Existing RNA/CellType work directories receive their outputs.' \
      'rna-raw and rna-full use 300 epochs, one state, seed 1, and CUDA.'
    exit 0
fi

cd "$REPO"

case "$ACTION" in
    prepare-inputs)
        bash run_final.sh prepare-inputs "$INPUT_DIR" --output-dir "$OUTPUT_DIR" "$@"
        ;;
    rna-raw)
        UNI_TILING="$UNI_TILING" bash run_spEnhance_commands.sh --raw "$INPUT_DIR" "$OUTPUT_DIR" "$@"
        ;;
    uni)
        "$PYTHON" extract_features_uni.py "${INPUT_DIR%/}/" \
          --uni-tiling "$UNI_TILING" --device "$DEVICE" --seed "$SEED" "$@"
        ;;
    rna-full)
        bash run_spEnhance_commands.sh "$INPUT_DIR" "$OUTPUT_DIR" "$UNI_TILING" "$@"
        ;;
    uq)
        bash run_final.sh uq "$INPUT_DIR" --output-dir "$OUTPUT_DIR" "$@"
        ;;
    rna-benchmark)
        bash run_final.sh rna-benchmark "$INPUT_DIR" --output-dir "$OUTPUT_DIR" --device "$DEVICE" --epochs "$EPOCHS" "$@"
        ;;
    rna)
        bash run_final.sh --modality rna "${INPUT_DIR%/}/" \
          --rna-train cnts_train_seed_1.csv --rna-val cnts_val_seed_1.csv \
          --features vit,uni --graph-model gcn --epochs "$EPOCHS" \
          --n_states "$STATES" --device "$DEVICE" "$@"
        ;;
    protein)
        bash run_final.sh --modality protein "$INPUT_DIR" --output-dir "$OUTPUT_DIR" \
          --features vit,uni --sampling "$SAMPLING" --val-normalization "$VAL_NORMALIZATION" \
          --modality-loss "$MODALITY_LOSS" --epochs "$EPOCHS" --n_states "$STATES" \
          --seed "$SEED" --device "$DEVICE" "$@"
        ;;
    metabolite)
        bash run_final.sh --modality metabolite "$INPUT_DIR" --output-dir "$OUTPUT_DIR" \
          --features vit,uni --sampling "$SAMPLING" --val-normalization "$VAL_NORMALIZATION" \
          --modality-train metabolite_train.csv --modality-val metabolite_val.csv \
          --modality-locations locs_metabolite.csv --modality-groups metabolite_groups.json \
          --modality-loss "$MODALITY_LOSS" --epochs "$EPOCHS" --n_states "$STATES" \
          --seed "$SEED" --device "$DEVICE" "$@"
        ;;
    reference)
        "$PYTHON" core_pipeline.py "$INPUT_DIR" --output-dir "$OUTPUT_DIR" --mode full \
          --reference "$REFERENCE" --reference-backend python --qmat "$QMAT" \
          --vit-weights-dir "$SPENHANCE_VIT_DIR" --rscript "$RSCRIPT" \
          --uni-tiling "$UNI_TILING" --epochs "$EPOCHS" --n-states "$STATES" \
          --celltype-epochs 100 --celltype-states 1 --seed "$SEED" --device "$DEVICE" "$@"
        ;;
    celltype)
        bash run_final.sh --modality celltype "${INPUT_DIR%/}/" \
          --epochs "$EPOCHS" --n_states "$STATES" --device "$DEVICE" "$@"
        ;;
    isoform-prepare|apa-prepare)
        bash run_final.sh --modality "${ACTION%-prepare}" prepare \
          --input-dir "$INPUT_DIR" --groups "$GROUPS_FILE" --mapping "$MAPPING_FILE" \
          --output-dir "$CACHE_DIR" "$@"
        ;;
    isoform-run|apa-run)
        bash run_final.sh --modality "${ACTION%-run}" run --cache "$CACHE_DIR" \
          --output-dir "$OUTPUT_DIR" --gene-epochs "$GENE_EPOCHS" \
          --usage-epochs "$USAGE_EPOCHS" --calibration-epochs "$CALIBRATION_EPOCHS" \
          --batch-size 16 --n_states 1 --seed "$SEED" --device "$DEVICE" "$@"
        ;;
    isoform-predict|apa-predict)
        bash run_final.sh --modality "${ACTION%-predict}" predict \
          --checkpoint "$CHECKPOINT" --histology-npy "$HISTOLOGY_NPY" \
          --output-dir "$OUTPUT_DIR" --device "$DEVICE" "$@"
        ;;
    atac-features)
        "$PYTHON" extract_features_atac_histology.py --image "$IMAGE" \
          --vit-weights-dir "$SPENHANCE_VIT_DIR" --output-dir "$FEATURE_DIR" \
          --uni-tiling "$UNI_TILING" --seed "$SEED" --device "$DEVICE" "$@"
        ;;
    atac-prepare)
        bash run_final.sh --modality rna-atac prepare \
          --source-prepared "$SOURCE_PREPARED_DIR" --output-dir "$PREPARED_DIR" "$@"
        ;;
    atac-train)
        bash run_final.sh --modality rna-atac train \
          --prepared "$PREPARED_DIR" --features "$FEATURE_DIR" --output-dir "$OUTPUT_DIR" \
          --rna-epochs "$RNA_EPOCHS" --atac-epochs "$ATAC_EPOCHS" \
          --batch-size 128 --states 1 --seed "$ATAC_SEED" --device "$DEVICE" "$@"
        ;;
    atac-run)
        bash run_final.sh --modality rna-atac run \
          --prepared "$PREPARED_DIR" --features "$FEATURE_DIR" --geometry "$GEOMETRY_DIR" \
          --output-dir "$OUTPUT_DIR" --rna-epochs "$RNA_EPOCHS" --atac-epochs "$ATAC_EPOCHS" \
          --batch-size 128 --states 1 --seed "$ATAC_SEED" --device "$DEVICE" "$@"
        ;;
    atac-predict)
        bash run_final.sh --modality rna-atac run \
          --prepared "$PREPARED_DIR" --features "$FEATURE_DIR" --geometry "$GEOMETRY_DIR" \
          --checkpoint "$CHECKPOINT" --output-dir "$OUTPUT_DIR" --device "$DEVICE" "$@"
        ;;
    *)
        printf 'Unknown action: %s\n' "$ACTION" >&2
        exit 2
        ;;
esac
