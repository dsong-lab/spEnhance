#!/bin/bash
set -euo pipefail









raw=false
if [[ "${1:-}" == --raw ]]; then
    raw=true
    shift
fi
if [[ "${1:-}" == -h || "${1:-}" == --help || $# -lt 2 ]]; then
    echo "Usage: bash $0 INPUT_DIRECTORY NEW_OUTPUT_DIRECTORY [UNI_TILING] [--uq]"
    echo "Raw inputs: bash $0 --raw INPUT_DIRECTORY NEW_OUTPUT_DIRECTORY [RAW_FILE_OPTIONS] [--uq]"
    echo "Raw options: --image, --rna-counts, --rna-locations, --radius-raw, --pixel-size-raw, --pixel-size"
    echo "--uq calibrates intervals for spot-sized local averages after RNA prediction."
    echo "Defaults: overlap-average UNI; vit,uni; GCN; 300 epochs; 1 state; seed 1; COUNTSPLIT_BACKEND=python."
    [[ "${1:-}" == -h || "${1:-}" == --help ]] && exit 0
    exit 2
fi

CODE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
input_dir=$1
output_dir=$2
shift 2
raw_args=()
uq_args=()
for arg in "$@"; do
    if [[ "$arg" == --uq ]]; then
        uq_args=(--uq)
    else
        raw_args+=("$arg")
    fi
done
uni_variant=${UNI_TILING:-overlap-average}
if [[ "$raw" == false ]]; then
    [[ ${#raw_args[@]} -le 1 ]] || { echo "Expected at most one UNI preset" >&2; exit 2; }
    uni_variant=${raw_args[0]:-$uni_variant}
fi

[[ "$uni_variant" != overlap ]] || uni_variant=overlap-hann
case "$uni_variant" in non-overlapping|overlap-average|overlap-hann|overlap-gaussian) ;; *) echo "Invalid UNI tiling preset" >&2; exit 2 ;; esac
[[ ! -e "$output_dir" && ! -L "$output_dir" ]] || { echo "Output already exists: $output_dir" >&2; exit 2; }


PYTHON=${PYTHON:-python3}
RSCRIPT=${RSCRIPT:-/usr/bin/Rscript}
countsplit_backend=${COUNTSPLIT_BACKEND:-python}
device=cuda
epochs=300
n_states=1
seed=1
n_genes=1000
cnts_train_name=cnts_train
cnts_val_name=cnts_val


export SPENHANCE_VIT_DIR=${SPENHANCE_VIT_DIR:-$CODE_DIR/checkpoints}
export HF_HOME=${HF_HOME:-$CODE_DIR/resources/huggingface}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}


export NNMF_RSCRIPT="$RSCRIPT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PYTHONPATH

PYTHON=$(command -v "$PYTHON")
case "$countsplit_backend" in
    python) ;;
    r) RSCRIPT=$(command -v "$RSCRIPT") || { echo "R count splitting requires Rscript" >&2; exit 2; } ;;
    *) echo "COUNTSPLIT_BACKEND must be python or r" >&2; exit 2 ;;
esac
input_dir=$(cd -- "$input_dir" && pwd)
output_dir=$("$PYTHON" -s -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$output_dir")
if [[ "$raw" == false ]]; then
    for name in he.jpg cnts.csv locs.csv radius.txt; do
        [[ -f "$input_dir/$name" ]] || { echo "Missing input: $input_dir/$name" >&2; exit 2; }
    done
fi
for name in vit256_small_dino.pth vit4k_xs_dino.pth; do
    [[ -f "$SPENHANCE_VIT_DIR/$name" ]] || { echo "Missing ViT weight: $SPENHANCE_VIT_DIR/$name" >&2; exit 2; }
done


mkdir -p -- "$(dirname -- "$output_dir")"
prefix="$output_dir/"
if [[ "$raw" == true ]]; then
    "$PYTHON" -s "$CODE_DIR/spenhance_inputs.py" "$input_dir" --output-dir "$output_dir" "${raw_args[@]}"
else
    mkdir -- "$output_dir"
    cp -p -- "$input_dir/he.jpg" "$input_dir/cnts.csv" "$input_dir/locs.csv" "$input_dir/radius.txt" "$prefix"
fi
cd -- "$CODE_DIR"
printf 'spEnhance: input=%s output=%s UNI=%s epochs=%s states=%s seed=%s\n' "$input_dir" "$prefix" "$uni_variant" "$epochs" "$n_states" "$seed"


"$PYTHON" -u -s extract_features_vit.py "$prefix" --device "$device"


"$PYTHON" -u -s select_genes.py --n-top "$n_genes" "${prefix}cnts.csv" "${prefix}gene-names.txt"
"$PYTHON" -u -s run_nnmf_clustering.py \
    --path "$prefix" --noSignatures 10 --k 5 --seed 123 --out "${prefix}features_py.csv"


"$PYTHON" -s - "$prefix" <<'PY'
from pathlib import Path
import json, sys
p = Path(sys.argv[1])
groups = json.loads((p / 'gene-names-group.txt').read_text())
(p / 'gene-names-selected.txt').write_text((p / 'gene-names.txt').read_text())
(p / 'gene-names.txt').write_text('\n'.join((gene for group in groups for gene in group)) + '\n')
PY


if [[ "$countsplit_backend" == python ]]; then
    "$PYTHON" -s generate_count_split.py "$prefix" "$cnts_train_name" "$cnts_val_name" "$seed"
else
    "$RSCRIPT" generate_count_split.R "$prefix" "$cnts_train_name" "$cnts_val_name" "$seed"
fi




"$PYTHON" -u -s extract_features_uni.py "$prefix" --device "$device" --seed "$seed" --uni-tiling "$uni_variant"


"$PYTHON" -u -s merge_feature.py "$prefix" --method pca


"$PYTHON" -u -s get_mask.py "${prefix}embeddings-hist-uni.pickle" "${prefix}mask-small.png"


cp -p -- "${prefix}embeddings-hist-merged.pickle" "${prefix}embeddings-combined.pickle"
"$PYTHON" -u -s check_inputs.py "$prefix" --features vit,uni \
    --train "${cnts_train_name}_seed_${seed}.csv" --val "${cnts_val_name}_seed_${seed}.csv"




"$PYTHON" -u -s - "$seed" "$countsplit_backend" spenhance_rna.py \
    "$prefix" \
    "${uq_args[@]}" \
    --cnts_train_name "${cnts_train_name}_seed_${seed}.csv" \
    --cnts_val_name "${cnts_val_name}_seed_${seed}.csv" \
    --features vit,uni \
    --graph-model gcn \
    --epochs "$epochs" \
    --device "$device" \
    --n_states "$n_states" <<'PY'
from pathlib import Path
import json, random, runpy, sys
import numpy as np
import torch
seed = int(sys.argv[1])
countsplit_backend = sys.argv[2]
sys.argv = sys.argv[3:]
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
(Path(sys.argv[1]) / 'command_configuration.json').write_text(json.dumps(dict(training_seed=seed, countsplit_backend=countsplit_backend, argv=sys.argv, torch=torch.__version__, matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_allow_tf32=torch.backends.cudnn.allow_tf32), indent=2))
runpy.run_path(sys.argv[0], run_name='__main__')
PY


"$PYTHON" -u -s summarize_baseline.py "$prefix"


"$PYTHON" -u -s plot_imputed.py "$prefix" Prediction_val_baseline/cnts-super
"$PYTHON" -u -s plot_spots.py "$prefix"

printf 'true\n' > "${prefix}commands_pipeline_complete"
echo "spEnhance complete: ${prefix}Prediction_val_baseline/cnts-super/"


