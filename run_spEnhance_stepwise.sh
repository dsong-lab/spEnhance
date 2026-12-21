#!/usr/bin/env bash


set -euo pipefail
CODE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
RSCRIPT="${RSCRIPT:-Rscript}"
mode="${MODE:-full}"
device="${DEVICE:-cuda}"
uni_tiling="overlap-average"
epochs="${EPOCHS:-200}"
n_states="${N_STATES:-3}"
seed="${SEED:-1}"
countsplit_backend="${COUNTSPLIT_BACKEND:-python}"
pixel_size="${PIXEL_SIZE:-0.5}"
n_genes="${N_GENES:-1000}"
no_signatures="${NO_SIGNATURES:-10}"
gene_groups="${GENE_GROUPS:-5}"
celltype_epochs="${CELLTYPE_EPOCHS:-100}"
celltype_states="${CELLTYPE_STATES:-5}"
reference="${REFERENCE:-}"
reference_backend="${REFERENCE_BACKEND:-}"
reference_normalize="${REFERENCE_NORMALIZE:-celltype}"
expr_dim="${EXPR_DIM:-8}"
cell_type_col="${CELL_TYPE_COL:-celltype}"
qmat="${QMAT:-}"
vit_weights_dir="${SPENHANCE_VIT_DIR:-$CODE_DIR/checkpoints}"
cores="${CORES:-}"
train_name="${CNTS_TRAIN_NAME:-}"
val_name="${CNTS_VAL_NAME:-}"
stop_after=""
cluster=false
uq_args=()
dry_run=false
input_dir=""
output_dir=""

usage() {
    cat <<'HELP'
Usage: bash run_spEnhance_stepwise.sh INPUT --output-dir NEW_OUTPUT [options]

Directly calls each Python/R file, in the same order as core_pipeline.py.
  --mode full|prepared           full = raw image/counts; prepared = RNA inputs
  --epochs 200 --n-states 3 --device cuda|cpu
  --uni-tiling non-overlapping|overlap-average|overlap-hann|overlap-gaussian
  --seed 1                      Countsplit seed / prepared count filename selector
  --countsplit-backend python|r  Defaults to python, independent of RCTD
  --cnts-train-name FILE --cnts-val-name FILE
  --reference FILE --reference-backend python|r
  --qmat FILE                    Required for Python RCTD
  --vit-weights-dir DIR --rscript EXECUTABLE
  --pixel-size 0.5 --n-genes 1000 --no-signatures 10 --gene-groups 5
  --celltype-epochs 100 --celltype-states 5 --cell-type-col celltype
  --reference-normalize none|celltype|gene-sum --expr-dim 8 --cores N
  --cluster                     Optional clustering of reference embedding
  --uq                          Calibrate intervals for spot-sized local averages after RNA prediction
  --stop-after preprocess|histology|split|reference|check|train|plot
  --dry-run                     Print stage commands; no files or jobs created

INPUT is never written. NEW_OUTPUT must not exist. Python/R environments,
HIPT weights, UNI access/cache, reference and qmat are external dependencies.
Set PYTHON=/absolute/environment/bin/python for your isolated environment.
HELP
}
fail() { printf 'spEnhance: %s\n' "$*" >&2; exit 2; }
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry_run=true; shift ;;
        --cluster) cluster=true; shift ;;
        --uq) uq_args=(--uq); shift ;;
        --*)
            (($# >= 2)) || fail "Missing value for $1"
            key="$1"; value="$2"; shift 2
            case "$key" in
                --output-dir) output_dir="$value" ;;
                --mode) mode="$value" ;;
                --device) device="$value" ;;
                --uni-tiling) uni_tiling="$value" ;;
                --epochs) epochs="$value" ;;
                --n-states) n_states="$value" ;;
                --seed) seed="$value" ;;
                --countsplit-backend) countsplit_backend="$value" ;;
                --pixel-size) pixel_size="$value" ;;
                --n-genes) n_genes="$value" ;;
                --no-signatures) no_signatures="$value" ;;
                --gene-groups) gene_groups="$value" ;;
                --celltype-epochs) celltype_epochs="$value" ;;
                --celltype-states) celltype_states="$value" ;;
                --reference) reference="$value" ;;
                --reference-backend) reference_backend="$value" ;;
                --reference-normalize) reference_normalize="$value" ;;
                --expr-dim) expr_dim="$value" ;;
                --cell-type-col) cell_type_col="$value" ;;
                --qmat) qmat="$value" ;;
                --vit-weights-dir) vit_weights_dir="$value" ;;
                --cores) cores="$value" ;;
                --rscript) RSCRIPT="$value" ;;
                --cnts-train-name) train_name="$value" ;;
                --cnts-val-name) val_name="$value" ;;
                --stop-after) stop_after="$value" ;;
                *) fail "Unknown option: $key" ;;
            esac ;;
        *) [[ -z "$input_dir" ]] || fail "Unexpected argument: $1"
           input_dir="$1"; shift ;;
    esac
done
[[ -n "$input_dir" && -n "$output_dir" ]] || { usage >&2; exit 2; }
[[ "$mode" == full || "$mode" == prepared ]] || fail 'Mode must be full or prepared'
case "$uni_tiling" in non-overlapping|overlap-average|overlap-hann|overlap-gaussian) ;; *) fail "Invalid UNI tiling mode" ;; esac
[[ "$device" == cuda || "$device" == cpu ]] || fail 'Device must be cuda or cpu'
case "$stop_after" in
    ''|preprocess|histology|split|reference|check|train|plot) ;;
    *) fail "Unknown stop stage: $stop_after" ;;
esac
if [[ "$mode" == prepared ]]; then
    case "$stop_after" in
        preprocess|histology|split|reference) fail 'Prepared mode starts at check' ;;
    esac
fi
for number in "$epochs" "$n_states" "$celltype_epochs" "$celltype_states" \
    "$expr_dim" "$n_genes" "$no_signatures" "$gene_groups"; do
    [[ "$number" =~ ^[1-9][0-9]*$ ]] || fail "Expected positive integer: $number"
done
[[ "$seed" =~ ^(0|[1-9][0-9]*)$ ]] || fail 'Seed must be a nonnegative integer'
[[ "$countsplit_backend" == python || "$countsplit_backend" == r ]] || fail 'Countsplit backend must be python or r'
PYTHON="$(command -v "$PYTHON")" || fail 'Python executable not found'

absolute() { "$PYTHON" -s -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1"; }

PYTHON="$("$PYTHON" -s -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$PYTHON")"
input_dir="$(absolute "$input_dir")"
output_dir="$(absolute "$output_dir")"
vit_weights_dir="$(absolute "$vit_weights_dir")"
[[ -z "$reference" ]] || reference="$(absolute "$reference")"
[[ -z "$qmat" ]] || qmat="$(absolute "$qmat")"
[[ -d "$input_dir" ]] || fail "Input directory is absent: $input_dir"
[[ ! -e "$output_dir" && ! -L "$output_dir" ]] || fail "Output already exists: $output_dir"
"$PYTHON" -s -c 'import math,sys; x=float(sys.argv[1]); assert math.isfinite(x) and x>0, "Positive finite pixel size required"' "$pixel_size"
train_name="${train_name:-cnts_train_seed_${seed}.csv}"
val_name="${val_name:-cnts_val_seed_${seed}.csv}"
[[ "$train_name" != "$val_name" ]] || fail 'Train and validation names must differ'
for name in "$train_name" "$val_name"; do
    [[ "$name" != */* && "$name" != . && "$name" != .. ]] || fail 'Count names must be basenames'
    if [[ "$mode" == full ]]; then
        [[ "$name" == *_seed_"${seed}".csv ]] || fail 'Full count names must end in _seed_<seed>.csv'
    fi
done
needs_histology=false; needs_split=false; needs_reference=false
if [[ "$mode" == full && "$stop_after" != preprocess ]]; then
    needs_histology=true
    if [[ "$stop_after" != histology ]]; then
        needs_split=true
        [[ "$stop_after" == split ]] || needs_reference=true
    fi
fi
if $needs_reference; then
    [[ -n "$reference" ]] || fail 'Reference stages require --reference'
    case "$reference_backend" in
        python) [[ -n "$qmat" ]] || fail 'Python RCTD requires --qmat' ;;
        r) [[ "$cell_type_col" == celltype ]] || fail 'R backend expects metadata celltype' ;;
        *) fail 'Reference stages require --reference-backend python|r' ;;
    esac
fi
case "$reference_normalize" in
    none|celltype|gene-sum) ;;
    *) fail 'Reference NMF supports none, celltype or gene-sum normalization' ;;
esac
if [[ -z "$cores" ]]; then
    cores=8; [[ "$reference_backend" != r ]] || cores=4
fi
r_scope=none
if $needs_split && [[ "$countsplit_backend" == r ]]; then r_scope=countsplit; fi
if $needs_reference && [[ "$reference_backend" == r ]]; then
    if [[ "$r_scope" == countsplit ]]; then r_scope=all; else r_scope=rctd; fi
fi
[[ "$cores" =~ ^[1-9][0-9]*$ ]] || fail 'Cores must be a positive integer'
if ! $dry_run; then
    if $needs_histology; then
        for name in vit256_small_dino.pth vit4k_xs_dino.pth; do
            [[ -f "$vit_weights_dir/$name" ]] || fail "Missing ViT weight: $vit_weights_dir/$name"
        done
    fi
    if $needs_reference; then
        [[ -f "$reference" ]] || fail "Reference absent: $reference"
        if [[ "$reference_backend" == python && ! -f "$qmat" ]]; then
            "$PYTHON" -s - "$CODE_DIR/qmat_resources.json" "$qmat" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[2])
for entry in json.loads(pathlib.Path(sys.argv[1]).read_text()):
    part = p.parent / entry['name'].replace('qmat_', p.stem + '_', 1)
    if not part.is_file():
        raise FileNotFoundError(part)
PY
        fi
    fi
    if [[ "$r_scope" != none ]]; then
        RSCRIPT="$(command -v "$RSCRIPT")" || fail "Rscript not found: $RSCRIPT"
        RSCRIPT="$(absolute "$RSCRIPT")"
    fi
    if $cluster && [[ "$mode" == prepared ]]; then
        [[ -f "$input_dir/embeddings-gene.pickle" ]] || fail 'Cluster requires embeddings-gene.pickle'
    fi
fi

prefix="${output_dir}/"
unset PYTHONPATH
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export NNMF_RSCRIPT="$RSCRIPT" SPENHANCE_VIT_DIR="$vit_weights_dir"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$output_dir/.matplotlib}"
py=("$PYTHON" -s)
current_stage=setup
finish() {
    result=$?
    trap - EXIT
    printf '%s\n' "$result" > "$output_dir/exit_code"
    date -u '+%Y-%m-%dT%H:%M:%SZ' > "$output_dir/finished_at"
    if ((result)); then
        printf 'spEnhance failed during %s; see %s/pipeline.log\n' "$current_stage" "$output_dir" >&2
    fi
    exit "$result"
}
if ! $dry_run; then
    mkdir -p -- "$(dirname -- "$output_dir")"
    mkdir -- "$output_dir"
    trap finish EXIT
    cd -- "$output_dir"
    printf '#!/usr/bin/env bash\n# Command record; use the pipeline entry for a new experiment.\nset -euo pipefail\ncd -- %q\n' "$output_dir" > commands.sh
    printf 'unset PYTHONPATH\nexport PYTHONNOUSERSITE=1 MPLBACKEND=Agg\nexport NNMF_RSCRIPT=%q SPENHANCE_VIT_DIR=%q MPLCONFIGDIR=%q\n' \
        "$RSCRIPT" "$SPENHANCE_VIT_DIR" "$MPLCONFIGDIR" >> commands.sh
    printf 'stage\tstarted_utc\tfinished_utc\texit_code\n' > stages.tsv

    "${py[@]}" - "$CODE_DIR" "$input_dir" "$mode" "$epochs" "$n_states" "$seed" \
        "$device" "$reference" "$reference_backend" "$qmat" "$vit_weights_dir" \
        "$pixel_size" "$train_name" "$val_name" "$stop_after" "$cores" "$n_genes" \
        "$no_signatures" "$gene_groups" "$celltype_epochs" "$celltype_states" \
        "$cell_type_col" "$reference_normalize" "$expr_dim" "$cluster" "$RSCRIPT" "$uni_tiling" "$countsplit_backend" "${uq_args[@]}" <<'PY'
import datetime, hashlib, json, pathlib, platform, sys
keys = ['code_dir', 'input_dir', 'mode', 'epochs', 'n_states', 'countsplit_seed', 'device', 'reference', 'reference_backend', 'qmat', 'vit_weights_dir', 'pixel_size', 'train_name', 'val_name', 'stop_after', 'cores', 'n_genes', 'no_signatures', 'gene_groups', 'celltype_epochs', 'celltype_states', 'cell_type_col', 'reference_normalize', 'expr_dim', 'cluster', 'rscript', 'uni_tiling']
config = dict(zip(keys + ['countsplit_backend'], sys.argv[1:]))
config['uq'] = sys.argv[-1] == '--uq'
code = pathlib.Path(config['code_dir'])
hashes = {str(p.relative_to(code)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
pathlib.Path('stepwise_manifest.json').write_text(json.dumps({'model_name': 'spEnhance', 'entry': 'run_spEnhance_stepwise.sh', 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'configuration': config, 'python': sys.executable, 'platform': platform.platform(), 'training_seed': 'not explicitly set by the RNA training entry point', 'code_sha256': hashes, 'commands': 'commands.sh', 'stage_status': 'stages.tsv'}, indent=2))
PY
fi
run() {
    current_stage="$1"; shift
    printf '\n[%s] ' "$current_stage"; printf '%q ' "$@"; printf '\n'
    if ! $dry_run; then
        printf '%q ' "$@" >> commands.sh; printf '\n' >> commands.sh
        started="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
        rc=0
        "$@" 2>&1 | tee -a pipeline.log || rc=$?
        printf '%s\t%s\t%s\t%s\n' "$current_stage" "$started" \
            "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$rc" >> stages.tsv
        ((rc == 0)) || exit "$rc"
    fi
}
copy_input() {
    local name="$1"
    current_stage=copy_inputs
    if $dry_run; then
        printf 'COPY %q -> %q\n' "$input_dir/$name" "$output_dir/$name"
    else
        [[ -f "$input_dir/$name" ]] || fail "Missing input: $input_dir/$name"
        cp -p -- "$input_dir/$name" "$output_dir/$name"
        "${py[@]}" - "$CODE_DIR" "$input_dir/$name" "$output_dir/$name" <<'PY'
import json, sys
code, src, dst = sys.argv[1:]
sys.path.insert(0, code)
from spenhance_inputs import digest
h = digest(dst)
assert h == digest(src), 'Input changed during copy: ' + src
with open('input_files.jsonl', 'a') as f:
    f.write(json.dumps({'source': src, 'copy': dst, 'sha256': h}) + '\n')
PY
    fi
}
stop() {
    if [[ "$stop_after" == "$1" ]]; then
        $dry_run || printf '%s\n' "$1" > stopped_after
        printf 'spEnhance stopped after %s\n' "$1"
        exit 0
    fi
}


scope="$mode"; [[ "$scope" != full || "$stop_after" != preprocess ]] || scope=preprocess
env_args=(--scope "$scope" --imports --output "$output_dir/environment-check.json")
if [[ "$scope" != preprocess && "$stop_after" != check ]]; then
    env_args+=(--device "$device")
fi
if [[ "$r_scope" != none ]]; then
    env_args+=(--r "$r_scope" --rscript "$RSCRIPT")
fi
run environment "${py[@]}" "$CODE_DIR/check_environment.py" "${env_args[@]}"

if [[ "$mode" == full ]]; then

    for name in cnts.csv locs-raw.csv radius-raw.txt pixel-size-raw.txt; do copy_input "$name"; done
    image_name=''
    for name in he-raw.jpg he-raw.png he-raw.tiff; do
        if [[ -f "$input_dir/$name" ]]; then image_name="$name"; break; fi
    done
    [[ -n "$image_name" ]] || fail 'Missing he-raw.jpg/png/tiff'
    copy_input "$image_name"
    $dry_run || printf '%s\n' "$pixel_size" > pixel-size.txt
    run raw_check "${py[@]}" "$CODE_DIR/check_inputs.py" "$prefix" --raw
    run rescale "${py[@]}" "$CODE_DIR/rescale.py" "$prefix" --image --locs --radius
    run preprocess "${py[@]}" "$CODE_DIR/preprocess.py" "$prefix" --image
    stop preprocess



    run vit "${py[@]}" "$CODE_DIR/extract_features_vit.py" "$prefix" --device "$device"
    run uni "${py[@]}" "$CODE_DIR/extract_features_uni.py" "$prefix" --device "$device" --uni-tiling "$uni_tiling"
    run merge "${py[@]}" "$CODE_DIR/merge_feature.py" "$prefix" --method pca
    run mask "${py[@]}" "$CODE_DIR/get_mask.py" "${prefix}embeddings-hist-uni.pickle" "${prefix}mask-small.png"
    stop histology


    run genes "${py[@]}" "$CODE_DIR/select_genes.py" "--n-top=$n_genes" "${prefix}cnts.csv" "${prefix}gene-names.txt"
    run groups "${py[@]}" "$CODE_DIR/run_nnmf_clustering.py" --path "$output_dir" \
        --noSignatures "$no_signatures" --k "$gene_groups" --out "${prefix}features_py.csv"
    train_base="${train_name%_seed_${seed}.csv}"; val_base="${val_name%_seed_${seed}.csv}"
    if [[ "$countsplit_backend" == python ]]; then
        run split "${py[@]}" "$CODE_DIR/generate_count_split.py" "$output_dir" "$train_base" "$val_base" "$seed"
    else
        run split "$RSCRIPT" "$CODE_DIR/generate_count_split.R" "$output_dir" "$train_base" "$val_base" "$seed"
    fi
    if ! $dry_run; then
        [[ -f "$output_dir/$train_name" && -f "$output_dir/$val_name" ]] || fail 'Countsplit outputs missing'
    fi
    stop split


    if [[ "$reference_backend" == python ]]; then
        run rctd "${py[@]}" "$CODE_DIR/run_rctd.py" "$reference" "${prefix}cnts.csv" \
            "${prefix}locs.csv" "$output_dir" "$cores" --cell-type-col "$cell_type_col" \
            --constrain --confidence-filter --deterministic --seed 123 --qmat "$qmat"
    else
        run rctd "$RSCRIPT" "$CODE_DIR/run_rctd.R" "$reference" "${prefix}cnts.csv" \
            "${prefix}locs.csv" "$output_dir" "$cores"
    fi
    run celltypes "${py[@]}" "$CODE_DIR/select_genes.py" --n-top=600 "${prefix}proportion_celltype.csv" "${prefix}cell-type-names.txt"
    run celltype_check "${py[@]}" "$CODE_DIR/check_inputs.py" "$prefix" --celltype
    run celltype_train "${py[@]}" "$CODE_DIR/spenhance_celltype.py" "$prefix" \
        --epochs "$celltype_epochs" --device "$device" --n_states "$celltype_states"
    run reference "${py[@]}" "$CODE_DIR/assign_reference.py" "$prefix" --mode combined \
        --normalize "$reference_normalize" --svd-method nmf --expr-dim "$expr_dim"
    run celltype_plot "${py[@]}" "$CODE_DIR/plot_predicted_celltype.py" "$prefix"
    stop reference
else

    for name in he.jpg locs.csv radius.txt gene-names-group.txt embeddings-combined.pickle \
        mask-small.png "$train_name" "$val_name"; do copy_input "$name"; done
    for name in embeddings-hist-merged.pickle embeddings-gene.pickle cnts.csv gene-names.txt; do
        [[ ! -f "$input_dir/$name" ]] || copy_input "$name"
    done
fi


if ! $dry_run; then
    current_stage=plot_gene_names
    "${py[@]}" - "$output_dir" <<'PY'
import json, pathlib, shutil, sys
p = pathlib.Path(sys.argv[1])
groups = json.loads((p / 'gene-names-group.txt').read_text())
if (p / 'gene-names.txt').exists():
    shutil.copy2(p / 'gene-names.txt', p / 'gene-names-selected.txt')
(p / 'gene-names.txt').write_text('\n'.join((g for group in groups for g in group)) + '\n')
PY
fi
run check "${py[@]}" "$CODE_DIR/check_inputs.py" "$prefix" --train "$train_name" --val "$val_name"
stop check


run train "${py[@]}" "$CODE_DIR/spenhance_rna.py" "$prefix" \
    "${uq_args[@]}" \
    --cnts_train_name "$train_name" \
    --cnts_val_name "$val_name" \
    --features vit,uni,combined \
    --graph-model gcn \
    --epochs "$epochs" \
    --device "$device" \
    --n_states "$n_states"
run summary "${py[@]}" "$CODE_DIR/summarize_baseline.py" "$prefix"
stop train


run plot "${py[@]}" "$CODE_DIR/plot_imputed.py" "$prefix" Prediction_val_baseline/cnts-super
if [[ "$mode" == full || -f "$input_dir/cnts.csv" ]]; then
    run spots "${py[@]}" "$CODE_DIR/plot_spots.py" "$prefix"
fi
stop plot
if $cluster; then
    run cluster "${py[@]}" "$CODE_DIR/cluster.py" --filter-size=8 --min-cluster-size=20 \
        --n-clusters=10 "--mask=${prefix}mask-small.png" "${prefix}embeddings-gene.pickle" "${prefix}clusters-gene"
fi
if ! $dry_run; then printf 'true\n' > complete; fi
printf '\nspEnhance %s: %s\n' "$(if $dry_run; then printf command-preview; else printf completed; fi)" "$output_dir"
