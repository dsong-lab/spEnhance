#!/bin/bash
set -euo pipefail
weights_dir="${1:?Usage: bash download_pretrained_vit.sh /external/weights}"
source_256="https://upenn.box.com/shared/static/p0hc12l1bpu5c7fzieotv1d6592btv1l.pth"
source_4k="https://upenn.box.com/shared/static/8qayhxzmdjpcr5loi88xtkfbqomag8a9.pth"
target_256="${weights_dir}/vit256_small_dino.pth"
target_4k="${weights_dir}/vit4k_xs_dino.pth"

mkdir -p "$weights_dir"
test ! -e "$target_256"
wget "$source_256" -O "$target_256"
test ! -e "$target_4k"
wget "$source_4k" -O "$target_4k"
