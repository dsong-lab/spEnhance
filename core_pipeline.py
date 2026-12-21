import argparse, datetime, json, os, shutil, subprocess, sys, platform
from importlib import metadata
from pathlib import Path
from spenhance_inputs import add_raw_arguments, digest, input_path, stage_raw
CODE = Path(__file__).resolve().parent

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('prefix', type=Path, help='External raw or prepared input directory; never written')
    ap.add_argument('--output-dir', type=Path, required=True, help='New experiment directory (must not exist)')
    ap.add_argument('--mode', choices=['full', 'prepared'], default='full')
    ap.add_argument('--reference', type=Path)
    ap.add_argument('--reference-backend', choices=['python', 'r'], help='Required in full mode; no implicit R/Python substitution')
    ap.add_argument('--reference-normalize', choices=['none', 'celltype', 'gene-zscore', 'gene-sum'], default='celltype')
    ap.add_argument('--expr-dim', type=int, default=8)
    ap.add_argument('--qmat', type=Path, help='External qmat.npz or base path with qmat_part*.npz')
    ap.add_argument('--vit-weights-dir', type=Path)
    ap.add_argument('--rscript', default=os.environ.get('RSCRIPT', 'Rscript'))
    ap.add_argument('--cell-type-col', default='celltype')
    ap.add_argument('--cores', type=int, default=None, help='Default: Python RCTD 8; R RCTD 4')
    add_raw_arguments(ap, legacy_pixel_size=True)
    ap.set_defaults(image=None, rna_locations=None)
    ap.add_argument('--radius', default='radius.txt', help='Prepared-mode radius file')
    ap.add_argument('--embeddings', default='embeddings-combined.pickle', help='Prepared-mode embeddings')
    ap.add_argument('--rna-groups', default='gene-names-group.txt')
    ap.add_argument('--n-genes', type=int, default=1000)
    ap.add_argument('--no-signatures', type=int, default=10)
    ap.add_argument('--gene-groups', type=int, default=5)
    ap.add_argument('--seed', type=int, default=1, help='Countsplit seed only; baseline does not set a training seed')
    ap.add_argument('--countsplit-backend', choices=['python', 'r'],
                    default=os.environ.get('COUNTSPLIT_BACKEND', 'python'))
    ap.add_argument('--cnts-train-name', '--rna-train', default=None)
    ap.add_argument('--cnts-val-name', '--rna-val', default=None)
    ap.add_argument('--epochs', type=int, default=200)
    from spenhance_uni_config import DEFAULT_UNI_TILING, UNI_TILING_MODES
    ap.add_argument('--uni-tiling', choices=UNI_TILING_MODES, default=DEFAULT_UNI_TILING)
    ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    ap.add_argument('--n-states', type=int, default=3)
    ap.add_argument('--uq', action='store_true', help='Calibrate intervals for spot-sized local averages after RNA prediction')
    ap.add_argument('--celltype-epochs', type=int, default=100)
    ap.add_argument('--celltype-states', type=int, default=5)
    ap.add_argument('--cluster', action='store_true', help='Optional clustering of reference embedding (not GCN hidden features)')
    ap.add_argument('--stop-after', choices=['preprocess', 'histology', 'split', 'reference', 'check', 'train', 'plot'])
    ap.add_argument('--dry-run', action='store_true', help='Print resolved configuration without creating output')
    a = ap.parse_args()
    a.prefix = a.prefix.expanduser().resolve()
    a.output_dir = a.output_dir.expanduser().resolve()
    for n in ['reference', 'qmat', 'vit_weights_dir']:
        if getattr(a, n):
            setattr(a, n, getattr(a, n).expanduser().resolve())
    if not a.prefix.is_dir():
        ap.error('Input directory is absent')
    needs_histology = a.mode == 'full' and a.stop_after != 'preprocess'
    needs_split = needs_histology and a.stop_after != 'histology'
    needs_reference = needs_split and a.stop_after != 'split'
    if a.countsplit_backend not in ('python', 'r') or a.seed < 0:
        ap.error('Count splitting requires backend python or r and a nonnegative seed')
    r_split = needs_split and a.countsplit_backend == 'r'
    r_reference = needs_reference and a.reference_backend == 'r'
    if a.mode == 'prepared' and a.stop_after in ['preprocess', 'histology', 'split', 'reference']:
        ap.error('Prepared mode starts at check; choose --stop-after check/train/plot')
    if needs_reference and (not a.reference or not a.reference_backend):
        ap.error('Reference stages require --reference and --reference-backend')
    if needs_reference and a.reference_backend == 'python' and (not a.qmat):
        ap.error('Python RCTD requires an explicit external --qmat')
    if needs_reference and a.reference_backend == 'r' and (a.cell_type_col != 'celltype'):
        ap.error('R backend expects Seurat metadata celltype; --cell-type-col is a Python-backend option')
    if needs_reference and a.reference_normalize == 'gene-zscore':
        ap.error('gene-zscore can produce negative values and is incompatible with the fixed NMF reference path')
    if a.epochs < 1 or a.n_states < 1:
        ap.error('Positive epochs/states required for a new run')
    if a.celltype_epochs < 1 or a.celltype_states < 1 or a.expr_dim < 1 or (a.pixel_size is not None and a.pixel_size <= 0):
        ap.error('Positive celltype epochs/states, expr-dim and pixel-size required')
    if a.cores is None:
        a.cores = 4 if a.reference_backend == 'r' else 8
    train = a.cnts_train_name or f'cnts_train_seed_{a.seed}.csv'
    val = a.cnts_val_name or f'cnts_val_seed_{a.seed}.csv'
    if train == val:
        ap.error('Train and validation filenames must differ')
    train_source, val_source = train, val
    if a.mode == 'prepared':
        if input_path(a.prefix, train) == input_path(a.prefix, val):
            ap.error('Train and validation paths must differ')
        train, val = f'cnts_train_seed_{a.seed}.csv', f'cnts_val_seed_{a.seed}.csv'
    else:
        for name in [train, val]:
            if Path(name).name != name:
                ap.error('Full-mode count output names must be basenames')
    if a.mode == 'full' and (not train.endswith(f'_seed_{a.seed}.csv') or not val.endswith(f'_seed_{a.seed}.csv')):
        ap.error('Full-mode count names must end in _seed_<seed>.csv')
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    if a.dry_run:
        print(json.dumps(config, indent=2))
        return
    if a.output_dir.exists():
        ap.error('Output directory exists; choose a new output directory')
    if needs_reference and (not a.reference.is_file()):
        ap.error('Reference file is absent')
    wd = a.vit_weights_dir or Path(os.environ.get('SPENHANCE_VIT_DIR', CODE / 'checkpoints')).expanduser().resolve()
    if needs_histology:
        for n in ['vit256_small_dino.pth', 'vit4k_xs_dino.pth']:
            if not (wd / n).is_file():
                ap.error(f'Missing ViT weight: {wd / n}')
    if needs_reference and a.reference_backend == 'python':
        if not (a.qmat.is_file() or list(a.qmat.parent.glob(a.qmat.stem + '_part*.npz'))):
            ap.error('No qmat file or qmat_part*.npz resources found')
        if not a.qmat.is_file():
            expected = json.loads((CODE / 'qmat_resources.json').read_text())
            for item in expected:
                part_name = item['name'].replace('qmat_', a.qmat.stem + '_', 1)
                if not (a.qmat.parent / part_name).is_file():
                    ap.error('Missing qmat part: ' + part_name)
    if r_split or r_reference:
        resolved = shutil.which(a.rscript)
        if not resolved:
            ap.error('Rscript executable not found: ' + a.rscript)
        a.rscript = str(Path(resolved).resolve())
        config['rscript'] = a.rscript
    if a.cluster and a.mode == 'prepared' and (not (a.prefix / 'embeddings-gene.pickle').is_file()):
        ap.error('--cluster requires embeddings-gene.pickle in prepared input')
    a.output_dir.mkdir(parents=True)
    out = a.output_dir
    prefix = str(out) + '/'
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env['PYTHONNOUSERSITE'] = '1'
    env['MPLBACKEND'] = 'Agg'
    env['NNMF_RSCRIPT'] = a.rscript
    env['SPENHANCE_VIT_DIR'] = str(wd)
    env.setdefault('MPLCONFIGDIR', str(out / '.matplotlib'))
    manifest = {'model_name': 'spEnhance', 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'code_dir': str(CODE), 'configuration': config, 'python': sys.executable, 'python_version': sys.version, 'platform': platform.platform(), 'source_commit': '2fe49c2d2f90f19a02bda2856ff225ccd2b3c12a', 'training_seed': 'not explicitly set by the RNA training entry point', 'input_files': {}, 'stages': [], 'code_sha256': {str(p.relative_to(CODE)): digest(p) for p in sorted(CODE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}}
    manifest['software_versions'] = {}
    for package in ['torch', 'torchvision', 'torch-geometric', 'pytorch-lightning', 'timm', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'anndata']:
        try:
            manifest['software_versions'][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            manifest['software_versions'][package] = None
    manifest['external_resources'] = {}
    if needs_histology:
        for resource in sorted(wd.glob('*.pth')):
            manifest['external_resources'][str(resource)] = {'bytes': resource.stat().st_size, 'sha256': digest(resource)}
        if needs_reference and a.qmat:
            resources = [a.qmat] if a.qmat.is_file() else sorted(a.qmat.parent.glob(a.qmat.stem + '_part*.npz'))
            if not resources:
                raise FileNotFoundError('No qmat or qmat_part*.npz at ' + str(a.qmat))
            for resource in resources:
                manifest['external_resources'][str(resource)] = {'bytes': resource.stat().st_size, 'sha256': digest(resource)}
        manifest['uni_model'] = 'hf-hub:MahmoodLab/uni (revision not pinned by upstream)'

    def record():
        (out / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))

    def copy(name, required=True, source_name=None):
        source = input_path(a.prefix, source_name or name)
        if not source.is_file():
            if required:
                raise FileNotFoundError(source)
            return
        shutil.copy2(source, out / name)
        manifest['input_files'][name] = {'source': str(source), 'sha256': digest(out / name)}

    def run(stage, script, *args, r=False):
        cmd = [a.rscript] if r else [sys.executable, '-s']
        cmd += [str(CODE / script)] + [str(x) for x in args]
        rec = {'stage': stage, 'argv': cmd, 'cwd': str(out)}
        manifest['stages'].append(rec)
        record()
        print('RUN', stage, script, flush=True)
        with (out / 'pipeline.log').open('a') as log:
            proc = subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
        rec['exit_code'] = proc.returncode
        record()
        if proc.returncode:
            raise RuntimeError(f'{stage} failed ({proc.returncode}); see {out}/pipeline.log')

    def stop(stage):
        if a.stop_after == stage:
            manifest['stopped_after'] = stage
            record()
            return True
        return False
    try:
        scope = 'preprocess' if a.mode == 'full' and (not needs_histology) else 'full' if a.mode == 'full' else 'prepared'
        env_args = ['--scope', scope, '--imports', '--output', out / 'environment-check.json']
        if scope != 'preprocess' and a.stop_after != 'check':
            env_args += ['--device', a.device]
        if r_split or r_reference:
            r_scope = 'all' if r_split and r_reference else 'countsplit' if r_split else 'rctd'
            env_args += ['--r', r_scope, '--rscript', a.rscript]
        run('environment', 'check_environment.py', *env_args)
        if a.mode == 'full':
            image = a.image or 'he-raw.png'
            if image == 'he-raw.png' and not input_path(a.prefix, image).is_file():
                image = next((n for n in ['he-raw.jpg', 'he-raw.tiff'] if (a.prefix / n).is_file()), image)
            target_file = a.pixel_size_file or 'pixel-size.txt'
            target_spacing = a.pixel_size * 16 if a.pixel_size is not None else None
            if target_spacing is None and a.pixel_size_file is None and not input_path(a.prefix, target_file).is_file():
                target_spacing = 8.0
            raw = stage_raw(a.prefix, out, image=image, counts=a.rna_counts, locations=a.rna_locations or 'locs-raw.csv', radius=a.radius_raw, pixel_size_raw=a.pixel_size_raw, pixel_size=target_file, target_spacing=target_spacing)
            manifest['raw_inputs'] = raw
            run('raw_check', 'check_inputs.py', prefix, '--raw')
            if needs_reference:
                manifest['reference'] = {'path': str(a.reference), 'sha256': digest(a.reference)}
            record()
            run('rescale', 'rescale.py', prefix, '--image', '--locs', '--radius')
            run('preprocess', 'preprocess.py', prefix, '--image')
            if stop('preprocess'):
                return
            run('vit', 'extract_features_vit.py', prefix, '--device', a.device)
            run('uni', 'extract_features_uni.py', prefix, '--device', a.device, '--uni-tiling', a.uni_tiling)
            run('merge', 'merge_feature.py', prefix, '--method', 'pca')
            run('mask', 'get_mask.py', out / 'embeddings-hist-uni.pickle', out / 'mask-small.png')
            if stop('histology'):
                return
            run('genes', 'select_genes.py', f'--n-top={a.n_genes}', out / 'cnts.csv', out / 'gene-names.txt')
            run('groups', 'run_nnmf_clustering.py', '--path', out, '--noSignatures', a.no_signatures, '--k', a.gene_groups, '--out', out / 'features_py.csv')
            split_script = 'generate_count_split.R' if r_split else 'generate_count_split.py'
            run('split', split_script, out, Path(train).stem.rsplit('_seed_', 1)[0],
                Path(val).stem.rsplit('_seed_', 1)[0], a.seed, r=r_split)
            if not (out / train).exists() or not (out / val).exists():
                raise ValueError('Full-mode count names must end in _seed_<seed>.csv')
            if stop('split'):
                return
            if a.reference_backend == 'python':
                run('rctd', 'run_rctd.py', a.reference, out / 'cnts.csv', out / 'locs.csv', out, a.cores, '--cell-type-col', a.cell_type_col, '--constrain', '--confidence-filter', '--deterministic', '--seed', 123, '--qmat', a.qmat)
            else:
                run('rctd', 'run_rctd.R', a.reference, out / 'cnts.csv', out / 'locs.csv', out, a.cores, r=True)
            run('celltypes', 'select_genes.py', '--n-top=600', out / 'proportion_celltype.csv', out / 'cell-type-names.txt')
            run('celltype_check', 'check_inputs.py', prefix, '--celltype')
            run('celltype_train', 'spenhance_celltype.py', prefix, '--epochs', a.celltype_epochs, '--device', a.device, '--n_states', a.celltype_states)
            run('reference', 'assign_reference.py', prefix, '--mode', 'combined', '--normalize', a.reference_normalize, '--svd-method', 'nmf', '--expr-dim', a.expr_dim)
            run('celltype_plot', 'plot_predicted_celltype.py', prefix)
            if stop('reference'):
                return
        else:
            prepared_inputs = {'he.jpg': a.image or 'he.jpg', 'locs.csv': a.rna_locations or 'locs.csv', 'radius.txt': a.radius, 'gene-names-group.txt': a.rna_groups, 'embeddings-combined.pickle': a.embeddings, 'mask-small.png': 'mask-small.png', train: train_source, val: val_source}
            for name, source in prepared_inputs.items():
                copy(name, source_name=source)
            for n in ['embeddings-hist-merged.pickle', 'embeddings-gene.pickle', 'gene-names.txt']:
                copy(n, False)
            copy('cnts.csv', False, source_name=a.rna_counts)
        groups = json.loads((out / 'gene-names-group.txt').read_text())
        genes = [g for group in groups for g in group]
        if (out / 'gene-names.txt').exists():
            shutil.copy2(out / 'gene-names.txt', out / 'gene-names-selected.txt')
        (out / 'gene-names.txt').write_text('\n'.join(genes) + '\n')
        run('check', 'check_inputs.py', prefix, '--train', train, '--val', val)
        if stop('check'):
            return
        run('train', 'spenhance_rna.py', prefix, '--cnts_train_name', train, '--cnts_val_name', val,
            '--features', 'vit,uni,combined', '--graph-model', 'gcn', '--epochs', a.epochs,
            '--device', a.device, '--n_states', a.n_states, *(['--uq'] if a.uq else []))
        run('summary', 'summarize_baseline.py', prefix)
        if stop('train'):
            return
        run('plot', 'plot_imputed.py', prefix, 'Prediction_val_baseline/cnts-super')
        if (out / 'cnts.csv').exists():
            run('spots', 'plot_spots.py', prefix)
        if stop('plot'):
            return
        if a.cluster:
            run('cluster', 'cluster.py', '--filter-size=8', '--min-cluster-size=20', '--n-clusters=10', f'--mask={out}/mask-small.png', out / 'embeddings-gene.pickle', out / 'clusters-gene/')
        manifest['complete'] = True
        record()
    except BaseException as e:
        manifest['error'] = str(e)
        record()
        raise
if __name__ == '__main__':
    main()
