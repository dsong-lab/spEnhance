import argparse, ast, importlib, importlib.metadata, importlib.util, json, platform, shutil, subprocess, sys
from pathlib import Path
CODE = Path(__file__).resolve().parent
REQUIRED = {'numpy': 'numpy', 'pandas': 'pandas', 'PIL': 'Pillow', 'scipy': 'scipy', 'sklearn': 'scikit-learn', 'skimage': 'scikit-image', 'matplotlib': 'matplotlib', 'torch': 'torch', 'torchvision': 'torchvision', 'torch_geometric': 'torch-geometric', 'pytorch_lightning': 'pytorch-lightning', 'timm': 'timm', 'einops': 'einops', 'tqdm': 'tqdm', 'cv2': 'opencv-python', 'yaml': 'PyYAML', 'umap': 'umap-learn', 'huggingface_hub': 'huggingface-hub', 'anndata': 'anndata'}
OPTIONAL = {'quadprog': 'quadprog', 'cvxopt': 'cvxopt', 'osqp': 'osqp'}
RPACKAGES = {'countsplit': ['countsplit'], 'rctd': ['ggplot2', 'Matrix', 'SpatialExperiment', 'SummarizedExperiment', 'Seurat', 'spacexr', 'BiocFileCache']}

def module_map():
    paths = list(CODE.glob('*.py'))
    for package in ('nnmf',):
        paths.extend((CODE / package).rglob('*.py'))
    return {'.'.join(p.relative_to(CODE).with_suffix('').parts).removesuffix('.__init__'): p for p in paths}

def closure(scope):
    modules = module_map()
    pending = {'preprocess': ['rescale', 'preprocess'], 'prepared': ['check_inputs', 'spenhance_rna', 'plot_imputed', 'plot_spots', 'summarize_baseline'], 'multimodal': ['spenhance_multimodal'], 'full': list(modules)}[scope].copy()
    internal = set()
    external = set()
    while pending:
        name = pending.pop()
        if name in internal:
            continue
        internal.add(name)
        for node in ast.walk(ast.parse(modules[name].read_text())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level:
                    package = name if modules[name].name == '__init__.py' else name.rsplit('.', 1)[0]
                    base = '.'.join([package] + ([base] if base else []))
                names = [base] + [base + '.' + a.name for a in node.names]
            else:
                continue
            for dep in names:
                if dep in modules:
                    pending.append(dep)
                elif dep.split('.')[0] not in modules:
                    external.add(dep.split('.')[0])
    return (modules, sorted(internal), external)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--imports', action='store_true')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--scope', choices=['full', 'prepared', 'preprocess', 'multimodal'], default='full')
    ap.add_argument('--device', choices=['cpu', 'cuda'])
    ap.add_argument('--r', choices=['none', 'countsplit', 'rctd', 'all'], default='none')
    ap.add_argument('--rscript', default='Rscript')
    a = ap.parse_args()
    report = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(), 'code_dir': str(CODE), 'scope': a.scope, 'required': {}, 'optional_solvers': {}, 'internal_origins': {}, 'imports': {}, 'errors': []}
    modules, internal, external = closure(a.scope)
    for dest, mods in [('required', {n: d for n, d in REQUIRED.items() if n in external}), ('optional_solvers', OPTIONAL)]:
        for name, dist in mods.items():
            present = importlib.util.find_spec(name) is not None
            try:
                version = importlib.metadata.version(dist)
            except importlib.metadata.PackageNotFoundError:
                version = None
            report[dest][name] = {'present': present, 'distribution_version': version}
    for name in internal:
        try:
            spec = importlib.util.find_spec(name)
            report['internal_origins'][name] = spec.origin if spec else None
            if not spec or not spec.origin or Path(spec.origin).resolve() != modules[name]:
                raise RuntimeError('Module resolves outside core: ' + name)
            if a.imports:
                module = importlib.import_module(name)
                report['imports'][name] = {'ok': True, 'file': module.__file__}
        except Exception as e:
            report['imports'][name] = {'ok': False, 'error': type(e).__name__ + ': ' + str(e)}
            report['errors'].append(name + ': ' + str(e))
    if a.device:
        try:
            import torch
            report['device'] = {'requested': a.device, 'cuda_available': torch.cuda.is_available(), 'torch_cuda': torch.version.cuda}
            if a.device == 'cuda' and (not torch.cuda.is_available()):
                report['errors'].append('CUDA requested but torch.cuda.is_available() is False')
        except Exception as e:
            report['errors'].append('Device check: ' + str(e))
    if a.r != 'none':
        rscript = shutil.which(a.rscript)
        report['Rscript'] = rscript
        if not rscript:
            report['errors'].append('Missing Rscript: ' + a.rscript)
        else:
            packages = sorted(set(sum(RPACKAGES.values(), []))) if a.r == 'all' else RPACKAGES[a.r]
            expr = 'pkgs <- ' + 'c(' + ','.join((json.dumps(p) for p in packages)) + '); missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly=TRUE)]; if(length(missing)) stop(paste("Missing R packages:",paste(missing,collapse=","))); for(p in pkgs) cat(p,as.character(packageVersion(p)),"\\n"); '
            if a.r in ['rctd', 'all']:
                expr += 'stopifnot(all(c("createRctd","runRctd") %in% getNamespaceExports("spacexr"))); '
            try:
                proc = subprocess.run([rscript, '-e', expr], capture_output=True, text=True, timeout=180)
                report['R'] = {'packages': packages, 'exit_code': proc.returncode, 'stdout': proc.stdout, 'stderr': proc.stderr}
                if proc.returncode:
                    report['errors'].append('R package/API check failed')
            except Exception as e:
                report['errors'].append('R check: ' + str(e))
    missing = [n for n, x in report['required'].items() if not x['present']]
    report['missing_required'] = missing
    report['complete_runtime_available'] = not missing and (not report['errors'])
    if a.output:
        a.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report['complete_runtime_available'] else 1
if __name__ == '__main__':
    sys.exit(main())
