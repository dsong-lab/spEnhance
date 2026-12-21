import argparse
import json
import os
from pathlib import Path
import sys

def main():
    argv = sys.argv[1:]
    if argv and argv[0] == 'prepare-inputs':
        from spenhance_inputs import main as prepare_inputs
        return prepare_inputs(argv[1:])
    if argv and argv[0] == 'count-split':
        from generate_count_split import main as split_counts
        return split_counts(argv[1:])
    if argv and argv[0] == 'uq':
        from spenhance_uq import main as uq
        return uq(argv[1:])
    if argv and argv[0] == 'rna-benchmark':
        from spenhance_benchmark import main as benchmark
        return benchmark(argv[1:])
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--modality', choices=['rna', 'protein', 'metabolite', 'rna-atac', 'isoform', 'apa', 'celltype'], default='protein')
    if sum((arg == '--modality' or arg.startswith('--modality=') for arg in argv)) > 1:
        parser.error('Specify --modality once')
    if not argv or argv == ['--help']:
        print('spEnhance workflows: --modality {rna,protein,metabolite,rna-atac,isoform,apa,celltype}')
        print('Raw file preparation: run_final.py prepare-inputs --help')
        print('Python count splitting: run_final.py count-split --help')
        print('Uncertainty for saved RNA maps: run_final.py uq --help')
        print('Prepared RNA benchmarks: run_final.py rna-benchmark --help')
        print('Append --help after selecting a modality for its input contract.')
        return
    selected, remaining = parser.parse_known_args(argv)
    code = Path(__file__).resolve().parent
    sys.path.insert(0, str(code))
    if selected.modality in ('isoform', 'apa'):
        from spenhance_isoform import main as run
        return run(remaining, default_feature_type=selected.modality)
    if selected.modality == 'rna-atac':
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ.setdefault(name, '4')
        os.environ.setdefault('MPLBACKEND', 'Agg')
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        from spenhance_rna_atac import main as run
        return run(remaining)
    if selected.modality in ('rna', 'celltype'):
        if selected.modality == 'rna':
            from spenhance_rna import main as run
        else:
            from spenhance_celltype import main as run
        sys.argv = [sys.argv[0], *remaining]
        return run()
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--inference-batch-size', type=int, default=4)
    execution, remaining = parser.parse_known_args(remaining)
    if execution.inference_batch_size < 1:
        parser.error('--inference-batch-size must be positive')
    import spenhance_multimodal as workflow
    original_predict = workflow.predict

    def predict(*args, **kwargs):
        kwargs['batch_size'] = execution.inference_batch_size
        output = Path(kwargs['prefix'])
        (output / 'final_execution.json').write_text(json.dumps({'model': 'spEnhanceProteinMeta', 'modality': selected.modality, 'inference_batch_size': execution.inference_batch_size, 'argv': remaining}, indent=2) + '\n')
        return original_predict(*args, **kwargs)
    workflow.predict = predict
    sys.argv = [str(code / 'spenhance_multimodal.py'), '--epochs', '300', '--n_states', '1', '--seed', '1', '--features', 'vit,uni', '--modality', selected.modality, *remaining]
    try:
        return workflow.main()
    finally:
        workflow.predict = original_predict
if __name__ == '__main__':
    main()
