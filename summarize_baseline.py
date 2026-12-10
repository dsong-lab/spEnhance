import argparse, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('prefix')
    a = ap.parse_args()
    p = Path(a.prefix)
    groups = json.loads((p / 'gene-names-group.txt').read_text())
    genes = [g for group in groups for g in group]
    rows = []
    for gene in genes:
        with (p / 'Prediction_val_baseline/cnts-super' / f'{gene}.pickle').open('rb') as f:
            x = pickle.load(f)
        rows.append({'gene': gene, 'height': x.shape[0], 'width': x.shape[1], 'dtype': str(x.dtype), 'finite': bool(np.isfinite(x).all()), 'min': float(np.nanmin(x)), 'max': float(np.nanmax(x)), 'mean': float(np.nanmean(x))})
    pd.DataFrame(rows).to_csv(p / 'gene_statistics.csv', index=False)
    states = []
    for s in sorted((p / 'states_baseline').glob('*-val')):
        hist = pd.read_csv(s / 'metrics_history.csv')
        states.append({'state': s.name, 'checkpoint': str(s / 'model.ckpt'), 'recorded_epochs': len(hist), 'best_validation_rmse': float(hist['loss_val'].min())})
    report = {'states': states, 'genes': len(genes), 'all_finite': all((r['finite'] for r in rows)), 'saved_prediction_state': '00-val', 'validation_definition': 'Separately min-max-scaled validation counts and disk-mean predictions; loss_val=sqrt(MSE).', 'warning': 'Reference features and feature groups may use all counts; validation therefore measures reconstruction rather than independent end-to-end generalization.'}
    (p / 'result_summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
if __name__ == '__main__':
    main()
