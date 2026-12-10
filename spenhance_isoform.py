import argparse, sys, json
from pathlib import Path

def parser(default_feature_type='isoform'):
    p = argparse.ArgumentParser(description='spEnhance isoform/APA: shared2 + private GCN branches, two-stage spEnhanceIsoform')
    sub = p.add_subparsers(dest='command', required=True)

    def prepared(q):
        q.add_argument('--cache', required=True, help='Verified prepared spEnhanceIsoform cache; no Truth')

    def output(q):
        q.add_argument('--output-dir', required=True)

    def device(q):
        q.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
        q.add_argument('--seed', type=int, default=1)

    def trainargs(q):
        q.add_argument('--gene-epochs', type=int, default=30)
        q.add_argument('--usage-epochs', type=int, default=30)
        q.add_argument('--batch-size', type=int, default=16)
        q.add_argument('--n_states', '--n-states', type=int, choices=[1], default=1)
        q.add_argument('--lr', type=float, default=0.0001)
        q.add_argument('--stage', choices=['both', 'gene', 'usage'], default='both')
        q.add_argument('--resume', action='store_true')

    def calibargs(q):
        q.add_argument('--calibration-epochs', type=int, default=30)

    def inferargs(q):
        q.add_argument('--inference-batch-size', type=int, default=4)
        q.add_argument('--tile-size', type=int)
        q.add_argument('--stride', type=int)
        q.add_argument('--graph-cache')
        q.add_argument('--graph-cache-sha256')

    def prepareargs(q):
        q.add_argument('--input-dir', required=True)
        q.add_argument('--groups', required=True, help='JSON list of independent head feature lists, exact IDs')
        q.add_argument('--mapping', help='TSV/CSV columns feature_id,gene_id')
        q.add_argument('--feature-type', choices=['isoform', 'apa'], default=default_feature_type)
        q.add_argument('--apa-gene-from-prefix', action='store_true', help='Explicitly assign APA GENE:SITE by prefix; suffix not genome-validated')
        q.add_argument('--train-name', '--feature-train', default='cnts_train_seed_1.csv')
        q.add_argument('--val-name', '--feature-val', default='cnts_val_seed_1.csv')
        q.add_argument('--locs-name', '--feature-locations', default='locs.csv')
        q.add_argument('--radius-name', '--radius', default='radius.txt')
        q.add_argument('--image-name', '--image', default='he.jpg')
        q.add_argument('--tissue-mask-name', default='mask-small.png')
        q.add_argument('--histology-npy')
        q.add_argument('--embedding-name', '--embeddings', default='embeddings-hist-merged.pickle')
        q.add_argument('--features', default='vit,uni')
    q = sub.add_parser('prepare')
    prepareargs(q)
    output(q)
    q = sub.add_parser('check')
    prepared(q)
    q = sub.add_parser('train')
    prepared(q)
    output(q)
    device(q)
    trainargs(q)
    q = sub.add_parser('calibrate')
    prepared(q)
    output(q)
    device(q)
    q.add_argument('--checkpoint', required=True)
    q.add_argument('--batch-size', type=int, default=16)
    q.add_argument('--resume', action='store_true')
    calibargs(q)
    q = sub.add_parser('predict')
    q.add_argument('--cache')
    q.add_argument('--histology-npy')
    q.add_argument('--metadata')
    q.add_argument('--checkpoint', required=True)
    q.add_argument('--resume', action='store_true')
    output(q)
    device(q)
    inferargs(q)
    q = sub.add_parser('migrate-checkpoint')
    prepared(q)
    q.add_argument('--checkpoint', required=True)
    q.add_argument('--source-checkpoint-sha256', required=True)
    q.add_argument('--output-checkpoint', required=True)
    q = sub.add_parser('run')
    prepared(q)
    output(q)
    device(q)
    trainargs(q)
    calibargs(q)
    inferargs(q)
    q.add_argument('--checkpoint', help='Bundled calibrated checkpoint: skip training/calibration; inference only')
    return p

def main(argv=None, default_feature_type='isoform'):
    p = parser(default_feature_type)
    a = p.parse_args(argv)
    from spenhance_isoform_data import forbid_truth, digest, write, load_cache, prepare
    forbid_truth()
    for n in ['gene_epochs', 'usage_epochs', 'calibration_epochs', 'batch_size', 'inference_batch_size']:
        if hasattr(a, n) and getattr(a, n) < 1:
            p.error(n + ' must be positive')
    if a.command == 'prepare':
        return prepare(a)
    if a.command == 'check':
        m, x, tr, va = load_cache(a.cache)
        print(json.dumps(dict(valid=True, features=len(m['names']), genes=len(m['parents']), spots=len(x), shape=list(x.shape), feature_type=m.get('feature_type', 'isoform')), indent=2))
        return
    from spenhance_isoform_training import train, calibrate, bundle_checkpoint, sources
    from spenhance_isoform_inference import predict
    if a.command == 'train':
        return train(a)
    if a.command == 'calibrate':
        return calibrate(a)
    if a.command == 'predict':
        return predict(a)
    if a.command == 'migrate-checkpoint':
        if digest(a.checkpoint) != a.source_checkpoint_sha256:
            raise ValueError('Source checkpoint SHA256 mismatch')
        m, *_ = load_cache(a.cache)
        print(json.dumps(bundle_checkpoint(a.checkpoint, a.output_checkpoint, m), indent=2))
        return
    if a.command == 'run':
        from types import SimpleNamespace
        root = Path(a.output_dir).resolve()
        if root.exists() and (not a.resume):
            raise FileExistsError('New run output required, or --resume for the same run')
        root.mkdir(parents=True, exist_ok=True)
        cfg = vars(a).copy()
        cfg['resume'] = False
        cfg['output_dir'] = str(root)
        cfg['source_sha256'] = sources()
        if (root / 'run_config.json').exists():
            if json.load(open(root / 'run_config.json')) != cfg:
                raise ValueError('Run configuration changed')
        else:
            write(root / 'run_config.json', cfg)
        if a.checkpoint:
            ck = Path(a.checkpoint)
        else:
            t = SimpleNamespace(**vars(a))
            t.output_dir = str(root / 'training')
            t.stage = 'both'
            train(t)
            co = root / 'calibration'
            if not (co / 'COMPLETE').exists():
                ca = SimpleNamespace(**vars(a))
                ca.output_dir = str(co)
                ca.checkpoint = str(root / 'training/stages/usage/selected.ckpt')
                calibrate(ca)
            elif digest(co / 'inference.ckpt') != json.load(open(co / 'FROZEN.json'))['checkpoint_sha256']:
                raise ValueError('Calibrated checkpoint changed')
            ck = co / 'inference.ckpt'
        pr = SimpleNamespace(**vars(a))
        pr.checkpoint = str(ck)
        pr.output_dir = str(root / 'prediction')
        pr.histology_npy = None
        pr.metadata = None
        predict(pr)
        write(root / 'COMPLETE.json', dict(status='complete', checkpoint_sha256=digest(ck), prediction=str(root / 'prediction'), model='spEnhanceIsoform', truth_read=False))
if __name__ == '__main__':
    main()
