"""Paired CUDA evaluation on one saved fold. All outputs go to a new directory."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import random
from statistics import mean, median
import time

import torch

from .data import load_features, manifest_identity, read_manifest, select_rows, validate_fold
from .inference import load_predictors, predict_bag
from .io import digest, environment, seed_all, write_json
from .metrics import binary_metrics

MODES = ('full', 'streaming', 'optimized')


def read(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(records, count):
    by_mode = {}
    per_slide = [dict(ordinal=i+1) for i in range(count)]
    for mode in MODES:
        trials = [r for r in records if r['mode'] == mode]
        first = [r for r in trials if r['position'] == 1]
        if len(trials) != 3*count or len(first) != count:
            raise RuntimeError('Incomplete paired timing data')
        for i, result in enumerate(per_slide):
            rows = [r for r in trials if r['ordinal'] == i+1]
            if sorted(r['position'] for r in rows) != [1, 2, 3]:
                raise RuntimeError('Unbalanced timing order')
            result['patches'] = rows[0]['patches']
            result[mode+'_model_ms'] = mean(r['model_ms'] for r in rows)
            result[mode+'_end_ms'] = next(r['end_ms'] for r in rows if r['position'] == 1)
            result[mode+'_peak_mib'] = max(r['peak_mib'] for r in rows)
        by_mode[mode] = dict(
            model_ms=mean(r['model_ms'] for r in trials),
            median_model_ms=median(r[mode+'_model_ms'] for r in per_slide),
            pass_ms=[mean(r['model_ms'] for r in trials if r['pass_id'] == j) for j in (1,2,3)],
            read_ms=mean(r['read_ms'] for r in first), end_ms=mean(r['end_ms'] for r in first),
            peak_mib=max(r['peak_mib'] for r in trials),
            mean_peak_mib=mean(r[mode+'_peak_mib'] for r in per_slide))
    common = mean(v['read_ms'] for v in by_mode.values())
    for v in by_mode.values():
        v['matched_io_ms'] = common + v['model_ms']
    comparisons = {}
    for ref in MODES[:2]:
        ratios = {k: by_mode[ref][k]/by_mode['optimized'][k]
                  for k in ('model_ms', 'end_ms', 'matched_io_ms')}
        ratios['faster_slides'] = sum(r[ref+'_model_ms'] > r['optimized_model_ms'] for r in per_slide)
        comparisons[ref+'_over_optimized'] = ratios
    return dict(timing=by_mode, comparisons=comparisons), per_slide


def run(root, out, fold_id=0):
    c = read(root/'config.json')
    folder = root/f'fold_{fold_id}'
    metrics = read(folder/'metrics.json')
    splits = read(root/'splits.json')
    rows = read_manifest(c['manifest'])
    if manifest_identity(rows) != splits['manifest_sha256']:
        raise ValueError('Saved split and feature manifest disagree')
    fold = splits['folds'][fold_id]
    validate_fold(rows, fold)
    val, test = [select_rows(rows, fold[k]) for k in ('val','test')]
    seed_all(c['seed'])
    torch.set_num_threads(c.get('cpu_threads', 2))
    device = torch.device(c['device'])
    torch.cuda.set_device(device)
    teacher, student = load_predictors(folder, c, device)
    out.mkdir(parents=True, exist_ok=False)
    hashes = {p: digest(folder/p) for p in ['teacher.pt','student.pt']}
    write_json(out/'setup.json', dict(environment=environment(), weights=hashes,
        config=digest(root/'config.json'), splits=digest(root/'splits.json'), fold=fold_id,
        gpu=torch.cuda.get_device_name(device), device=str(device), threads=torch.get_num_threads(),
        block_size=c['block_size'], inference_block_size=c.get('inference_block_size',16384),
        sample_ratio=c['sample_ratio'], validation=len(val), test=len(test),
        sources={p:digest(Path(__file__).with_name(p)) for p in ('benchmark.py','inference.py')}))

    def predict(x, mode):
        return predict_bag(teacher, x, c, device, None if mode == 'full' else student,
                           optimized=mode == 'optimized')

    def load(row):
        return load_features(row,c['mil']['input_dim'])

    def progress(stage, done, total):
        if done in (1,total) or done % 20 == 0:
            print(time.strftime('%FT%T%z'), stage, done, '/', total, flush=True)
            write_json(out/'progress.json', dict(stage=stage, done=done, total=total))

    # Validate both calibration and test predictions before the timing loop.
    check = []
    threshold = metrics['sampled']['threshold']
    for name, slides in [('val',val), ('test',test)]:
        for i, row in enumerate(slides):
            x = load(row)
            p, idx, _ = predict(x, 'streaming')
            q, fast, path = predict(x, 'optimized')
            fast = fast.cpu()
            identical = torch.equal(idx,fast)
            check.append(dict(split=name, ordinal=i+1, patches=len(x), selected=len(idx),
                         path=path, indices_equal=identical, original=p, optimized=q,
                         abs_diff=abs(p-q), class_equal=(p >= threshold)==(q >= threshold)))
            del x, idx, fast
            progress('check_'+name,i+1,len(slides))
    save_csv(out/'equivalence.csv', check)
    parity = {}
    for name in ('val','test'):
        subset = [r for r in check if r['split']==name]
        parity[name] = dict(count=len(subset), paths=dict(Counter(r['path'] for r in subset)),
            identical_indices=sum(r['indices_equal'] for r in subset),
            identical_classes=sum(r['class_equal'] for r in subset),
            exact_probabilities=sum(r['abs_diff']==0 for r in subset),
            max_abs_diff=max(r['abs_diff'] for r in subset))
    write_json(out/'equivalence.json',parity)
    print(parity,flush=True)
    if not all(r['indices_equal'] and r['class_equal'] and r['abs_diff']<=1e-6 for r in check):
        raise ValueError('Equivalence check failed. Inspect equivalence.csv')

    def size(row):
        return Path(row['feature_path']).stat().st_size

    warm = sorted(val,key=size)
    for row in [warm[0],warm[len(warm)//2],warm[-1]]:
        x = load(row)
        for _ in range(2):
            for mode in MODES:
                predict(x,mode)
        del x

    # Rotate which mode runs immediately after I/O. Each slide gets three
    # independent reads and each mode is in every position exactly once.
    rng = random.Random(c['seed'])
    order = sorted(range(len(test)),key=lambda i:size(test[i]))
    starts = {}
    for j in range(0,len(order),3):
        offsets = [0,1,2]
        rng.shuffle(offsets)
        for i, offset in zip(order[j:j+3], offsets):
            starts[i] = offset
    records = []
    probs = {m:{} for m in MODES}
    sampled = [r for r in check if r['split']=='test']
    clock = time.perf_counter
    with (out/'trials.csv').open('x', newline='') as stream:
        for run_id in range(3):
            rng.shuffle(order)
            for step, i in enumerate(order,1):
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                start = clock()
                x = load(test[i])
                loaded = clock()
                for pos in range(3):
                    mode = MODES[(starts[i]+run_id+pos)%3]
                    if pos:
                        torch.cuda.synchronize(device)
                        torch.cuda.reset_peak_memory_stats(device)
                    t0 = clock()
                    prob, idx, path = predict(x,mode)
                    torch.cuda.synchronize(device)
                    end = clock()
                    peak = torch.cuda.max_memory_allocated(device)
                    del idx
                    if not math.isfinite(prob) or prob != probs[mode].setdefault(i,prob):
                        raise ValueError('Nonfinite or inconsistent repeated prediction')
                    if mode != 'full' and abs(prob-sampled[i]['original'])>1e-6:
                        raise ValueError('Timing prediction changed')
                    rec = dict(ordinal=i+1, patches=len(x), pass_id=run_id+1, position=pos+1,
                               mode=mode, path=path, probability=prob, peak_mib=peak/2**20,
                               model_ms=(end-t0)*1000, read_ms=(loaded-start)*1000 if not pos else '',
                               end_ms=(end-start)*1000 if not pos else '')
                    if not records:
                        writer = csv.DictWriter(stream, fieldnames=list(rec))
                        writer.writeheader()
                    records.append(rec)
                    writer.writerow(rec)
                del x
                stream.flush()
                progress(f'timing_{run_id+1}',step,len(test))
    result, per_slide = summarize(records, len(test))
    result['metrics'] = {}
    for mode in MODES:
        ref = metrics['baseline' if mode=='full' else 'sampled']
        computed = binary_metrics([r['label'] for r in test],
                                  [probs[mode][i] for i in range(len(test))],ref['threshold'])
        if not all(abs(v-ref[k])<=1e-10 for k,v in computed.items()):
            raise ValueError('Test metrics do not reproduce original results')
        result['metrics'][mode] = computed
    save_csv(out/'per_slide.csv', per_slide)
    write_json(out/'summary.json', result)
    progress('completed', len(test), len(test))
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fold', type=int, default=0)
    args = parser.parse_args()
    run(args.run, args.out, args.fold)
