"""Inference-only patch selection. Weights and training operators are unchanged."""
from dataclasses import dataclass
import warnings

import torch

from .streaming import score_bag, select_indices


@dataclass
class Selection:
    features: torch.Tensor
    indices: torch.Tensor
    path: str


def _resident_scores(student, x, context, chunk):
    if len(x) <= chunk:
        return student(x, context)
    return torch.cat([student(block, context) for block in x.split(chunk)])


def _resident(student, features, device, ratio, minimum, block_size, chunk):
    """One upload. Keep the original bag order when gathering the selected rows."""
    n = len(features)
    k = min(n, max(int(n * ratio), minimum))
    x = features.to(device, non_blocking=True)
    if k == n:
        return Selection(x, torch.arange(n, device=device), 'all')
    context = x.mean(0) if student.use_global_context else None
    scores = _resident_scores(student, x, context, chunk)
    values, ids = torch.topk(scores, k + 1, sorted=True)
    # Small FP32 changes in mean/GEMM reduction order can swap near-ties.
    # Re-evaluate cutoff blocks with the original CPU context and block
    # shapes. Use stable sorting in that case, including exact cutoff ties.
    gap = values[k-1] - values[k]
    if not bool(torch.isfinite(scores).all() & (gap > 1e-5)):
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Nonfinite student scores')
        context = features.mean(0).to(device) if student.use_global_context else None
        # Each MLP row depends only on that patch and the common mean.
        near = (scores - values[k-1]).abs() <= 2e-5
        blocks = torch.unique(near.nonzero().flatten() // block_size)
        for block in blocks.tolist():
            start = block * block_size
            sl = slice(start, start + block_size)
            scores[sl] = student(x[sl], context)
        indices = select_indices(scores, ratio, min_patches=minimum)
        path = 'boundary_recheck'
    else:
        indices = ids[:k].sort().values
        path = 'resident'
    return Selection(x.index_select(0, indices), indices, path)


@torch.no_grad()
def sample_bag(student, features, config, device, *, optimized=True):
    """Select an ordered bag from [patches, features] CPU input for eval.

    The returned features and indices live on the target device in resident
    mode and on CPU in streaming mode. Transformer block sizes are semantic.
    """
    if student.training:
        raise ValueError('Set the student to eval mode before inference')
    ratio = config.get('sample_ratio', .3)
    minimum = config.get('min_patches', 10)
    chunk = config.get('inference_block_size', 16384)
    block_size = config['block_size']
    if features.ndim != 2 or not len(features) or features.device.type != 'cpu':
        raise ValueError('Expected a nonempty CPU feature matrix')
    if not 0 < ratio <= 1 or min(minimum, chunk, block_size) < 1:
        raise ValueError('Invalid sampling parameters')
    device = torch.device(device)
    path = 'streaming'
    if (optimized and device.type == 'cuda'
            and student.kind in ('patch_mlp', 'context_mlp')):
        try:
            return _resident(student, features, device, ratio, minimum, block_size, chunk)
        except torch.cuda.OutOfMemoryError:
            # Leave the exception frame before releasing cached allocations.
            path = 'oom_streaming'
        torch.cuda.empty_cache()
        warnings.warn('Resident scoring ran out of VRAM. Retrying original streaming selection.')
    scores = score_bag(student, features, block_size, device)
    indices = select_indices(scores, ratio, min_patches=minimum)
    return Selection(features[indices], indices, path)


@torch.no_grad()
def predict_bag(teacher, features, config, device, student=None, *, optimized=True):
    """Return class-1 probability, selected indices (None for full), and path."""
    if teacher.training:
        raise ValueError('Set the teacher to eval mode before inference')
    if student is None:
        x, indices, path = features, None, 'full'
    else:
        selection = sample_bag(student, features, config, device, optimized=optimized)
        x, indices, path = selection.features, selection.indices, selection.path
    logits = teacher(x.unsqueeze(0).to(device))
    return float(logits.softmax(-1)[0, 1]), indices, path


def load_predictors(folder, config, device):
    """Load the saved best models without touching training or evaluation files."""
    from .io import load_checkpoint
    from .models import build_mil, build_student

    teacher = build_mil(config['mil'])
    student = build_student(config['student'])
    for name, model in [('teacher', teacher), ('student', student)]:
        model.load_state_dict(load_checkpoint(folder / f'{name}.pt')['model'])
        model.eval().to(device)
    return teacher, student


def main():
    import argparse
    import json
    from pathlib import Path
    from .data import load_features
    from .io import seed_all

    parser = argparse.ArgumentParser(description='Score one precomputed feature bag')
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--features', required=True, type=Path)
    parser.add_argument('--mode', choices=['full', 'streaming', 'optimized'], default='optimized')
    parser.add_argument('--device')
    args = parser.parse_args()
    config = json.loads((args.run/'config.json').read_text())
    seed_all(config.get('seed', 2021))
    torch.set_num_threads(config.get('cpu_threads', 2))
    device = torch.device(args.device or config['device'])
    folder = args.run/f'fold_{args.fold}'
    teacher, student = load_predictors(folder, config, device)
    full = args.mode == 'full'
    features = load_features({'feature_path': args.features, 'slide_id': args.features.stem},
                             config['mil']['input_dim'])
    p, idx, path = predict_bag(teacher, features, config, device, None if full else student,
                               optimized=args.mode == 'optimized')
    output = dict(probability=p, patches=len(features), kept=len(features) if full else len(idx),
                  path=path)
    if (folder/'metrics.json').exists():
        metrics = json.loads((folder/'metrics.json').read_text())
        threshold = metrics['baseline' if full else 'sampled']['threshold']
        output.update(threshold=threshold, prediction=int(p >= threshold))
    print(json.dumps(output, allow_nan=False))


if __name__ == '__main__':
    main()
