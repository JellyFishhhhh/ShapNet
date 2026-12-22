"""Full-bag teacher supervision with explicit attribution semantics."""
import torch


METHOD_NAMES = {
    'gradient': 'positive_logit_input_gradient_l2',
    'attention': 'final_mil_softmax_attention',
}


def teacher_importance(teacher, bag, method='gradient'):
    if method not in METHOD_NAMES:
        raise ValueError('importance_method must be gradient or attention')
    if bag.ndim != 3 or bag.shape[0] != 1 or bag.shape[1] == 0:
        raise ValueError('Teacher requires one full nonempty bag [1,N,D]')
    teacher.eval()
    if method == 'gradient':
        with torch.enable_grad():
            x = bag.detach().requires_grad_(True)
            gradient, = torch.autograd.grad(teacher(x)[0, 1], x)
            scores = gradient.squeeze(0).norm(dim=-1)
    else:
        if teacher.name not in ('rrtmil', 'attmil'):
            raise ValueError('Final MIL attention is supported only for RRTMIL/AttMIL')
        if teacher.name == 'rrtmil' and not hasattr(teacher.network.pool_fn, 'attention'):
            raise ValueError('RRTMIL must use attention pooling')
        with torch.no_grad():
            _, weights = teacher.network(bag, return_attn=True, no_norm=False)
            # One shared MIL pooling head; do not average internal attention heads.
            scores = weights.reshape(-1)
            if scores.numel() != bag.shape[1]:
                raise ValueError('Expected exactly one pooling attention weight per patch')
            if not torch.isclose(scores.sum(), scores.new_tensor(1.), atol=1e-4, rtol=1e-4):
                raise ValueError('MIL attention must sum to one across the full bag')
    scores = scores.detach().cpu()
    if not torch.isfinite(scores).all() or (scores < 0).any():
        raise FloatingPointError('Invalid teacher importance')
    return scores
