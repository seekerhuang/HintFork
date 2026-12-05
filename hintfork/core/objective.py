import torch
from torch.nn import functional as F


def event_log_masses(logits, tokens):
    assert logits.ndim == 2 and len(logits) == len(tokens) > 0
    z = logits.double()
    target = torch.as_tensor(tokens, device=z.device, dtype=torch.long)
    chosen = z.gather(1, target[:, None])[:, 0]
    others = z.scatter(1, target[:, None], -torch.inf).logsumexp(-1)
    lp = -F.softplus(others - chosen)
    other_lp = -F.softplus(chosen - others)
    survival = torch.cat([lp.new_zeros(1), lp.cumsum(0)[:-1]])
    departures = survival + other_lp
    return (lp.sum(), departures.logsumexp(0), lp, departures)
