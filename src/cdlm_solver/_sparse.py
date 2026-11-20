import torch


def _dedup(C, V):
    """C (n, L, K) candidate token ids, invalid = V -> sorted ids, validity (first occurrence of each valid id)."""
    s, _ = torch.sort(C, dim=-1)
    first = torch.ones_like(s, dtype=torch.bool)
    first[..., 1:] = s[..., 1:] != s[..., :-1]
    return s.clamp(max=V - 1), first & (s < V)
