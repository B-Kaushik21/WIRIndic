def _levenshtein(a, b):
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]

def compute_wra(preds, gts):
    correct = sum(p == g for p, g in zip(preds, gts))
    return correct / len(gts)

def compute_1_minus_ned(preds, gts):
    total = 0
    for p, g in zip(preds, gts):
        d = _levenshtein(p, g)
        max_len = max(len(p), len(g))
        total += (d / max_len) if max_len > 0 else 0
    return 1 - total / len(gts)
