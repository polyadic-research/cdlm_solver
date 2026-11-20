import math
import numpy as np


def gains(lam, task):
    g = np.zeros(len(lam))
    meth = task["method"]
    for k in range(1, len(lam) - 1):
        hn = lam[k + 1] - lam[k]
        hp = lam[k] - lam[k - 1]
        if (task.get("onset") is not None and lam[k] < task["onset"]) or (
            task.get("cutoff") is not None and lam[k] > task["cutoff"]
        ):
            g[k] = (hn / (2 * hp)) if task.get("solver", True) and meth != "native" else 0.0
            continue
        if meth == "lead":
            g[k] = (task["H"] + (hn / 2 if task.get("solver", True) else 0.0)) / hp
        elif meth == "la":
            g[k] = task["eta"] / (-math.expm1(-hn)) + (
                (hn / (2 * hp)) if task.get("solver", False) else 0.0
            )
        elif meth == "native":
            g[k] = (hn / (2 * hp)) if task.get("solver", False) else 0.0
    return g


def noise_scale(eng, lam):
    return math.sqrt(1 / (1 + math.exp(2 * lam)))


def data_scale(eng, lam):
    return math.sqrt(1 / (1 + math.exp(-2 * lam)))


def c1(eng, lam):
    return data_scale(eng, lam) / noise_scale(eng, lam) ** 2
