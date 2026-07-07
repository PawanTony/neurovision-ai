import numpy as np

def dice_score(pred, target):
    pred = pred > 0.5
    target = target > 0.5

    intersection = np.sum(pred & target)

    return (2. * intersection) / (np.sum(pred) + np.sum(target) + 1e-8)