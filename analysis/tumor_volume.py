import numpy as np
from utils.config import VOXEL_VOLUME

def compute_volume(mask):
    voxels = np.sum(mask > 0.5)
    return voxels * VOXEL_VOLUME