import nibabel as nib
import numpy as np

def load_modalities(paths):
    images = [nib.load(p).get_fdata() for p in paths]
    return np.stack(images).astype(np.float32)