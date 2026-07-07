import os
import torch
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset

from preprocessing.normalization import normalize


class BraTSDataset(Dataset):

    def __init__(self, data_dir):

        self.data_dir = data_dir

        self.patients = os.listdir(data_dir)

    def __len__(self):
        return len(self.patients)

    def load_nifti(self, path):
        return nib.load(path).get_fdata()

    def preprocess(self, image):

        # Normalize
        image = normalize(image)

        # Resize to (128,128,128)
        image = self.resize(image, (128,128,128))

        return image

    def resize(self, img, size):
        import scipy.ndimage

        factors = (
            size[0] / img.shape[0],
            size[1] / img.shape[1],
            size[2] / img.shape[2],
        )

        return scipy.ndimage.zoom(img, factors, order=1)

    def __getitem__(self, idx):

        patient = self.patients[idx]

        patient_path = os.path.join(self.data_dir, patient)

        # Load 4 modalities
        t1 = self.load_nifti(os.path.join(patient_path, "t1.nii.gz"))
        t1ce = self.load_nifti(os.path.join(patient_path, "t1ce.nii.gz"))
        t2 = self.load_nifti(os.path.join(patient_path, "t2.nii.gz"))
        flair = self.load_nifti(os.path.join(patient_path, "flair.nii.gz"))

        seg = self.load_nifti(os.path.join(patient_path, "seg.nii.gz"))

        # Preprocess each modality
        t1 = self.preprocess(t1)
        t1ce = self.preprocess(t1ce)
        t2 = self.preprocess(t2)
        flair = self.preprocess(flair)

        seg = self.preprocess(seg)

        # Stack modalities → (4, H, W, D)
        image = np.stack([t1, t1ce, t2, flair])

        # Convert segmentation to binary mask
        seg = (seg > 0).astype(np.float32)

        # Add channel dimension → (1, H, W, D)
        seg = np.expand_dims(seg, axis=0)

        return torch.tensor(image).float(), torch.tensor(seg).float()