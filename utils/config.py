import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = (128,128,128)

NUM_CLASSES = 3

VOXEL_VOLUME = 1.0