import torch.nn as nn
from monai.networks.nets import SwinUNETR

class TumorSegmentationModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = SwinUNETR(
            img_size=(128,128,128),
            in_channels=4,
            out_channels=1,
            feature_size=48
        )

    def forward(self, x):
        return self.model(x)