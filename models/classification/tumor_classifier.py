import torch.nn as nn
from torchvision.models import resnet18

class TumorClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = resnet18(pretrained=True)
        self.model.fc = nn.Linear(512, 3)

    def forward(self, x):
        return self.model(x)