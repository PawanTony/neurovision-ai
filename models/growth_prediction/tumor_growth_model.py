import torch.nn as nn

class TumorGrowthPredictor(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(1, 64, num_layers=2, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])