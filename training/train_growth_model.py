import torch
from torch.optim import Adam
from models.growth_prediction.tumor_growth_model import TumorGrowthPredictor
from utils.config import DEVICE

model = TumorGrowthPredictor().to(DEVICE)

optimizer = Adam(model.parameters(), lr=1e-4)
loss_fn = torch.nn.MSELoss()

for epoch in range(10):
    for seq, target in dataloader:

        seq = seq.to(DEVICE)
        target = target.to(DEVICE)

        pred = model(seq)

        loss = loss_fn(pred, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("Epoch:", epoch, "Loss:", loss.item())