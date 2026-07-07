import torch
from torch.optim import Adam
from models.segmentation.tumor_segmentation_model import TumorSegmentationModel
from utils.config import DEVICE

model = TumorSegmentationModel().to(DEVICE)

optimizer = Adam(model.parameters(), lr=1e-4)
loss_fn = torch.nn.BCELoss()

for epoch in range(10):
    for img, mask in dataloader:

        img = img.to(DEVICE)
        mask = mask.to(DEVICE)

        pred = model(img)

        loss = loss_fn(pred, mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("Epoch:", epoch, "Loss:", loss.item())