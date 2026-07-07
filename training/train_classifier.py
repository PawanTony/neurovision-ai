import torch
from torch.optim import Adam
from models.classification.tumor_classifier import TumorClassifier
from utils.config import DEVICE

model = TumorClassifier().to(DEVICE)

optimizer = Adam(model.parameters(), lr=1e-4)
loss_fn = torch.nn.CrossEntropyLoss()

for epoch in range(10):
    for img, label in dataloader:

        img = img.to(DEVICE)
        label = label.to(DEVICE)

        pred = model(img)

        loss = loss_fn(pred, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("Epoch:", epoch, "Loss:", loss.item())