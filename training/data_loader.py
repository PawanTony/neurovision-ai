from torch.utils.data import DataLoader
from data.brats_dataset import BraTSDataset

def get_dataloader(data_dir, batch_size=1):

    dataset = BraTSDataset(data_dir)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )

    return loader