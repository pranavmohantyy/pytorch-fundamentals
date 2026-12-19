import torch
from torch.utils.data import Dataset, DataLoader

class CustomDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

x = torch.randn(100, 1) * 10
 y = 2 * x + 1 + torch.randn(100, 1) * 2

dataset = CustomDataset(x, y)
loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=2)

for batch_x, batch_y in loader:
    print(batch_x, batch_y)
    break