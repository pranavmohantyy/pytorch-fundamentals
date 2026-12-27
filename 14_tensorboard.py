import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.model_selection import train_test_split

# Create some sample data
x = torch.randn(100, 1) * 10
y = 2 * x + 1 + torch.randn(100, 1) * 2

x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2)

# Model
model = nn.Sequential(
    nn.Linear(1, 10),
    nn.ReLU(),
    nn.Linear(10, 1)
)

# Loss and optimizer
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# TensorBoard writer
writer = SummaryWriter()

n_epochs = 100
for epoch in range(n_epochs):
    model.train()
    optimizer.zero_grad()
    y_pred = model(x_train)
    loss = criterion(y_pred, y_train)
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(x_val)
        val_loss = criterion(val_pred, y_val)

    writer.add_scalar('Loss/train', loss.item(), epoch)
    writer.add_scalar('Loss/val', val_loss.item(), epoch)

writer.close()