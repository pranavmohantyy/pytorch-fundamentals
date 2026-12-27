import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

x = torch.randn(100, 1) * 10

y = 2 * x + 1 + torch.randn(100, 1) * 2

x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2)

model = nn.Sequential(
    nn.Linear(1, 10),
    nn.ReLU(),
    nn.Linear(10, 1)
)

criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

n_epochs = 10

for epoch in range(n_epochs):
    model.train()
    optimizer.zero_grad()
    y_pred = model(x_train)
    loss = criterion(y_pred, y_train)
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(f'Epoch [{epoch + 1}/{n_epochs}] - Loss: {loss.item():.4f}')