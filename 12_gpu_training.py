import torch
import torch.nn as nn
import torch.optim as optim
import time
from sklearn.model_selection import train_test_split

x = torch.randn(1000, 1) * 10

y = 2 * x + 1 + torch.randn(1000, 1) * 2

x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2)

class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(1, 10)
        self.fc2 = nn.Linear(10, 1)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

device = "cuda" if torch.cuda.is_available() else "cpu"
model = MLP().to(device)

criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)
n_epochs = 100

for epoch in range(n_epochs):
    model.train()
    optimizer.zero_grad()
    y_pred = model(x_train.to(device))
    loss = criterion(y_pred, y_train.to(device))
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/{n_epochs}] - Loss: {loss.item():.4f}')