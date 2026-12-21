import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

x = torch.randn(100, 1) * 10
y = 2 * x + 1 + torch.randn(100, 1) * 2

x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2)

class MLP(nn.Module):
    def __init__(self, use_dropout=False, use_batchnorm=False):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(1, 10)
        self.bn1 = nn.BatchNorm1d(10) if use_batchnorm else None
        self.dropout = nn.Dropout(0.5) if use_dropout else None
        self.fc2 = nn.Linear(10, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        if self.bn1:
            x = self.bn1(x)
        if self.dropout:
            x = self.dropout(x)
        x = self.fc2(x)
        return x

# Train model with dropout
model_dropout = MLP(use_dropout=True)
criterion = nn.MSELoss()
optimizer = optim.SGD(model_dropout.parameters(), lr=0.01)

n_epochs = 100
train_loss = []
val_loss = []

for epoch in range(n_epochs):
    model_dropout.train()
    optimizer.zero_grad()
    y_train_pred = model_dropout(x_train)
    loss = criterion(y_train_pred, y_train)
    loss.backward()
    optimizer.step()