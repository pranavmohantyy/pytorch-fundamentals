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
    train_loss.append(loss.item())
    model_dropout.eval()
    with torch.no_grad():
        y_val_pred = model_dropout(x_val)
        val_loss.append(criterion(y_val_pred, y_val).item())

# Train model without dropout
model_no_dropout = MLP()
optimizer = optim.SGD(model_no_dropout.parameters(), lr=0.01)
train_loss_no_dropout = []
val_loss_no_dropout = []

for epoch in range(n_epochs):
    model_no_dropout.train()
    optimizer.zero_grad()
    y_train_pred = model_no_dropout(x_train)
    loss = criterion(y_train_pred, y_train)
    loss.backward()
    optimizer.step()
    train_loss_no_dropout.append(loss.item())
    model_no_dropout.eval()
    with torch.no_grad():
        y_val_pred = model_no_dropout(x_val)
        val_loss_no_dropout.append(criterion(y_val_pred, y_val).item())

print("Train loss with dropout:", train_loss)
print("Validation loss with dropout:", val_loss)
print("Train loss without dropout:", train_loss_no_dropout)
print("Validation loss without dropout:", val_loss_no_dropout)