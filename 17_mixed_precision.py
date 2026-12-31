import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

x = torch.randn(1000, 1) * 10

y = 2 * x + 1 + torch.randn(1000, 1) * 2

x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2)

model = nn.Sequential(
    nn.Linear(1, 10),
    nn.ReLU(),
    nn.Linear(10, 1)
)

criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)
n_epochs = 100
scaler = torch.cuda.amp.GradScaler()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
x_train, y_train = x_train.to(device), y_train.to(device)

for epoch in range(n_epochs):
    model.train()
    optimizer.zero_grad()
    with torch.cuda.amp.autocast():
        y_pred = model(x_train)
        loss = criterion(y_pred, y_train)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()