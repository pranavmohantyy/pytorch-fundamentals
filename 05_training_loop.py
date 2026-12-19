import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

# Create some sample data
x = torch.randn(100, 1) * 10
 y = 2 * x + 1 + torch.randn(100, 1) * 2

# Train/val split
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

n_epochs = 100
best_loss = float('inf')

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

    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), 'best_model.pth')
    print(f'Epoch {epoch+1}/{n_epochs}, Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}')
