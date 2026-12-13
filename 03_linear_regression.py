import torch
import torch.nn as nn
import torch.optim as optim

# Create some sample data
x = torch.randn(100, 1) * 10
 y = 2 * x + 1 + torch.randn(100, 1) * 2

# Manual SGD
learning_rate = 0.01
n_epochs = 100
weight = torch.randn(1, requires_grad=True)
bias = torch.randn(1, requires_grad=True)

for epoch in range(n_epochs):
    y_pred = x * weight + bias
    loss = ((y_pred - y) ** 2).mean()
    loss.backward()
    weight.data -= learning_rate * weight.grad
    bias.data -= learning_rate * bias.grad
    weight.grad.zero_()
    bias.grad.zero_()

print(f"Manual SGD - Weight: {weight.item()}, Bias: {bias.item()}")

# Using nn.Linear and optim.SGD
model = nn.Linear(1, 1)
optimizer = optim.SGD(model.parameters(), lr=learning_rate)

for epoch in range(n_epochs):
    model.train()
    optimizer.zero_grad()
    y_pred = model(x)
    loss = nn.MSELoss()(y_pred, y)
    loss.backward()
    optimizer.step()

print(f"nn.Linear - Weight: {model.weight.item()}, Bias: {model.bias.item()}")