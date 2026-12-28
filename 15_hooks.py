import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(1, 10)
        self.fc2 = nn.Linear(10, 1)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

def forward_hook(module, input, output):
    print(f"Forward activation from {module}: {output}")

def backward_hook(module, grad_input, grad_output):
    print(f"Backward gradient from {module}: {grad_output}")

x = torch.randn(1000, 1) * 10

y = 2 * x + 1 + torch.randn(1000, 1) * 2

x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2)

model = MLP()
model.fc1.register_forward_hook(forward_hook)
model.fc1.register_backward_hook(backward_hook)

criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

n_epochs = 10
for epoch in range(n_epochs):
    model.train()
    optimizer.zero_grad()
    y_pred = model(x_train)
    loss = criterion(y_pred, y_train)
    loss.backward()
    optimizer.step()