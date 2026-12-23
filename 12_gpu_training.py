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

# Check if GPU is available
device = "cuda" if torch.cuda.is_available() else "cpu"
model = MLP().to(device)

criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

n_epochs = 100
start_time = time.time()

for epoch in range(n_epochs):
    model.train()
    optimizer.zero_grad()
    inputs = x_train.to(device)
    targets = y_train.to(device)
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    loss.backward()
    optimizer.step()

end_time = time.time()
print(f"Training time: {end_time - start_time:.2f} seconds")
