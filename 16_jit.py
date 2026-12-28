import torch
import torch.nn as nn
import time

class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(1, 10)
        self.fc2 = nn.Linear(10, 1)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

model = MLP()
model.eval()

# Create a dummy input
input_tensor = torch.randn(1, 1)

# Trace the model
traced_model = torch.jit.trace(model, input_tensor)

# Benchmark inference speed
start_time = time.time()
for _ in range(1000):
    with torch.no_grad():
        traced_model(input_tensor)
end_time = time.time()

print(f"Inference time for 1000 iterations: {end_time - start_time:.4f} seconds")