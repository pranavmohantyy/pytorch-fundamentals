import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)

testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)

class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

optimizers = {
    'SGD': optim.SGD,
    'Adam': optim.Adam,
    'AdamW': optim.AdamW,
    'RMSProp': optim.RMSprop
}

losses = {key: [] for key in optimizers.keys()}

for opt_name, optimizer in optimizers.items():
    model = MLP()
    criterion = nn.CrossEntropyLoss()
    optimizer_instance = optimizer(model.parameters(), lr=0.01)
    n_epochs = 5

    for epoch in range(n_epochs):
        for images, labels in trainloader:
            optimizer_instance.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer_instance.step()
            losses[opt_name].append(loss.item())

plt.figure(figsize=(12, 6))
for opt_name, loss_curve in losses.items():
    plt.plot(loss_curve, label=opt_name)
plt.title('Loss Curves for Different Optimizers')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.legend()
plt.show()