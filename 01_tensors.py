import torch

tensor1 = torch.tensor([[1, 2], [3, 4]])
tensor2 = torch.tensor([[5, 6], [7, 8]])

# tensor creation
print(tensor1)
print(tensor2)

# shapes
print(tensor1.shape)
print(tensor2.shape)

# dtype
print(tensor1.dtype)

# device
if torch.cuda.is_available():
    device = 'cuda'
else:
    device = 'cpu'
tensor1 = tensor1.to(device)
tensor2 = tensor2.to(device)
print(tensor1.device)

# basic ops
add_result = tensor1 + tensor2
print(add_result)

matmul_result = torch.matmul(tensor1, tensor2)
print(matmul_result)

reshaped = tensor1.view(4)
print(reshaped)

broadcasted = tensor1 + 10
print(broadcasted)