import torch

# create a tensor and set requires_grad to True
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)

# perform operations
y = x + 2
z = y * y * 3
out = z.mean()

# backpropagation
out.backward()

# print gradients
print(x.grad)

# zero the gradients
x.grad.zero_()

# check gradients after zeroing
print(x.grad)

# visualize computational graph
print("Computational graph:")
print(out.grad_fn)
print(out.grad_fn.next_functions)
