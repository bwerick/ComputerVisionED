import torch

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("device count:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):
    print(f"{i}: {torch.cuda.get_device_name(i)}")

if torch.cuda.is_available():
    x = torch.randn(4096, 4096, device="cuda:0")
    y = x @ x
    print("matmul ok on cuda:0, y mean:", y.mean().item())
