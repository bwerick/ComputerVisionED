import sys
import torch
import cv2

print("Python:", sys.version.split()[0])
print("Python exe:", sys.executable)
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA devices:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("GPU0:", torch.cuda.get_device_name(0))
print("OpenCV:", cv2.__version__)
