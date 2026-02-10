import torch

ckpt = torch.load('./checkpoints/pretrain_512_resume.pth', map_location='cpu')
print(ckpt.keys())
print("Epoch:", ckpt.get('epoch'))
print("Step:", ckpt.get('step'))