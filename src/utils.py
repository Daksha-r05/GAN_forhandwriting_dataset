import torch
import matplotlib.pyplot as plt
import os
from torchvision.utils import save_image

def save_generated_images(images, epoch, batch_i, output_dir='generated_images'):
    os.makedirs(output_dir, exist_ok=True)
    save_image(images, f"{output_dir}/epoch_{epoch}_batch_{batch_i}.png", normalize=True)

def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm2d") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)
