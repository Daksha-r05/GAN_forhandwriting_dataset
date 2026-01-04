import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, z_dim=100, num_classes=47, img_size=28, embedding_dim=50):
        super(Generator, self).__init__()
        self.img_size = img_size
        
        # Label embedding
        self.label_emb = nn.Embedding(num_classes, embedding_dim)
        
        # Initial projection of z and label
        self.init_size = img_size // 4 # 7
        self.l1 = nn.Sequential(nn.Linear(z_dim + embedding_dim, 128 * self.init_size ** 2))
        
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.Upsample(scale_factor=2), # 14x14
            nn.Conv2d(128, 128, 3, stride=1, padding=1),
            nn.BatchNorm2d(128, 0.8),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Upsample(scale_factor=2), # 28x28
            nn.Conv2d(128, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64, 0.8),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(64, 1, 3, stride=1, padding=1),
            nn.Tanh()
        )

    def forward(self, noise, labels):
        # Concatenate label embedding and noise
        gen_input = torch.cat((self.label_emb(labels), noise), -1)
        out = self.l1(gen_input)
        out = out.view(out.shape[0], 128, self.init_size, self.init_size)
        img = self.conv_blocks(out)
        return img

class Discriminator(nn.Module):
    def __init__(self, num_classes=47, img_size=28, embedding_dim=50):
        super(Discriminator, self).__init__()
        
        self.label_emb = nn.Embedding(num_classes, embedding_dim)
        
        self.model = nn.Sequential(
            nn.Linear(num_classes, img_size*img_size), # Embedding to image size
            # input is img + embedding_as_channel? 
            # Or usually standard cGAN concats embedding to image or does product.
            # Let's simple concat standard FC discriminator or Conv.
            # For Conv discriminator, usually we append label as an extra channel/image-map
        )
        
        # Simplifying: Project label to image dimensions and concat as a channel?
        # Alternatively, cGAN often uses simple linear concatenation in flat discriminators.
        # But for Conv, we can do:
        
        self.label_embedding = nn.Embedding(num_classes, img_size * img_size)
        
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(2, 64, 4, 2, 1), # Input channels: 1 (img) + 1 (label_map) = 2
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128, 0.8),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(128, 256, 4, 2, 1), 
            nn.BatchNorm2d(256, 0.8),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # DS_SIZE = img_size // 2**3 = 28 / 8 = 3 (approx) -> 3x3
        # 28 / 2 = 14 / 2 = 7 / 2 = 3.5 -> 3
        
        ds_size = img_size // 2**3
        if ds_size == 0: ds_size=1 # Safety
        
        self.adv_layer = nn.Sequential(
            nn.Linear(256 * 3 * 3, 1),
            nn.Sigmoid()
        )

    def forward(self, img, labels):
        # Create label channel
        d_in = torch.cat((img, self.label_embedding(labels).view(img.size(0), 1, 28, 28)), 1)
        out = self.conv_blocks(d_in)
        out = out.view(out.shape[0], -1)
        validity = self.adv_layer(out)
        return validity
