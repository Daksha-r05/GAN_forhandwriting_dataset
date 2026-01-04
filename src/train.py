import argparse
import os
import numpy as np
import torch
from torch.autograd import Variable
from torch.optim import Adam
import torch.nn as nn
from tqdm import tqdm

from src.model import Generator, Discriminator
from src.dataset import get_emnist_dataloader
from src.utils import weights_init_normal, save_generated_images

def train(n_epochs=10, batch_size=64, lr=0.0002, b1=0.5, b2=0.999, latent_dim=100, img_size=28, sample_interval=400):
    cuda = True if torch.cuda.is_available() else False
    device = torch.device('cuda' if cuda else 'cpu')
    print(f"Using device: {device}")

    os.makedirs("checkpoints", exist_ok=True)

    # Initialize generator and discriminator
    generator = Generator(z_dim=latent_dim).to(device)
    discriminator = Discriminator().to(device)

    # Initialize weights
    generator.apply(weights_init_normal)
    discriminator.apply(weights_init_normal)

    # Optimizers
    optimizer_G = Adam(generator.parameters(), lr=lr, betas=(b1, b2))
    optimizer_D = Adam(discriminator.parameters(), lr=lr, betas=(b1, b2))

    # Loss function
    adversarial_loss = torch.nn.BCELoss()

    # Data Loader
    dataloader, class_names = get_emnist_dataloader(batch_size=batch_size, split='balanced', root='./data', train=True)
    print(f"Classes: {len(class_names)}")

    # FloatTensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor
    # LongTensor = torch.cuda.LongTensor if cuda else torch.LongTensor

    for epoch in range(n_epochs):
        with tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch+1}/{n_epochs}") as t:
            for i, (imgs, labels) in t:
                batch_size = imgs.shape[0]

                # Adversarial ground truths
                valid = torch.ones(batch_size, 1, requires_grad=False).to(device)
                fake = torch.zeros(batch_size, 1, requires_grad=False).to(device)

                # Configure input
                real_imgs = imgs.to(device)
                labels = labels.to(device)

                # -----------------
                #  Train Generator
                # -----------------
                optimizer_G.zero_grad()

                # Sample noise and labels as generator input
                z = torch.randn(batch_size, latent_dim).to(device)
                gen_labels = torch.randint(0, 47, (batch_size,)).to(device)

                # Generate a batch of images
                gen_imgs = generator(z, gen_labels)

                # Loss measures generator's ability to fool the discriminator
                validity = discriminator(gen_imgs, gen_labels)
                g_loss = adversarial_loss(validity, valid)
                
                g_loss.backward()
                optimizer_G.step()

                # ---------------------
                #  Train Discriminator
                # ---------------------
                optimizer_D.zero_grad()

                # Loss for real images
                validity_real = discriminator(real_imgs, labels)
                d_real_loss = adversarial_loss(validity_real, valid)

                # Loss for fake images
                validity_fake = discriminator(gen_imgs.detach(), gen_labels)
                d_fake_loss = adversarial_loss(validity_fake, fake)

                d_loss = (d_real_loss + d_fake_loss) / 2

                d_loss.backward()
                optimizer_D.step()

                t.set_postfix(D_loss=d_loss.item(), G_loss=g_loss.item())
                
                batches_done = epoch * len(dataloader) + i
                if batches_done % sample_interval == 0:
                    # Generate sample for fixed labels (e.g. 0-9)
                    with torch.no_grad():
                        sample_z = torch.randn(10, latent_dim).to(device)
                        sample_labels = torch.arange(10).to(device) # First 10 classes
                        sample_imgs = generator(sample_z, sample_labels)
                        save_generated_images(sample_imgs, epoch, i)
                
                if args.limit_batches and i >= args.limit_batches:
                    print("Limit batches reached. Stopping epoch.")
                    break
                        
        # Save model checkpoints
        torch.save(generator.state_dict(), f"checkpoints/generator_epoch_{epoch}.pth")
        torch.save(discriminator.state_dict(), f"checkpoints/discriminator_epoch_{epoch}.pth")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_epochs", type=int, default=5, help="number of epochs of training")
    parser.add_argument("--batch_size", type=int, default=128, help="size of the batches")
    parser.add_argument("--limit_batches", type=int, default=0, help="limit batches per epoch for debugging")
    args = parser.parse_args()
    
    # Loss function
    adversarial_loss = torch.nn.BCELoss()
    
    # Run training
    train(n_epochs=args.n_epochs, batch_size=args.batch_size)
