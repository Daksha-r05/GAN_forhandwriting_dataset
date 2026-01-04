import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
import os
import matplotlib.pyplot as plt

def get_emnist_dataloader(batch_size=64, split='balanced', root='data', train=True):
    """
    Creates a DataLoader for the EMNIST dataset.
    
    Args:
        batch_size (int): Batch size for training.
        split (str): EMNIST split to use or 'mnist'.
        root (str): Root directory to store data.
        train (bool): Whether to load training or test set.
        
    Returns:
        DataLoader: PyTorch DataLoader.
        list: List of class names/characters.
    """
    
    # Transformations: Convert to Tensor and Normalize
    # EMNIST images are rotated 90 deg and flipped by default in the dataset class for some reason.
    # We need to fix this if we want to visualize them correctly, OR we accept it and train on it (but generating upright images is better).
    # Usually EMNIST from torchvision is (C, H, W) but transposed.
    
    transform = transforms.Compose([
        lambda img: transforms.functional.rotate(img, -90),
        lambda img: transforms.functional.hflip(img),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)) 
    ])
    
    dataset = datasets.EMNIST(root=root, split=split, train=train, download=True, transform=transform)
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    return dataloader, dataset.classes

def get_mapping(split='balanced'):
    # EMNIST balanced has 47 classes.
    # 0-9, 10-35 (A-Z), 36-46 (a,b,d,e,f,g,h,n,q,r,t)
    if split == 'balanced':
        # Create a mapping map
        mapping = {}
        for i in range(10): mapping[i] = str(i)
        for i in range(26): mapping[i+10] = chr(65+i)
        # 11 lowercase letters
        extras = ['a', 'b', 'd', 'e', 'f', 'g', 'h', 'n', 'q', 'r', 't']
        for i, char in enumerate(extras): mapping[i+36] = char
        return mapping
    return None

if __name__ == "__main__":
    # Test loading
    dl, classes = get_emnist_dataloader(batch_size=10, split='balanced', root='../data')
    print(f"Loaded dataset with {len(dl)} batches.")
    images, labels = next(iter(dl))
    print(f"Batch shape: {images.shape}")
    print(f"Labels: {labels}")
