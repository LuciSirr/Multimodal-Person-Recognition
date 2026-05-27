'''
project: SUR Projekt
file: image_model_train.py
author: Daniel Blaško <xblask05>

Python script for training an image classification CNN
'''
import torch
import torch.nn as nn 
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.optim as optim
import random
import argparse
import os
import json

# Argument parser
parser = argparse.ArgumentParser()
parser.add_argument("--train_dir", type=str, default="train_knifed", help='Path to training data directory')
parser.add_argument("--epochs", type=int, default=30)
args = parser.parse_args()

batch_size = 16
num_classes = 31


# Class for adding variable amounts of gaussian noise to an image
class GaussNoise(object):
    def __init__(self, mean = 0.0, std = 0.03, p = 0.5):
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, tensor):
        if (random.uniform(0, 1) <= self.p):
            return tensor + torch.randn(tensor.size()) * self.std + self.mean
        else:
            return tensor
    
    def __repr__(self):
        return self.__class__.__name__ + f'(mean={self.mean}, std={self.std}, p={self.p})'
    

# Class for the CNN model 
class FaceClassifierNN(nn.Module):
    def __init__(self, num_classes):
        super(FaceClassifierNN, self).__init__()
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(512)

        self.pool = nn.MaxPool2d(2, 2)
        # Dropout (preventing overfitting)
        self.dropout = nn.Dropout(0.5)

        # After 5 poolings: 80x80 -> 2x2
        # Fully connected layers
        self.fc1 = nn.Linear(512 * 2 * 2, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        # 80 -> 40
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  
        # 40 -> 20
        x = self.pool(F.relu(self.bn2(self.conv2(x)))) 
        # 20 -> 10
        x = self.pool(F.relu(self.bn3(self.conv3(x)))) 
        # 10 -> 5
        x = self.pool(F.relu(self.bn4(self.conv4(x))))  
        # 5  -> 2
        x = self.pool(F.relu(self.bn5(self.conv5(x))))  

        # Flatten to 1D vector
        x = x.view(x.size(0), -1)  
        # Dropout and reduce to 512 features
        x = self.dropout(F.relu(self.fc1(x)))
        # Reduce to 31 features (log-likelihoods)
        x = self.fc2(x)

        return x
    
# Subclass of ImageLoader for loading classes with data numerically (1, 2, 3, ...), not alphabetically (1, 10, 11, ..., 2, 20, 21,...)
class NumSortedImageFolder(datasets.ImageFolder):
    def find_classes(self, directory):
        # List subdirectories (class names)
        classes = [d.name for d in os.scandir(directory) if d.is_dir()]
        
        # Sort numerically
        classes = sorted(classes, key=lambda x: int(x))

        # Map class names to indexes
        class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
        return classes, class_to_idx


# Transformations for augumenting training data to prevent overfitting
train_transform = transforms.Compose([
    transforms.Resize((80, 80)),
    transforms.ToTensor(),

    # Geometric transformations
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([transforms.RandomAffine(
        degrees = (-5, 5),
        translate = (0.1, 0.1),
        scale = (0.9, 1.1),
        shear = (-1, 1)
    )], 0.5),
    transforms.RandomResizedCrop(size=(80,80), scale=(0.9, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomPerspective(distortion_scale=0.05, p=0.5),

    # Color transformations
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),

    # Noise and blur transformations
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5)),
    GaussNoise(mean=0, std=0.01, p=0.2),
    transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=0.5),
    transforms.RandomAutocontrast(p=0.3),
    # Normalisation tensor values gathered from training and validation data
    transforms.Normalize(mean=[0.5072, 0.3863, 0.3990], std=[0.1851, 0.1923, 0.1830]) 
])

# Transformations of validation data (adding noise to simulate noisy test inputs)
validate_transform = transforms.Compose([
    transforms.Resize((80,80)),
    transforms.ToTensor(),
    # Normalisation tensor values gathered from training and validation data
    transforms.Normalize(mean=[0.5072, 0.3863, 0.3990], std=[0.1851, 0.1923, 0.1830])
])

# Sort class names numerically, not alphabetically
class_names = sorted(os.listdir(args.train_dir), key=lambda x: int(x))
class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}

# Loads training images into a dataset
train_dataset = NumSortedImageFolder(root=args.train_dir, transform=train_transform)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

# Initialize model
device = torch.device("cpu")

model = FaceClassifierNN(num_classes=num_classes)
model = model.to(device)

# Loss and optimizer 
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train_model(model, train_loader, criterion, optimizer, num_epochs=args.epochs):
    model.train()

    print("Training image classification model")
    for epoch in range(num_epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimiation
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        # Print epoch statistics
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        print(f'Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%')
    
    # Save the trained model
    torch.save(model.state_dict(), 'face_recognition_model.pth')
    print("Training complete. Model saved to face_recognition_model.pth")
    with open("class_names.json", "w") as f:
        json.dump(train_dataset.classes, f)


if __name__ == '__main__':
    train_model(model, train_loader, criterion, optimizer, num_epochs=args.epochs)