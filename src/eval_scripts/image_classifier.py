'''
project: SUR Projekt
file: image_eval.py
author: Daniel Blaško <xblask05>

Python script for classifying test data using a trained CNN model
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
import os
import argparse
from PIL import Image
import json

# Argument parser
parser = argparse.ArgumentParser()
parser.add_argument("--test_dir", type=str, required=True, default="test", help='Path to test data directory')
args = parser.parse_args()

batch_size = 16
num_classes = 31
model_path = 'face_recognition_model.pth'
device = torch.device("cpu")

class FaceClassifierNN(nn.Module):
    def __init__(self, num_classes):
        super(FaceClassifierNN, self).__init__()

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
        self.dropout = nn.Dropout(0.5)

        # After 5 poolings: 80x80 -> 2x2
        self.fc1 = nn.Linear(512 * 2 * 2, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # 80 -> 40
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # 40 -> 20
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # 20 -> 10
        x = self.pool(F.relu(self.bn4(self.conv4(x))))  # 10 -> 5
        x = self.pool(F.relu(self.bn5(self.conv5(x))))  # 5  -> 2

        # Flatten
        x = x.view(x.size(0), -1) 
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)

        return x
    

# Custom test data loader (all inputs in a single folder, no annotation)
# https://discuss.pytorch.org/t/load-my-own-test-data-images/30009/2
class TestDataset(Dataset):
    def __init__(self, path, transform=None):
        self.image_dir = path
        self.image_paths = [
            os.path.join(path, fname)
            for fname in os.listdir(path)
            if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        ]
        self.transform = transform

    def __getitem__(self, index):
        path = self.image_paths[index]
        x = Image.open(self.image_paths[index])
        if self.transform:
            x = self.transform(x)
        return x, path

    def __len__(self):
        return len(self.image_paths)
    
# Load data
test_transform = transforms.Compose([
    transforms.Resize((80, 80)),
    transforms.ToTensor(),
    # Tensor values for normalisation gathered from training and validation data
    transforms.Normalize(mean=[0.5072, 0.3863, 0.3990], std=[0.1851, 0.1923, 0.1830])
])

test_dataset = TestDataset(path=args.test_dir, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
image_paths = [s[0] for s in test_dataset.image_paths]

# Load model
model = FaceClassifierNN(num_classes=num_classes)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

all_log_probs = []
filenames = []
# class_names = [f"{i}" for i in range(num_classes)]
# with open("class_names.json", "r") as f:
#     class_names = json.load(f)
class_names = [str(i) for i in range(1, 32)]  # From "1" to "31"

# Executing the testing
with torch.no_grad():
    for inputs, paths in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        log_probs = F.log_softmax(outputs, dim=1)
        all_log_probs.append(log_probs.cpu())
        filenames.extend(paths)

all_log_probs = torch.cat(all_log_probs, dim=0)
log_probs_with_names = list(zip(filenames, all_log_probs))
# Sort by filename
log_probs_with_names.sort(key=lambda x: os.path.basename(x[0]).lower())

# Write resulting log likelihoods to file
with open("image_results.txt", "w", encoding="ascii") as f:
    for fname, log_prob in log_probs_with_names:
        predicted_class_idx = torch.argmax(log_prob).item()
        predicted_class_name = class_names[predicted_class_idx]
        log_prob_str = ' '.join(map(str, log_prob.tolist()))
        f.write(f"{os.path.splitext(os.path.basename(fname))[0]} {predicted_class_name} {log_prob_str}\n")
print("Done writing image classification results to image_results.txt")