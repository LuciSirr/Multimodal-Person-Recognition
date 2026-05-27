import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import random
import argparse
import os


# Argument parser
parser = argparse.ArgumentParser()
parser.add_argument("--val_dir", type=str, default="dev_knifed", help='Path to validation data directory')
args = parser.parse_args()


batch_size = 16
num_classes = 31
model_path = 'face_recognition_model.pth'
device = torch.device("cpu")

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
    
    def __getitem__(self, index):
        path, target = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, target, path
    
# Load validation data
validate_transform = transforms.Compose([
    transforms.Resize((80, 80)),
    transforms.ToTensor(),
    GaussNoise(mean=0, std=0.01, p=0.5),
    transforms.Normalize(mean=[0.5072, 0.3863, 0.3990], std=[0.1851, 0.1923, 0.1830])
])

val_dataset = NumSortedImageFolder(root=args.val_dir, transform=validate_transform)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

# Load model
model = FaceClassifierNN(num_classes=num_classes)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# Validation loop
def validate(model, val_loader):
    correct = 0
    total = 0
    all_log_probs = []
    all_paths = []
    class_names = val_dataset.classes

    with torch.no_grad():
        for inputs, labels, paths in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)

            log_probs = F.log_softmax(outputs, dim=1)
            # Store log-likelihoods
            for log_prob, path in zip(log_probs.cpu(), paths):
                all_log_probs.append(log_prob)
                all_paths.append(path)

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()


    accuracy = 100 * correct / total
    print(f'Image classification validation Accuracy: {accuracy:.2f}%')

    probs = torch.exp(log_probs)
    entropy = -torch.sum(probs * log_probs, dim=1)

    # Write resulting log likelihoods to file
    with open("image_results.txt", "w", encoding="ascii") as f:
        for log_prob, fname in zip(all_log_probs, all_paths):
            predicted_class_idx = torch.argmax(log_prob).item()
            predicted_class_name = class_names[predicted_class_idx]
            log_prob_str = ' '.join(f"{x:.4f}" for x in log_prob.tolist())
            f.write(f"{os.path.splitext(os.path.basename(fname))[0]} {predicted_class_name} {log_prob_str}\n")
    print("Done writing image classification results to image_results.txt")

if __name__ == '__main__':
    validate(model, val_loader)