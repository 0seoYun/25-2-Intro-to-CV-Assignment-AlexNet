import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import os
import zipfile
import time

# ==========================================
# Configuration (Hyperparameters & Paths)
# ==========================================
# AlexNet Paper Hyperparameters
BATCH_SIZE = 64
LEARNING_RATE = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
NUM_EPOCHS = 15  # Adjust based on time constraints
NUM_CLASSES = 4  # Trophoblastic, Hemorrhage, Decidual, Chorionic

# Paths (Current directory setup)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZIP_FILE_PATH = os.path.join(BASE_DIR, 'POC_Dataset.zip')
DATA_ROOT = os.path.join(BASE_DIR, 'data') # Data will be extracted here

# Device Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def setup_dataset():
    """
    Checks if the dataset is unzipped. If not, unzips POC_Dataset.zip.
    """
    print(f"[Info] Checking dataset configuration...")
    
    # Check if zip file exists
    if not os.path.exists(ZIP_FILE_PATH):
        # If zip is missing, maybe it's already extracted?
        if not os.path.exists(os.path.join(DATA_ROOT, 'POC_Dataset')):
            raise FileNotFoundError(f"'{ZIP_FILE_PATH}' not found. Please upload it to {BASE_DIR}")
    
    # Extract if not already extracted
    target_folder = os.path.join(DATA_ROOT, 'POC_Dataset')
    if not os.path.exists(target_folder):
        print(f"[Info] Extracting {ZIP_FILE_PATH}...")
        try:
            with zipfile.ZipFile(ZIP_FILE_PATH, 'r') as zip_ref:
                zip_ref.extractall(DATA_ROOT)
            print("[Info] Extraction complete.")
        except zipfile.BadZipFile:
            print("[Error] The zip file is corrupted.")
            exit()
    else:
        print("[Info] Dataset already extracted. Using existing files.")

    return os.path.join(DATA_ROOT, 'POC_Dataset/Training'), os.path.join(DATA_ROOT, 'POC_Dataset/Testing')

# ==========================================
# Model Architecture (AlexNet)
# ==========================================
class AlexNet(nn.Module):
    """
    AlexNet implementation based on Krizhevsky et al. (2012).
    Includes Local Response Normalization (LRN) to strictly follow the paper.
    """
    def __init__(self, num_classes=NUM_CLASSES):
        super(AlexNet, self).__init__()
        
        self.features = nn.Sequential(
            # Conv1: Input 227x227 -> Output 55x55
            nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=0),
            nn.ReLU(inplace=True),
            # LRN: Local Response Normalization (Paper's specific layer)
            nn.LocalResponseNorm(size=5, alpha=0.0001, beta=0.75, k=2),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # Conv2: Input 27x27 -> Output 27x27
            nn.Conv2d(96, 256, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.LocalResponseNorm(size=5, alpha=0.0001, beta=0.75, k=2),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # Conv3: Input 13x13 -> Output 13x13
            nn.Conv2d(256, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            # Conv4: Input 13x13 -> Output 13x13
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            # Conv5: Input 13x13 -> Output 13x13
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def main():
    print(f"Running on device: {device}")
    
    # 1. Prepare Data
    train_dir, test_dir = setup_dataset()
    
    transform_train = transforms.Compose([
        transforms.Resize((227, 227)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    transform_test = transforms.Compose([
        transforms.Resize((227, 227)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    try:
        train_dataset = ImageFolder(root=train_dir, transform=transform_train)
        test_dataset = ImageFolder(root=test_dir, transform=transform_test)
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
        
        print(f"Classes: {train_dataset.classes}")
        print(f"Train Size: {len(train_dataset)} | Test Size: {len(test_dataset)}")
        
    except Exception as e:
        print(f"[Error] Failed to load dataset: {e}")
        return

    # 2. Initialize Model, Loss, Optimizer
    model = AlexNet(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    # 3. Training Loop
    print("\n[Start Training]")
    start_time = time.time()
    
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        scheduler.step()
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] | Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.5f}")

    total_time = time.time() - start_time
    print(f"\nTraining Finished. Total Time: {total_time/60:.2f} minutes.")

    # 4. Save Model
    save_path = 'alexnet_histopathology.pth'
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

    # 5. Final Evaluation
    print("\n[Start Evaluation]")
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f'Final Test Accuracy: {100 * correct / total:.2f} %')

if __name__ == "__main__":
    main()