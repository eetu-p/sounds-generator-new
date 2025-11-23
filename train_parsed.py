import os
import glob
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# --- CONFIGURATION ---
DATA_DIR = "processed_data"  # Folder containing your .npy files
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 25
HIDDEN_SIZE = 64  # Size of the RNN hidden state

# --- 1. CUSTOM DATASET LOADER ---
class SpectrogramDataset(Dataset):
    def __init__(self, root_dir, split='train', class_mapping=None):
        """
        Args:
            root_dir (str): Path to 'processed_data'
            split (str): 'train' or 'val'
            class_mapping (dict): Optional. If provided, uses this mapping. 
                                  If None, generates from folder names.
        """
        self.file_paths = []
        self.labels = []
        
        target_dir = os.path.join(root_dir, split)
        
        # Auto-detect classes from folder names
        classes = sorted([d for d in os.listdir(target_dir) 
                          if os.path.isdir(os.path.join(target_dir, d))])
        
        if class_mapping:
            self.class_to_idx = class_mapping
        else:
            self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
            
        print(f"Loaded {split} classes: {self.class_to_idx}")

        # Load all .npy files
        for cls_name in classes:
            if cls_name not in self.class_to_idx:
                continue
                
            cls_folder = os.path.join(target_dir, cls_name)
            # Find all .npy files
            files = glob.glob(os.path.join(cls_folder, "*.npy"))
            
            for f in files:
                self.file_paths.append(f)
                self.labels.append(self.class_to_idx[cls_name])

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # Load pre-computed numpy array
        # Shape is (1, 128, 860) -> (Channels, Freq, Time)
        spectrogram = np.load(self.file_paths[idx])
        label = self.labels[idx]
        
        # Convert to Tensor
        # We need to add a channel dimension: (128, 861) -> (1, 128, 861)
        return torch.from_numpy(spectrogram).unsqueeze(0), torch.tensor(label, dtype=torch.long)

# --- 2. MODEL ARCHITECTURE (CRNN) ---
class ShipHornClassifier(nn.Module):
    def __init__(self, num_classes):
        super(ShipHornClassifier, self).__init__()
        
        # CNN Block: Extracts spatial features (Frequency patterns)
        # Input: (Batch, 1, 128, 860)
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # -> (16, 64, 430)
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # -> (32, 32, 215)
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # -> (64, 16, 107)
        )
        
        # RNN Block: Analyze the sequence of features over time
        # We need to calculate input size for RNN: 64 channels * 16 freq bins = 1024 features
        self.rnn = nn.GRU(input_size=64*16, hidden_size=HIDDEN_SIZE, 
                          num_layers=2, batch_first=True, dropout=0.3)
        
        # Final Classifier
        self.fc = nn.Linear(HIDDEN_SIZE, num_classes)

    def forward(self, x):
        # x shape: (Batch, 1, 128, 860)
        
        # 1. Extract Features with CNN
        x = self.conv_layers(x) 
        # Output shape: (Batch, 64, 16, 107) -> (Channels, Freq, Time)
        
        # 2. Reshape for RNN
        # We want (Batch, Time, Features)
        x = x.permute(0, 3, 1, 2) # -> (Batch, 107, 64, 16)
        batch_size, time_steps, C, F = x.shape
        x = x.reshape(batch_size, time_steps, C * F) # -> (Batch, 107, 1024)
        
        # 3. Sequence Modeling
        _, hn = self.rnn(x) # hn shape: (num_layers, batch, hidden_size)
        
        # Take the last hidden state
        x = hn[-1] 
        
        # 4. Classify
        x = self.fc(x)
        return x

# --- 3. TRAINING LOOP ---
def train_model():
    # Detect Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("🚀 Using Apple Metal (MPS) acceleration!")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA GPU")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # Load Data
    print("Initializing Datasets...")
    train_dataset = SpectrogramDataset(DATA_DIR, split='train')
    val_dataset = SpectrogramDataset(DATA_DIR, split='val', class_mapping=train_dataset.class_to_idx)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Save Class Mapping for later inference
    with open('class_mapping.json', 'w') as f:
        json.dump(train_dataset.class_to_idx, f)
        
    # Initialize Model
    num_classes = len(train_dataset.class_to_idx)
    model = ShipHornClassifier(num_classes).to(device)
    
    best_val_acc = 0.0
    best_model_path = 'best_model.pth'

    # Data structure to store per-class history
    # { "class_name": [acc_epoch_1, acc_epoch_2, ...], ... }
    idx_to_class = {v: k for k, v in train_dataset.class_to_idx.items()}
    per_class_history = {name: [] for name in idx_to_class.values()}
    epoch_history = []
    
    # Resume from best model if available
    if os.path.exists(best_model_path):
        print(f"Found {best_model_path}, attempting to resume...")
        try:
            model.load_state_dict(torch.load(best_model_path, map_location=device))
            print("Model weights loaded successfully.")
            
            # Evaluate to set baseline best_val_acc so we don't lose progress
            model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            best_val_acc = 100 * val_correct / val_total
            print(f"Resuming with baseline Val Acc: {best_val_acc:.2f}%")
            
        except Exception as e:
            print(f"Could not load previous model (architecture mismatch?): {e}")
            print("Starting training from scratch.")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Starting training for {EPOCHS} epochs on {len(train_dataset)} files...")
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        train_acc = 100 * correct / total
        avg_loss = running_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] "
              f"Loss: {avg_loss:.4f} | "
              f"Train Acc: {train_acc:.2f}% | "
              f"Val Acc: {val_acc:.2f}%")
        
        # --- Per-Class Accuracy ---
        print("\nPer-Class Validation Accuracy:")
        print("-" * 30)
        # Assuming you have the target/label names available via train_dataset.class_to_idx
        idx_to_class = {v: k for k, v in train_dataset.class_to_idx.items()}
        
        # We need to collect all predictions and labels for a full report
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        # Handle division by zero warning by setting zero_division=0
        report = classification_report(all_labels, all_preds, target_names=[idx_to_class[i] for i in range(num_classes)], output_dict=True, zero_division=0)
        
        for class_name, metrics in report.items():
            if class_name in ['accuracy', 'macro avg', 'weighted avg']:
                continue
            # We use 'recall' which is essentially accuracy per class (Correct Class / Total Class Samples)
            acc = metrics['recall']*100
            print(f"{class_name:<30} : {acc:.2f}%")
            per_class_history[class_name].append(acc)
            
        print("-" * 30)
        epoch_history.append(epoch + 1)
        
        # --- Plotting ---
        try:
            plt.figure(figsize=(12, 8))
            for class_name, history in per_class_history.items():
                plt.plot(epoch_history, history, label=class_name, marker='o', markersize=4)
            
            plt.title('Per-Class Validation Accuracy Over Time')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy (%)')
            plt.ylim(0, 105)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.savefig('per_class_accuracy.png', dpi=150)
            plt.close()
        except Exception as e:
            print(f"Error generating plot: {e}")
        # ----------------
        
        # Save Best Model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"--> New best model saved! ({val_acc:.2f}%)")

    print("\nTraining Complete.")
    print("Run your inference script using 'best_model.pth' and 'class_mapping.json'")

if __name__ == "__main__":
    train_model()
