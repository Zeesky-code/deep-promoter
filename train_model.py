import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

# Configuration
SEQ_LEN = 200
BATCH_SIZE = 64
EPOCHS = 10
LR = 0.001

# --- Data Processing ---
def one_hot_encode(seq):
    mapping = {'A': [1,0,0,0], 'C': [0,1,0,0], 'G': [0,0,1,0], 'T': [0,0,0,1]}
    encoding = np.array([mapping.get(base, [0,0,0,0]) for base in seq])
    return encoding.T # (4, L) for Conv1d

class GenomicDataset(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        seq = self.data.iloc[idx]['sequence']
        label = self.data.iloc[idx]['label']
        
        # OHE
        x = one_hot_encode(seq).astype(np.float32)
        return torch.tensor(x), torch.tensor(label, dtype=torch.float32)

# --- DeepBind Model (DeepPromoter) ---
class DeepPromoter(nn.Module):
    def __init__(self):
        super(DeepPromoter, self).__init__()
        
        # Layer 1: Motif Detector (Conv1d)
        # We use 16 filters of length 12 (wide enough to capture TATA box + extras)
        self.conv1 = nn.Conv1d(in_channels=4, out_channels=16, kernel_size=12)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=4)
        
        self.dropout = nn.Dropout(0.5)
        
        # Flatten and Dense
        # Output size after conv: L - K + 1 = 200 - 12 + 1 = 189
        # After pool (4): 189 / 4 = 47
        self.fc = nn.Linear(16 * 47, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return self.sigmoid(x)

def train():
    print("Loading genomic data...")
    dataset = GenomicDataset('data/dna_sequences.csv')
    
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_data, test_data = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)
    
    print(f"Training on {len(train_data)} sequences, Testing on {len(test_data)}")
    
    model = DeepPromoter()
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    train_losses = []
    
    print("\nStarting Training (DeepBind)...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            predicted = (outputs > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        acc = correct / total
        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | Acc: {acc:.4f}")
        
    # Evaluation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs).squeeze()
            predicted = (outputs > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    print(f"\nFinal Test Accuracy: {correct/total:.4f}")
    
    # Save Model
    if not os.path.exists('models'):
        os.makedirs('models')
    torch.save(model.state_dict(), 'models/deep_promoter.pth')
    print("Model saved to models/deep_promoter.pth")

if __name__ == "__main__":
    train()
