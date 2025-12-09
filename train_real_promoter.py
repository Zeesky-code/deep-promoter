import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

# Configuration
SEQ_LEN = 57 # Fixed length of UCI sequences
BATCH_SIZE = 8 # Small batch size for small dataset
EPOCHS = 30
LR = 0.001

# --- Data Processing ---
def parse_uci_data(filepath):
    sequences = []
    labels = []
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            
            parts = line.split(',')
            label_str = parts[0].strip()
            seq = parts[2].strip().replace('\t', '').replace(' ', '').upper()
            
            # Map labels: + -> 1 (Promoter), - -> 0 (Non-Promoter)
            label = 1 if label_str == '+' else 0
            
            # Some cleaning (ensure ACGT only)
            seq = ''.join([b for b in seq if b in 'ACGT'])
            
            if len(seq) == SEQ_LEN:
                sequences.append(seq)
                labels.append(label)
                
    return sequences, labels

def one_hot_encode(seq):
    mapping = {'A': [1,0,0,0], 'C': [0,1,0,0], 'G': [0,0,1,0], 'T': [0,0,0,1]}
    encoding = np.array([mapping.get(base, [0,0,0,0]) for base in seq])
    return encoding.T # (4, L)

class PromoterDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        label = self.labels[idx]
        x = one_hot_encode(seq).astype(np.float32)
        return torch.tensor(x), torch.tensor(label, dtype=torch.float32)

# --- DeepPromoter Model ---
class DeepPromoter(nn.Module):
    def __init__(self):
        super(DeepPromoter, self).__init__()
        
        # Layer 1: Motif Detector
        # 16 filters of length 10 (approx TATA box size + context)
        self.conv1 = nn.Conv1d(in_channels=4, out_channels=16, kernel_size=10) 
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout(0.5)
        
        # Helper to calculate dense input size
        # L_out = 57 - 10 + 1 = 48
        # Pool(2) -> 24
        self.flatten_size = 16 * 24 
        
        self.fc = nn.Sequential(
            nn.Linear(self.flatten_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        x = self.conv1(x) # [B, 16, 48]
        x = self.relu(x)
        x = self.pool(x)  # [B, 16, 24]
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

def visualize_motifs(model):
    print("\nExtracting Learned Motifs...")
    
    # Get weights from first conv layer: [16, 4, 10]
    weights = model.conv1.weight.detach().cpu().numpy()
    
    # Construct sequence logos (simple version)
    bases = ['A', 'C', 'G', 'T']
    
    plt.figure(figsize=(15, 8))
    for i in range(min(8, weights.shape[0])): # Plot first 8 filters
        kernel = weights[i] # [4, 10]
        
        # Normalize to get probabilities/importance
        # Just use raw weights as "contribution" score
        
        plt.subplot(4, 2, i+1)
        plt.imshow(kernel, cmap='RdBu_r', aspect='auto')
        plt.yticks(range(4), bases)
        plt.title(f'Learned Motif {i+1}')
        plt.colorbar(label='Weight')
        plt.xlabel('Position in Motif')
    
    plt.tight_layout()
    if not os.path.exists('results'): os.makedirs('results')
    plt.savefig('results/learned_motifs.png')
    print("Motif visualization saved to results/learned_motifs.png")

def train():
    print("Parsing real genomic data (UCI)...")
    seqs, labels = parse_uci_data('data/promoters.data')
    print(f"Loaded {len(seqs)} sequences (Length: {len(seqs[0])} bp)")
    
    # Dataset
    dataset = PromoterDataset(seqs, labels)
    
    # Leave-Out Split (80/20)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_data, test_data = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)
    
    model = DeepPromoter()
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    train_losses = []
    
    print("\nStarting Training on E. coli Promoters...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs).squeeze()
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            predicted = (outputs > 0.5).float()
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            
        avg_loss = running_loss / len(train_loader)
        acc = correct / total
        train_losses.append(avg_loss)
        
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | Acc: {acc:.4f}")
            
    # Evaluation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = model(inputs).squeeze()
            predicted = (outputs > 0.5).float()
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            
    test_acc = correct / total
    print(f"\nFinal Test Accuracy: {test_acc:.4f} (on Real Data!)")
    
    # Visualize
    visualize_motifs(model)
    
    if not os.path.exists('models'): os.makedirs('models')
    torch.save(model.state_dict(),('models/deepbind_ecoli.pth'))
    print("Model saved.")

if __name__ == "__main__":
    train()
