import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from model import DrawGenModel

class SketchDepthDataset(Dataset):
    def __init__(self, metadata_path, data_dir):
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        self.data_dir = data_dir
        
        # Mapping organ type to class index
        self.class_map = {'heart': 0, 'liver': 1, 'lung': 2, 'kidney': 3, 'unknown': 4}

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        item = self.metadata[idx]
        sketch_path = os.path.join(self.data_dir, "sketches", item['sketch'])
        depth_path = os.path.join(self.data_dir, "depth_maps", item['depth'])
        
        sketch = cv2.imread(sketch_path) # H, W, 3
        depth = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE) # H, W
        
        sketch = sketch.astype(np.float32) / 255.0
        depth = depth.astype(np.float32) / 255.0
        
        # to Tensor: C, H, W
        sketch_t = torch.from_numpy(sketch).permute(2, 0, 1)
        depth_t = torch.from_numpy(depth).unsqueeze(0)
        
        label_idx = self.class_map.get(item.get('label', 'unknown'), 4)
        
        return sketch_t, depth_t, torch.tensor(label_idx, dtype=torch.long)

def train(epochs=1, batch_size=8, lr=0.0001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
    
    metadata_path = "data/dataset/metadata.json"
    data_dir = "data/dataset"
    
    if not os.path.exists(metadata_path):
        print("Dataset not found. Run create_synthetic_sketch_dataset.py first.")
        return

    dataset = SketchDepthDataset(metadata_path, data_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model = DrawGenModel(num_classes=5).to(device)
    
    criterion_depth = nn.MSELoss()
    criterion_cls = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    os.makedirs("checkpoints", exist_ok=True)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_idx, (sketches, depths, labels) in enumerate(dataloader):
            sketches = sketches.to(device)
            depths = depths.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            cls_out, depth_out = model(sketches)
            
            loss_cls = criterion_cls(cls_out, labels)
            loss_depth = criterion_depth(depth_out, depths)
            loss = loss_cls + 10 * loss_depth # weight depth more
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f} (Cls: {loss_cls.item():.4f}, Depth: {loss_depth.item():.4f})")
                
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} finished. Avg Loss: {avg_loss:.4f}")
        
        # Save checkpoint
        torch.save(model.state_dict(), f"checkpoints/model_epoch_{epoch+1}.pth")
        
    print("Training Complete!")
    # Save best model reference
    torch.save(model.state_dict(), "checkpoints/best_model.pth")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2) # 2 epochs for demo purposes to be fast
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=0.0001)
    args = parser.parse_args()
    
    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.learning_rate)
