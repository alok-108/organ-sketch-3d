import torch
from model import DrawGenModel

def main():
    print("Initializing DrawGen Model...")
    model = DrawGenModel(num_classes=5)
    
    print("Testing with dummy sketch (batch=1, channels=3, 256x256)...")
    dummy_input = torch.randn(1, 3, 256, 256)
    
    with torch.no_grad():
        cls_out, depth_out = model(dummy_input)
        
    print(f"Classification Output Shape: {cls_out.shape} (Expected: [1, 5])")
    print(f"Depth Map Output Shape: {depth_out.shape} (Expected: [1, 1, 256, 256])")
    
    print("Model loaded and tested successfully!")

if __name__ == "__main__":
    main()
