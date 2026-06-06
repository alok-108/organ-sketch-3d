import torch
import cv2
import numpy as np
from model import DrawGenModel
import time
import os

def test_inference():
    print("Loading test pipeline...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DrawGenModel(num_classes=5).to(device)
    
    ckpt_path = "checkpoints/best_model.pth"
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Loaded weights from {ckpt_path}")
    else:
        print("WARNING: Checkpoint not found. Running with untrained weights.")
        
    model.eval()
    
    # Create a dummy sketch
    dummy_sketch = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    # Draw a rough circle to simulate a heart
    cv2.circle(dummy_sketch, (128, 128), 60, (255, 255, 255), 3)
    cv2.imwrite("test_sketch.png", dummy_sketch)
    
    img = dummy_sketch.astype(np.float32) / 255.0
    input_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)
    
    start_time = time.time()
    with torch.no_grad():
        cls_out, depth_out = model(input_tensor)
    end_time = time.time()
    
    cls_probs = torch.softmax(cls_out, dim=1)[0]
    pred_idx = torch.argmax(cls_probs).item()
    
    class_names = ['heart', 'liver', 'lungs', 'kidney', 'unknown']
    
    print(f"--- Inference Results ---")
    print(f"Time Taken: {(end_time - start_time) * 1000:.2f} ms")
    print(f"Predicted Organ: {class_names[pred_idx]}")
    print(f"Confidence: {cls_probs[pred_idx].item() * 100:.2f}%")
    print(f"Depth Map Output Mean: {depth_out.mean().item():.4f}")
    
    print("Pipeline test successful!")

if __name__ == "__main__":
    test_inference()
