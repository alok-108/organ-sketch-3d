import os
import urllib.request
import tarfile
import nibabel as nib
import numpy as np
import cv2
from tqdm import tqdm
import json

DATASET_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar"
DATA_DIR = "data"
EXTRACT_DIR = os.path.join(DATA_DIR, "Task02_Heart")
SKETCHES_DIR = os.path.join(DATA_DIR, "dataset", "sketches")
DEPTHS_DIR = os.path.join(DATA_DIR, "dataset", "depth_maps")

def download_and_extract():
    os.makedirs(DATA_DIR, exist_ok=True)
    tar_path = os.path.join(DATA_DIR, "Task02_Heart.tar")
    if not os.path.exists(tar_path):
        print(f"Downloading dataset from {DATASET_URL}...")
        urllib.request.urlretrieve(DATASET_URL, tar_path)
    
    if not os.path.exists(EXTRACT_DIR):
        print("Extracting dataset...")
        with tarfile.open(tar_path) as tar:
            tar.extractall(path=DATA_DIR)

def process_nifti():
    os.makedirs(SKETCHES_DIR, exist_ok=True)
    os.makedirs(DEPTHS_DIR, exist_ok=True)
    
    images_tr_dir = os.path.join(EXTRACT_DIR, "imagesTr")
    labels_tr_dir = os.path.join(EXTRACT_DIR, "labelsTr")
    
    if not os.path.exists(images_tr_dir):
        print("Dataset not found correctly.")
        return
        
    metadata = []
    
    files = [f for f in os.listdir(images_tr_dir) if f.endswith(".nii.gz") and not f.startswith("._")]
    print(f"Found {len(files)} NIfTI volumes. Processing...")
    
    pair_id = 0
    for f in tqdm(files):
        img_path = os.path.join(images_tr_dir, f)
        lbl_path = os.path.join(labels_tr_dir, f)
        
        if not os.path.exists(lbl_path):
            continue
            
        img_vol = nib.load(img_path).get_fdata()
        lbl_vol = nib.load(lbl_path).get_fdata()
        
        for z in range(img_vol.shape[2]):
            lbl_slice = lbl_vol[:, :, z]
            if np.sum(lbl_slice) > 500: # Only take slices with sufficient heart pixels
                img_slice = img_vol[:, :, z]
                
                # Normalize image
                img_norm = cv2.normalize(img_slice, None, 0, 255, cv2.NORM_MINMAX)
                img_norm = img_norm.astype(np.uint8)
                
                # Canny edge for sketch
                sketch = cv2.Canny(img_norm, 50, 150)
                # Invert so sketch lines are black on white
                sketch = 255 - sketch
                
                # Create a 3-channel sketch
                sketch_3c = cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
                
                # Depth map approximation from intensity & label
                mask = (lbl_slice > 0).astype(np.uint8)
                depth = img_norm * mask
                
                # Resize to 256x256
                sketch_resized = cv2.resize(sketch_3c, (256, 256), interpolation=cv2.INTER_AREA)
                depth_resized = cv2.resize(depth, (256, 256), interpolation=cv2.INTER_AREA)
                
                sketch_name = f"sketch_{pair_id:05d}.png"
                depth_name = f"depth_{pair_id:05d}.png"
                
                cv2.imwrite(os.path.join(SKETCHES_DIR, sketch_name), sketch_resized)
                cv2.imwrite(os.path.join(DEPTHS_DIR, depth_name), depth_resized)
                
                metadata.append({
                    "id": pair_id,
                    "sketch": sketch_name,
                    "depth": depth_name,
                    "label": "heart"
                })
                
                pair_id += 1
                if pair_id >= 500: # We need at least 500
                    break
        if pair_id >= 500:
            break

    with open(os.path.join(DATA_DIR, "dataset", "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"Generated {pair_id} sketch-depth pairs in data/dataset/")

if __name__ == "__main__":
    download_and_extract()
    process_nifti()
