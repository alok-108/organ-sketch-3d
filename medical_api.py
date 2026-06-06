import os
import uuid
import base64
import numpy as np
import cv2
import torch
from fastapi import FastAPI, File, UploadFile, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from skimage import measure
import trimesh

from model import DrawGenModel

app = FastAPI(title="DrawGen Medical API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DrawGenModel(num_classes=5).to(device)

# Try loading weights if they exist
checkpoint_path = os.environ.get("MODEL_CHECKPOINT_PATH", "checkpoints/best_model.pth")
if os.path.exists(checkpoint_path):
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print("Loaded model weights from", checkpoint_path)
else:
    print("No checkpoint found. Using untrained weights for demonstration.")

model.eval()

# In-memory storage for mock database / task queue
tasks = {}
os.makedirs("outputs", exist_ok=True)
os.makedirs("uploads", exist_ok=True)

class_names = ['heart', 'liver', 'lungs', 'kidney', 'unknown']

def depth_to_mesh(depth_map, output_path):
    # depth_map is 2D numpy array [256, 256] in [0, 1]
    D = 128
    H, W = depth_map.shape
    volume = np.zeros((H, W, D), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            depth_val = depth_map[y, x]
            if depth_val > 0.05:
                thickness = int(depth_val * (D // 2))
                center = D // 2
                volume[y, x, center - thickness : center + thickness] = 1.0
                
    try:
        verts, faces, normals, values = measure.marching_cubes(volume, 0.5)
        # Center the mesh
        verts -= np.array([H//2, W//2, D//2])
        # Scale to decent size
        verts = verts / 10.0
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)
        # Smooth the mesh
        trimesh.smoothing.filter_taubin(mesh, iterations=10)
        mesh.export(output_path)
    except Exception as e:
        print("Marching cubes failed:", e)
        mesh = trimesh.creation.box()
        mesh.export(output_path)

def process_sketch_task(task_id, file_path):
    tasks[task_id]['status'] = 'processing'
    
    try:
        # Load sketch
        img = cv2.imread(file_path)
        img = cv2.resize(img, (256, 256))
        img_norm = img.astype(np.float32) / 255.0
        input_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).to(device)
        
        with torch.no_grad():
            cls_out, depth_out = model(input_tensor)
            
        cls_probs = torch.softmax(cls_out, dim=1)[0]
        pred_idx = torch.argmax(cls_probs).item()
        organ_type = class_names[pred_idx]
        confidence = cls_probs[pred_idx].item()
        
        depth_map = depth_out.squeeze().cpu().numpy() # [256, 256]
        
        obj_path = os.path.join("outputs", f"{task_id}.obj")
        depth_to_mesh(depth_map, obj_path)
        
        tasks[task_id]['status'] = 'completed'
        tasks[task_id]['result'] = {
            'organ_type': organ_type,
            'confidence': confidence,
            'model_url': f"/api/v1/sketch/{task_id}/download"
        }
    except Exception as e:
        tasks[task_id]['status'] = 'failed'
        tasks[task_id]['error'] = str(e)


@app.post("/api/v1/sketch/process")
async def process_sketch(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    task_id = str(uuid.uuid4())
    file_path = os.path.join("uploads", f"{task_id}.png")
    
    contents = await file.read()
    with open(file_path, "wb") as f:
        f.write(contents)
        
    tasks[task_id] = {'status': 'pending'}
    background_tasks.add_task(process_sketch_task, task_id, file_path)
    
    return JSONResponse({'task_id': task_id, 'status': 'pending'})

@app.get("/api/v1/sketch/{task_id}/status")
def get_status(task_id: str):
    task = tasks.get(task_id)
    if not task:
        return JSONResponse({'error': 'Task not found'}, status_code=404)
    return JSONResponse(task)

@app.get("/api/v1/sketch/{task_id}/download")
def download_model(task_id: str):
    obj_path = os.path.join("outputs", f"{task_id}.obj")
    if os.path.exists(obj_path):
        return FileResponse(obj_path, media_type="application/octet-stream", filename=f"{task_id}.obj")
    return JSONResponse({'error': 'Model not found'}, status_code=404)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
