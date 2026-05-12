import os
import yaml
from ultralytics import YOLO

def train_svamitva_yolo(dataset_dir, epochs=50, img_size=640):
    # 1. Create the data.yaml file required by YOLOv8
    data_yaml = {
        'path': os.path.abspath(dataset_dir),
        'train': 'images',
        'val': 'images', # Using same for val as simple baseline; should split for production
        'names': {
            0: 'Building'
        }
    }
    
    yaml_path = os.path.join(dataset_dir, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f)
    
    print(f"Dataset config saved to {yaml_path}")
    
    # 2. Initialize YOLOv8 model
    print("Initializing YOLOv8 medium model...")
    model = YOLO('yolov8m.pt') 
    
    # 3. Train the model
    print(f"Starting training for {epochs} epochs...")
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=img_size,
        batch=16,
        device=0, # Use GPU if available
        name='svamitva_training'
    )
    
    # 4. Run validation to see metrics
    print("\n--- Running Validation ---")
    metrics = model.val()
    print(f"mAP@50-95: {metrics.box.map:.4f}")
    print(f"mAP@50: {metrics.box.map50:.4f}")
    
    print(f"\nTraining complete. Results saved in: runs/detect/svamitva_training/")
    return results

if __name__ == "__main__":
    dataset_path = "dataset_yolo"
    if os.path.exists(dataset_path) and os.listdir(os.path.join(dataset_path, "images")):
        train_svamitva_yolo(dataset_path)
    else:
        print(f"Dataset path {dataset_path} is empty or not found. Run data_utils.py first.")
