import os
import sys
from data_utils import discover_and_process
from train_yolo import train_svamitva_yolo

def main():
    print("========================================")
    print("SVAMITVA AI - Automated Training Pipeline")
    print("========================================\n")

    # Step 1: Data Discovery & Tiling
    print("[STEP 1/2] Discovering data folders and generating tiles...")
    discover_and_process()
    
    # Step 2: Training
    dataset_path = "dataset_yolo"
    if os.path.exists(dataset_path) and os.listdir(os.path.join(dataset_path, "images")):
        print("\n[STEP 2/2] Starting YOLOv8 Training...")
        train_svamitva_yolo(dataset_path, epochs=50)
    else:
        print("\n[ERROR] No tiles were generated. Check your data folders and shapefiles.")
        sys.exit(1)

if __name__ == "__main__":
    main()
