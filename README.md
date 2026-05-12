# SVAMITVA AI - Building Footprint Detection

This project automates the process of taking large drone orthophotos (ECW/TIFF), slicing them into tiles, and training a YOLOv8 model to detect building footprints.

## Project Structure

- `main.py`: The entry point that runs the entire pipeline (Data Discovery -> Tiling -> Training).
- `data_utils.py`: Contains logic to find data folders, read TIFF/ECW files, and generate YOLO tiles/labels.
- `train_yolo.py`: Logic for initializing and training the YOLOv8 model.
- `inspect_data.py`: A utility to visualize the generated tiles and labels.

## Step-by-Step Instructions

### 1. Prepare Your Data
Place your raw data folders in the root directory. The script dynamically searches for folders that follow these rules:
- Folder name contains **"CG"** (for Chhattisgarh) or **"PB"** (for Punjab).
- Folder contains `.tif`, `.tiff`, or `.ecw` files.
- The corresponding shapefiles must exist in:
    - `CG_shp-file/Built_Up_Area_type.shp`
    - `PB_training_dataSet_shp_file/Punjab_shp_file/Built_Up_Area_typ.shp`

### 2. Install Dependencies
Ensure you have the required libraries installed:
```bash
pip install ultralytics rasterio geopandas shapely tqdm opencv-python
```
*(Or use `uv sync` if you are using the uv package manager)*

### 3. Run the Pipeline
Run the main script to start the automated process:
```bash
python main.py
```
This will:
1. Search for all valid data folders.
2. Tile every image and generate YOLO labels in a folder named `dataset_yolo`.
3. Start training the YOLOv8 model for 50 epochs.
4. Show validation metrics (mAP) once complete.

### 4. View Results
- **Training Progress:** Real-time metrics will show in the console.
- **Model Weights & Charts:** Check the `runs/detect/svamitva_training/` folder.
- **Visual Inspection:** Run `python inspect_data.py` to see a sample of your training tiles with bounding boxes overlaid.

## Troubleshooting
- **No data folders found:** Ensure your folder names contain "CG" or "PB".
- **CUDA/GPU Error:** The script defaults to `device=0`. If you don't have an NVIDIA GPU, it will fallback to CPU (though training will be slower).
