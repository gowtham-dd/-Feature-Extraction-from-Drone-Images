import os
import cv2
import numpy as np
import rasterio
import geopandas as gpd
from shapely.geometry import box
from tqdm import tqdm

def create_yolo_tiles(image_path, shp_path, output_dir, tile_size=640, overlap=0.1):
    """
    Slices a large drone orthophoto into tiles and generates YOLO labels for building footprints.
    """
    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)
    
    with rasterio.open(image_path) as src:
        # Load features
        gdf = gpd.read_file(shp_path)
        if gdf.crs != src.crs:
            gdf = gdf.to_crs(src.crs)
            
        width = src.width
        height = src.height
        
        step = int(tile_size * (1 - overlap))
        
        for y in tqdm(range(0, height, step), desc=f"Tiling {os.path.basename(image_path)}"):
            for x in range(0, width, step):
                # Ensure we don't go out of bounds
                w = min(tile_size, width - x)
                h = min(tile_size, height - y)
                
                if w < tile_size // 2 or h < tile_size // 2:
                    continue
                
                # Get the window transform
                window = rasterio.windows.Window(x, y, w, h)
                win_transform = src.window_transform(window)
                win_bounds = rasterio.windows.bounds(window, src.transform)
                win_box = box(*win_bounds)
                
                # Check for intersecting features
                intersecting_gdf = gdf[gdf.intersects(win_box)]
                
                if intersecting_gdf.empty:
                    continue # Skip empty tiles for now (optional)
                
                # Read imagery
                img = src.read([1, 2, 3], window=window) # RGB
                img = np.transpose(img, (1, 2, 0)) # CHW to HWC
                
                # Process labels
                yolo_labels = []
                for _, row in intersecting_gdf.iterrows():
                    geom = row.geometry
                    # Clip geometry to tile bounds
                    clipped_geom = geom.intersection(win_box)
                    if clipped_geom.is_empty:
                        continue
                    
                    # Get pixel coordinates
                    # (In a real scenario, we might want building material class here)
                    # For now, class 0 = Building
                    b = clipped_geom.bounds # (minx, miny, maxx, maxy)
                    
                    # Convert world coords to pixel coords relative to tile
                    # transform * (col, row) = (x, y) -> inverse(transform) * (x, y) = (col, row)
                    inv_transform = ~win_transform
                    px_minx, px_maxy = inv_transform * (b[0], b[3])
                    px_maxx, px_miny = inv_transform * (b[2], b[1])
                    
                    # Normalize for YOLO [0, 1]
                    xc = (px_minx + px_maxx) / 2 / w
                    yc = (px_miny + px_maxy) / 2 / h
                    bw = (px_maxx - px_minx) / w
                    bh = (px_maxy - px_miny) / h
                    
                    # Clip to [0, 1]
                    xc, yc = np.clip([xc, yc], 0, 1)
                    bw, bh = np.clip([bw, bh], 0, 1)
                    
                    yolo_labels.append(f"0 {xc} {yc} {bw} {bh}")
                
                if yolo_labels:
                    # Save image
                    tile_name = f"{os.path.basename(image_path)}_{x}_{y}"
                    img_output = os.path.join(output_dir, 'images', f"{tile_name}.jpg")
                    cv2.imwrite(img_output, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                    
                    # Save labels
                    label_output = os.path.join(output_dir, 'labels', f"{tile_name}.txt")
                    with open(label_output, 'w') as f:
                        f.write("\n".join(yolo_labels))

def discover_and_process(base_dir=".", output_dir="dataset_yolo"):
    """
    Dynamically finds folders containing drone imagery and processes them.
    """
    # Define shapefile sources relative to base_dir
    shp_map = {
        "CG": os.path.join(base_dir, "CG_shp-file", "Built_Up_Area_type.shp"),
        "PB": os.path.join(base_dir, "PB_training_dataSet_shp_file", "Punjab_shp_file", "Built_Up_Area_typ.shp")
    }
    
    # Folders to ignore
    ignore_dirs = [".git", ".venv", "dataset_yolo", "runs", "node_modules"]
    
    found_any = False
    
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if not os.path.isdir(item_path) or item in ignore_dirs:
            continue
            
        # Check if folder name suggests it's a training set (e.g., contains 'Training' or 'dataSet')
        # OR if it starts with state prefix
        state = None
        if "CG" in item.upper():
            state = "CG"
        elif "PB" in item.upper() or "PUNJAB" in item.upper():
            state = "PB"
            
        if not state:
            continue
            
        shp_path = shp_map.get(state)
        if not shp_path or not os.path.exists(shp_path):
            continue

        # Check if folder contains relevant image files
        image_files = [f for f in os.listdir(item_path) if f.lower().endswith(('.ecw', '.tif', '.tiff'))]
        if not image_files:
            continue
            
        found_any = True
        print(f"\n--- Processing Data Folder: {item} (State: {state}) ---")
        
        for img_file in image_files:
            img_path = os.path.join(item_path, img_file)
            print(f"Processing Village: {img_file}")
            try:
                create_yolo_tiles(img_path, shp_path, output_dir)
            except Exception as e:
                print(f"Error processing {img_file}: {e}")

    if not found_any:
        print("No valid training data folders found. Ensure your folders contain 'CG' or 'PB' in their names.")
    else:
        print("\nBatch processing complete. Tiles saved to 'dataset_yolo' folder.")

if __name__ == "__main__":
    discover_and_process()
