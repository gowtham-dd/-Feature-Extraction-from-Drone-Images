import rasterio
from rasterio.plot import show
import geopandas as gpd
import matplotlib.pyplot as plt
import os
from shapely.geometry import box

def inspect_village(image_path, shp_path):
    print(f"Inspecting Image: {image_path}")
    print(f"Inspecting Shapefile: {shp_path}")
    
    # Open the imagery
    with rasterio.open(image_path) as src:
        print(f"Image Bounds: {src.bounds}")
        print(f"Image CRS: {src.crs}")
        print(f"Image Dimensions: {src.width}x{src.height}")
        
        # Open the shapefile
        gdf = gpd.read_file(shp_path)
        print(f"Shapefile CRS: {gdf.crs}")
        
        # Ensure CRS matches (very important for alignment)
        if gdf.crs != src.crs:
            print(f"Reprojecting Shapefile from {gdf.crs} to {src.crs}")
            gdf = gdf.to_crs(src.crs)
            
        # Get a small window to visualize (drone images are too big to plot fully)
        # We'll take the center of the image
        cx, cy = (src.bounds.left + src.bounds.right) / 2, (src.bounds.bottom + src.bounds.top) / 2
        window_size = 500  # meters
        win_box = box(cx - window_size/2, cy - window_size/2, cx + window_size/2, cy + window_size/2)
        
        # Filter features that are in this window
        gdf_subset = gdf[gdf.intersects(win_box)]
        
        # Read the image window
        from rasterio.windows import from_bounds
        window = from_bounds(cx - window_size/2, cy - window_size/2, cx + window_size/2, cy + window_size/2, src.transform)
        img_subset = src.read(window=window)
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 10))
        show(img_subset, transform=src.window_transform(window), ax=ax)
        gdf_subset.plot(ax=ax, facecolor='none', edgecolor='red', linewidth=2)
        plt.title(f"Inspection: {os.path.basename(image_path)}")
        
        output_plot = "inspection_sample.png"
        plt.savefig(output_plot)
        print(f"Saved inspection plot to {output_plot}")

if __name__ == "__main__":
    # Example paths (adjust based on your actual local directory structure)
    img = r"CG_Training_dataSet_2\KUTRU_451189_AAKLANKA_451163_ORTHO_3857.ecw"
    shp = r"CG_shp-file\Built_Up_Area_type.shp"
    
    if os.path.exists(img) and os.path.exists(shp):
        inspect_village(img, shp)
    else:
        print("Paths not found. Please check directory structure.")
