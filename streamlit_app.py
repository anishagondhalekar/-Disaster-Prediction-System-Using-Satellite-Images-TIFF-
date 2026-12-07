import streamlit as st
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import pandas as pd
from PIL import Image
import json
#  streamlit run streamlit_app.py
# Optional imports
try:
    import rasterio
    from rasterio.windows import Window
except Exception:
    rasterio = None

try:
    import tensorflow as tf
    from tensorflow import keras
except Exception:
    tf = None
    keras = None

try:
    import geopandas as gpd
except Exception:
    gpd = None

# Configuration
DATA_ROOT = 'urban-tree-detection-data'
IMAGES_DIR = os.path.join(DATA_ROOT, 'images')
CSV_DIR = os.path.join(DATA_ROOT, 'csv')
JSON_DIR = os.path.join(DATA_ROOT, 'json')
LOGS_DIR = 'logs'
WEIGHTS_BEST = os.path.join(LOGS_DIR, 'weights.best.weights.h5')
WEIGHTS_LATEST = os.path.join(LOGS_DIR, 'weights.latest.weights.h5')

st.set_page_config(layout='wide', page_title='🌳 Deforestation Detection System')

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2E7D32;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
    }
    .danger-box {
        background-color: #f8d7da;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #dc3545;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">🌳 Deforestation Detection System</p>', unsafe_allow_html=True)
st.markdown('### AI-Powered Forest Monitoring and Change Detection')

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'detected_trees' not in st.session_state:
    st.session_state.detected_trees = None

# Utility Functions
@st.cache_data
def list_images():
    """List all available images"""
    if not os.path.isdir(IMAGES_DIR):
        return []
    files = sorted([f for f in os.listdir(IMAGES_DIR) 
                   if f.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg'))])
    return files

@st.cache_data
def read_image(path):
    """Read image from various formats"""
    if rasterio is not None and path.lower().endswith(('.tif', '.tiff')):
        try:
            with rasterio.open(path) as src:
                nb = src.count
                bands = min(3, nb)
                arr = src.read(tuple(range(1, bands + 1)))
                img = np.transpose(arr, (1, 2, 0))
                
                if img.ndim == 2 or img.shape[2] == 1:
                    img = np.repeat(img[:, :, :1], 3, axis=2)
                
                # Normalize if needed
                if img.dtype != np.uint8:
                    img = img.astype(np.float32)
                    for i in range(img.shape[2]):
                        band = img[:, :, i]
                        pmin, pmax = np.percentile(band[band > 0], [2, 98])
                        img[:, :, i] = np.clip((band - pmin) / (pmax - pmin) * 255, 0, 255)
                    img = img.astype(np.uint8)
                
                return img
        except Exception as e:
            st.warning(f"Rasterio failed: {e}, trying PIL")
    
    # Fallback to PIL
    img = Image.open(path)
    img = np.array(img)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.shape[2] > 3:
        img = img[:, :, :3]
    return img

def read_csv_points(csv_path):
    """Read tree points from CSV"""
    if not os.path.exists(csv_path):
        return np.zeros((0, 2), dtype=int)
    try:
        df = pd.read_csv(csv_path)
        if 'x' in df.columns and 'y' in df.columns:
            return np.stack([df['x'].values, df['y'].values], axis=1).astype(int)
        elif df.shape[1] >= 2:
            return df.iloc[:, :2].values.astype(int)
    except Exception:
        pass
    return np.zeros((0, 2), dtype=int)

def read_geojson_points(json_path):
    """Read tree points from GeoJSON"""
    if not os.path.exists(json_path):
        return np.zeros((0, 2), dtype=int)
    
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        coords = []
        if isinstance(data, dict) and 'features' in data:
            for feature in data['features']:
                geom = feature.get('geometry', {})
                props = feature.get('properties', {})
                
                # Try to get pixel coordinates from properties
                if 'x' in props and 'y' in props:
                    coords.append([props['x'], props['y']])
                elif geom.get('type') == 'Point':
                    x, y = geom['coordinates'][:2]
                    coords.append([x, y])
        
        if len(coords) > 0:
            return np.array(coords).astype(int)
    except Exception as e:
        st.warning(f"Error reading GeoJSON: {e}")
    
    return np.zeros((0, 2), dtype=int)

def load_model(weights_path):
    """Load the trained model"""
    if tf is None or keras is None:
        st.error("TensorFlow not available. Please install tensorflow.")
        return None
    
    try:
        # Define a simple U-Net architecture (adjust based on your actual model)
        model = create_model()
        model.load_weights(weights_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def create_model(input_shape=(256, 256, 3)):
    """Create model architecture (simplified U-Net)"""
    from tensorflow.keras import layers, models
    
    inputs = layers.Input(shape=input_shape)
    
    # Encoder
    c1 = layers.Conv2D(64, 3, activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(64, 3, activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D(2)(c1)
    
    c2 = layers.Conv2D(128, 3, activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(128, 3, activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D(2)(c2)
    
    c3 = layers.Conv2D(256, 3, activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(256, 3, activation='relu', padding='same')(c3)
    p3 = layers.MaxPooling2D(2)(c3)
    
    # Bottleneck
    c4 = layers.Conv2D(512, 3, activation='relu', padding='same')(p3)
    c4 = layers.Conv2D(512, 3, activation='relu', padding='same')(c4)
    
    # Decoder
    u5 = layers.UpSampling2D(2)(c4)
    u5 = layers.concatenate([u5, c3])
    c5 = layers.Conv2D(256, 3, activation='relu', padding='same')(u5)
    c5 = layers.Conv2D(256, 3, activation='relu', padding='same')(c5)
    
    u6 = layers.UpSampling2D(2)(c5)
    u6 = layers.concatenate([u6, c2])
    c6 = layers.Conv2D(128, 3, activation='relu', padding='same')(u6)
    c6 = layers.Conv2D(128, 3, activation='relu', padding='same')(c6)
    
    u7 = layers.UpSampling2D(2)(c6)
    u7 = layers.concatenate([u7, c1])
    c7 = layers.Conv2D(64, 3, activation='relu', padding='same')(u7)
    c7 = layers.Conv2D(64, 3, activation='relu', padding='same')(c7)
    
    outputs = layers.Conv2D(1, 1, activation='sigmoid')(c7)
    
    model = models.Model(inputs=[inputs], outputs=[outputs])
    return model

def detect_trees_with_model(img, model, patch_size=256, threshold=0.5):
    """Detect trees using the trained model"""
    h, w = img.shape[:2]
    detections = []
    
    # Normalize image
    img_norm = img.astype(np.float32) / 255.0
    
    # Sliding window detection
    stride = patch_size // 2
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            patch = img_norm[y:y+patch_size, x:x+patch_size]
            
            if patch.shape[:2] != (patch_size, patch_size):
                continue
            
            # Predict
            patch_batch = np.expand_dims(patch, axis=0)
            pred = model.predict(patch_batch, verbose=0)[0, :, :, 0]
            
            # Find local maxima
            pred_thresh = pred > threshold
            if pred_thresh.any():
                # Simple blob detection
                from scipy import ndimage
                labeled, num_features = ndimage.label(pred_thresh)
                
                for i in range(1, num_features + 1):
                    mask = labeled == i
                    if mask.sum() < 5:  # Minimum size
                        continue
                    
                    # Find centroid
                    coords = np.argwhere(mask)
                    cy, cx = coords.mean(axis=0)
                    
                    # Convert to global coordinates
                    global_x = int(x + cx)
                    global_y = int(y + cy)
                    confidence = pred[mask].mean()
                    
                    detections.append([global_x, global_y, confidence])
    
    # Remove duplicates (non-maximum suppression)
    if len(detections) > 0:
        detections = np.array(detections)
        detections = nms(detections, radius=20)
    else:
        detections = np.zeros((0, 3))
    
    return detections

def nms(detections, radius=20):
    """Non-maximum suppression for overlapping detections"""
    if len(detections) == 0:
        return detections
    
    # Sort by confidence
    detections = detections[detections[:, 2].argsort()[::-1]]
    
    keep = []
    while len(detections) > 0:
        keep.append(detections[0])
        if len(detections) == 1:
            break
        
        # Calculate distances
        dists = np.sqrt((detections[1:, 0] - detections[0, 0])**2 + 
                       (detections[1:, 1] - detections[0, 1])**2)
        
        # Keep only distant detections
        detections = detections[1:][dists > radius]
    
    return np.array(keep) if len(keep) > 0 else np.zeros((0, 3))

def compute_grid_statistics(points, width, height, window_size):
    """Compute tree count statistics for grid patches"""
    if points.shape[0] == 0:
        nx = int(np.ceil(width / window_size))
        ny = int(np.ceil(height / window_size))
        return np.zeros((ny, nx), dtype=int)
    
    xs = points[:, 0]
    ys = points[:, 1]
    
    xedges = np.arange(0, width + 1, window_size)
    yedges = np.arange(0, height + 1, window_size)
    
    H, _, _ = np.histogram2d(xs, ys, bins=[xedges, yedges])
    return H.T.astype(int)

def visualize_detections(img, points, title='Tree Detections', marker_size=5, color='lime'):
    """Visualize detected trees on image"""
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(img)
    
    if points.shape[0] > 0:
        ax.scatter(points[:, 0], points[:, 1], 
                  c=color, s=marker_size, alpha=0.6, edgecolors='white', linewidths=0.5)
    
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    return fig

def visualize_change_detection(img, grid_loss, window_size, loss_threshold, title='Deforestation Analysis'):
    """Visualize areas of tree loss"""
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(img, alpha=0.7)
    
    ny, nx = grid_loss.shape
    
    # Create heatmap overlay
    for y in range(ny):
        for x in range(nx):
            loss = grid_loss[y, x]
            if loss >= loss_threshold:
                alpha = min(0.6, loss / (loss_threshold * 3))
                rect = Rectangle((x * window_size, y * window_size), 
                               window_size, window_size,
                               linewidth=2, edgecolor='red', 
                               facecolor='red', alpha=alpha)
                ax.add_patch(rect)
                
                # Add text label
                if loss >= loss_threshold * 1.5:
                    ax.text(x * window_size + window_size/2, 
                           y * window_size + window_size/2,
                           f'-{int(loss)}', 
                           color='white', fontsize=8, 
                           ha='center', va='center',
                           fontweight='bold',
                           bbox=dict(boxstyle='round', facecolor='red', alpha=0.7))
    
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    return fig

# Main UI
images = list_images()

if len(images) == 0:
    st.error(f'❌ No images found in {IMAGES_DIR}. Please add TIFF/PNG/JPG images to the directory.')
    st.stop()

# Sidebar
with st.sidebar:
    st.header('⚙️ Configuration')
    
    # Model selection
    st.subheader('Model Settings')
    use_model = st.checkbox('Use AI Model for Detection', value=False)
    
    if use_model:
        weights_choice = st.radio('Model Weights', 
                                  ['Best Weights', 'Latest Weights'],
                                  help='Choose which trained weights to use')
        weights_path = WEIGHTS_BEST if weights_choice == 'Best Weights' else WEIGHTS_LATEST
        
        if not os.path.exists(weights_path):
            st.warning(f'⚠️ Weights file not found: {weights_path}')
            use_model = False
        else:
            if st.button('🔄 Load Model'):
                with st.spinner('Loading model...'):
                    st.session_state.model = load_model(weights_path)
                    if st.session_state.model:
                        st.success('✅ Model loaded successfully!')
            
            if st.session_state.model is not None:
                st.info('✅ Model ready')
                detection_threshold = st.slider('Detection Confidence', 
                                               0.1, 0.9, 0.5, 0.05,
                                               help='Minimum confidence for tree detection')
    
    st.markdown('---')
    
    # Image selection
    st.subheader('Image Selection')
    img_choice = st.selectbox('📁 Select Image', images)
    
    if not use_model or st.session_state.model is None:
        src_choice = st.selectbox('Tree Data Source', 
                                 ['CSV', 'JSON', 'Both'],
                                 help='Source of existing tree annotations')
    
    st.markdown('---')
    
    # Analysis settings
    st.subheader('Analysis Parameters')
    window_size = st.slider('Grid Patch Size (pixels)', 
                            64, 2048, 256, 32,
                            help='Size of grid cells for density analysis')
    
    density_threshold = st.slider('Low Density Threshold', 
                                 0, 50, 50, 1,
                                 help='Minimum trees per patch')
    
    st.markdown('---')
    
    # Change detection
    st.subheader('Change Detection')
    compare_mode = st.checkbox('🔍 Enable Change Detection',
                              help='Compare with baseline to detect deforestation')
    
    if compare_mode:
        baseline_img = st.selectbox('Baseline Image', 
                                   images,
                                   index=max(0, images.index(img_choice) - 1) if img_choice in images else 0)
        loss_threshold = st.slider('Loss Threshold (trees)', 
                      1, 50, 50, 1,
                      help='Minimum tree loss to flag as deforestation')

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.header('📊 Current Image Analysis')
    
    # Load and display image
    img_path = os.path.join(IMAGES_DIR, img_choice)
    img = read_image(img_path)
    h, w = img.shape[:2]
    
    st.image(img, caption=f'{img_choice} ({w}x{h} pixels)', use_container_width=True)
    
    # Detect or load trees
    name = os.path.splitext(img_choice)[0]
    
    if use_model and st.session_state.model is not None:
        if st.button('🔍 Detect Trees with AI'):
            with st.spinner('Analyzing image...'):
                detections = detect_trees_with_model(
                    img, st.session_state.model, 
                    patch_size=256, 
                    threshold=detection_threshold
                )
                st.session_state.detected_trees = detections
                st.success(f'✅ Detected {len(detections)} trees')
        
        if st.session_state.detected_trees is not None:
            pts = st.session_state.detected_trees[:, :2].astype(int)
        else:
            pts = np.zeros((0, 2), dtype=int)
    else:
        # Load from files
        csv_path = os.path.join(CSV_DIR, f'{name}.csv')
        json_path = os.path.join(JSON_DIR, f'{name}.json')
        
        pts_csv = read_csv_points(csv_path) if src_choice.lower() in ('csv', 'both') else np.zeros((0, 2), int)
        pts_json = read_geojson_points(json_path) if src_choice.lower() in ('json', 'both') else np.zeros((0, 2), int)
        
        if src_choice.lower() == 'both' and (pts_csv.shape[0] > 0 or pts_json.shape[0] > 0):
            pts = np.vstack([p for p in [pts_csv, pts_json] if p.shape[0] > 0])
        elif src_choice.lower() == 'csv':
            pts = pts_csv
        else:
            pts = pts_json
    
    # Compute statistics
    grid_counts = compute_grid_statistics(pts, w, h, window_size)
    
    # Metrics
    st.subheader('📈 Statistics')
    
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    with metric_col1:
        st.metric('🌳 Total Trees', f'{pts.shape[0]:,}')
    with metric_col2:
        avg_density = pts.shape[0] / ((w * h) / (window_size ** 2)) if pts.shape[0] > 0 else 0
        st.metric('📊 Avg Density', f'{avg_density:.1f} trees/patch')
    with metric_col3:
        low_density = (grid_counts < density_threshold).sum()
        st.metric('⚠️ Low Density Patches', low_density)
    
    # Visualization
    fig1 = visualize_detections(img, pts, 
                               title=f'Tree Locations ({pts.shape[0]} trees)',
                               marker_size=10)
    st.pyplot(fig1)

with col2:
    st.header('🔬 Detailed Analysis')
    
    # Density heatmap with gradient coloring (green=safe, red=at-risk)
    fig_density, ax_density = plt.subplots(figsize=(12, 10))
    ax_density.imshow(img, alpha=0.5)
    
    ny, nx = grid_counts.shape
    deforestation_risk_patches = []
    safe_patches = 0
    at_risk_patches = 0
    
    for y in range(ny):
        for x in range(nx):
            count = grid_counts[y, x]
            
            # Gradient coloring: green (safe) to red (at-risk/deforestation)
            if count >= density_threshold:
                # Safe zone: green - intensity increases with tree count above threshold
                intensity = min(1.0, count / (density_threshold * 2))
                color = (0, 0.8 * intensity, 0)  # Green gradient
                alpha = 0.2 + (0.2 * intensity)  # 0.2 to 0.4
                safe_patches += 1
            else:
                # At-risk zone: red - intensity increases as tree count decreases below threshold
                deficit = density_threshold - count
                intensity = min(1.0, deficit / density_threshold)
                color = (1, 0, 0)  # Red
                alpha = 0.3 + (0.3 * intensity)  # 0.3 to 0.6
                at_risk_patches += 1
                deforestation_risk_patches.append((x, y, count, deficit))
            
            rect = Rectangle((x * window_size, y * window_size),
                           window_size, window_size,
                           linewidth=1, edgecolor=color,
                           facecolor=color, alpha=alpha)
            ax_density.add_patch(rect)
    
    ax_density.set_title('Tree Density Heatmap (🟢 Green=Safe, 🔴 Red=At-Risk)', fontsize=16, fontweight='bold')
    ax_density.axis('off')
    plt.tight_layout()
    st.pyplot(fig_density)
    
    # Deforestation risk summary
    st.markdown('---')
    st.subheader('🚨 Deforestation Risk Assessment')
    
    risk_col1, risk_col2, risk_col3 = st.columns(3)
    with risk_col1:
        st.metric('🟢 Safe Patches', safe_patches, help='Patches with trees ≥ threshold')
    with risk_col2:
        st.metric('🔴 At-Risk Patches', at_risk_patches, help='Patches with trees < threshold')
    with risk_col3:
        risk_percentage = (at_risk_patches / (ny * nx) * 100) if (ny * nx) > 0 else 0
        st.metric('⚠️ Risk Level', f'{risk_percentage:.1f}%')
    
    # Show high-risk patches (most critical deforestation areas)
    if deforestation_risk_patches:
        st.markdown('**High-Risk Areas (Potential Deforestation Zones):**')
        deforestation_risk_patches.sort(key=lambda x: x[3], reverse=True)
        
        risk_data = []
        for x, y, count, deficit in deforestation_risk_patches[:10]:
            pixel_x = x * window_size
            pixel_y = y * window_size
            risk_data.append({
                'Location': f'({pixel_x}, {pixel_y})',
                'Current Trees': int(count),
                'Threshold': int(density_threshold),
                'Trees Needed': int(deficit),
                'Deficit %': f'{(deficit / density_threshold * 100):.1f}%'
            })
        
        risk_df = pd.DataFrame(risk_data)
        st.dataframe(risk_df, use_container_width=True, hide_index=True)
    
    # Density distribution with threshold comparison
    st.subheader('📊 Density Distribution vs Threshold')
    fig_hist, ax_hist = plt.subplots(figsize=(10, 4))
    
    # Separate data into safe and at-risk
    safe_data = grid_counts.flatten()[grid_counts.flatten() >= density_threshold]
    at_risk_data = grid_counts.flatten()[grid_counts.flatten() < density_threshold]
    
    ax_hist.hist(safe_data, bins=20, color='#2E7D32', alpha=0.7, label='Safe (≥ Threshold)', edgecolor='black')
    ax_hist.hist(at_risk_data, bins=20, color='#d32f2f', alpha=0.7, label='At-Risk (< Threshold)', edgecolor='black')
    ax_hist.axvline(density_threshold, color='black', linestyle='--', linewidth=2.5, label=f'Threshold ({int(density_threshold)})')
    
    ax_hist.set_xlabel('Trees per Patch', fontsize=12)
    ax_hist.set_ylabel('Number of Patches', fontsize=12)
    ax_hist.set_title(f'Tree Density Distribution (Threshold: {int(density_threshold)} trees)', fontsize=14, fontweight='bold')
    ax_hist.legend(loc='upper right')
    ax_hist.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    st.pyplot(fig_hist)
    
    # Add comparison statistics
    st.markdown('**Threshold Comparison:**')
    comparison_cols = st.columns(4)
    with comparison_cols[0]:
        st.metric('🌳 Max Trees/Patch', int(grid_counts.max()))
    with comparison_cols[1]:
        st.metric('📊 Mean Trees/Patch', f'{grid_counts.mean():.1f}')
    with comparison_cols[2]:
        st.metric('📉 Min Trees/Patch', int(grid_counts.min()))
    with comparison_cols[3]:
        patches_above = (grid_counts >= density_threshold).sum()
        percentage = (patches_above / grid_counts.size * 100) if grid_counts.size > 0 else 0
        st.metric('✅ Patches Above Threshold', f'{patches_above}/{grid_counts.size} ({percentage:.1f}%)')

# Change detection section
if compare_mode:
    st.markdown('---')
    st.header('🔥 Deforestation Change Detection')
    
    col3, col4 = st.columns([1, 1])
    
    with col3:
        # Load baseline
        baseline_path = os.path.join(IMAGES_DIR, baseline_img)
        baseline = read_image(baseline_path)
        st.image(baseline, caption=f'Baseline: {baseline_img}', use_container_width=True)
        
        # Load baseline trees
        base_name = os.path.splitext(baseline_img)[0]
        base_csv = os.path.join(CSV_DIR, f'{base_name}.csv')
        base_json = os.path.join(JSON_DIR, f'{base_name}.json')
        
        if use_model and st.session_state.model is not None:
            # Would need to detect on baseline too - simplified here
            base_pts = read_csv_points(base_csv)  # Fallback
        else:
            base_pts_csv = read_csv_points(base_csv)
            base_pts_json = read_geojson_points(base_json)
            
            if src_choice.lower() == 'both':
                base_pts = np.vstack([p for p in [base_pts_csv, base_pts_json] if p.shape[0] > 0]) if (base_pts_csv.shape[0] > 0 or base_pts_json.shape[0] > 0) else np.zeros((0, 2), int)
            elif src_choice.lower() == 'csv':
                base_pts = base_pts_csv
            else:
                base_pts = base_pts_json
        
        base_counts = compute_grid_statistics(base_pts, w, h, window_size)
        st.metric('🌳 Baseline Trees', f'{base_pts.shape[0]:,}')
    
    with col4:
        # Compute change
        loss_grid = base_counts - grid_counts
        total_loss = max(0, base_pts.shape[0] - pts.shape[0])
        loss_rate = (total_loss / base_pts.shape[0] * 100) if base_pts.shape[0] > 0 else 0
        
        affected_patches = (loss_grid >= loss_threshold).sum()
        
        # Show metrics
        loss_col1, loss_col2, loss_col3 = st.columns(3)
        with loss_col1:
            st.metric('🔻 Trees Lost', f'{total_loss:,}', 
                     delta=f'-{loss_rate:.1f}%', delta_color='inverse')
        with loss_col2:
            st.metric('🌳 Current Trees', f'{pts.shape[0]:,}')
        with loss_col3:
            st.metric('🚨 Affected Areas', affected_patches)
        
        # Alert level
        if loss_rate > 20:
            st.markdown('<div class="danger-box"><b>🚨 CRITICAL:</b> Severe deforestation detected!</div>', 
                       unsafe_allow_html=True)
        elif loss_rate > 10:
            st.markdown('<div class="warning-box"><b>⚠️ WARNING:</b> Significant tree loss detected</div>', 
                       unsafe_allow_html=True)
        else:
            st.info('✅ Tree loss within normal range')
    
    # Visualization
    fig_change = visualize_change_detection(img, loss_grid, window_size, loss_threshold,
                                           title=f'Deforestation Hotspots (≥{loss_threshold} trees lost)')
    st.pyplot(fig_change)
    
    # Detailed change stats
    st.subheader('📋 Change Summary')
    summary_data = {
        'Metric': ['Total Trees (Baseline)', 'Total Trees (Current)', 'Trees Lost', 
                  'Loss Rate', 'Patches Analyzed', 'Affected Patches', 'Severity'],
        'Value': [
            f'{base_pts.shape[0]:,}',
            f'{pts.shape[0]:,}',
            f'{total_loss:,}',
            f'{loss_rate:.2f}%',
            f'{ny * nx}',
            f'{affected_patches}',
            '🔴 High' if loss_rate > 20 else '🟡 Medium' if loss_rate > 10 else '🟢 Low'
        ]
    }
    st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)

# Footer
st.markdown('---')
st.markdown('''
### 📖 Instructions
1. **Model Detection**: Enable "Use AI Model" and load weights to detect trees automatically
2. **File-based Analysis**: Use existing CSV/JSON annotations for tree locations
3. **Change Detection**: Compare two images to identify deforestation areas
4. **Export**: Use the visualization tools to generate reports

**Note**: CSV files should have `x,y` columns with pixel coordinates. GeoJSON should contain Point geometries with pixel coordinates.
''')

# Export functionality
if pts.shape[0] > 0:
    st.sidebar.markdown('---')
    st.sidebar.subheader('💾 Export Results')
    
    if st.sidebar.button('Export Detection Data'):
        export_df = pd.DataFrame(pts, columns=['x', 'y'])
        csv_export = export_df.to_csv(index=False)
        st.sidebar.download_button(
            label='📥 Download CSV',
            data=csv_export,
            file_name=f'{name}_detections.csv',
            mime='text/csv'
        )