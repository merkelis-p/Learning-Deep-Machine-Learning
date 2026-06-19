from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image, ImageDraw
import io
import os
import sys
import numpy as np
import json

app = Flask(__name__, static_folder='static')
CORS(app)

# Cityscapes trainId mapping (19 training classes that the model actually outputs)
# These are the classes used for training (ignoring void/unlabeled classes)
class_names = [
    'road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light',
    'traffic sign', 'vegetation', 'terrain', 'sky', 'person', 'rider',
    'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle'
]

# Official Cityscapes colors for trainIds
COLOR_PALETTE = [
    [128, 64, 128],   # 0: road (purple)
    [244, 35, 232],   # 1: sidewalk (pink)
    [70, 70, 70],     # 2: building (dark gray)
    [102, 102, 156],  # 3: wall (purple-gray)
    [190, 153, 153],  # 4: fence (light pink-gray)
    [153, 153, 153],  # 5: pole (gray)
    [250, 170, 30],   # 6: traffic light (orange)
    [220, 220, 0],    # 7: traffic sign (yellow)
    [107, 142, 35],   # 8: vegetation (olive green)
    [152, 251, 152],  # 9: terrain (light green)
    [70, 130, 180],   # 10: sky (steel blue)
    [220, 20, 60],    # 11: person (crimson)
    [255, 0, 0],      # 12: rider (red)
    [0, 0, 142],      # 13: car (dark blue)
    [0, 0, 70],       # 14: truck (darker blue)
    [0, 60, 100],     # 15: bus (blue)
    [0, 80, 100],     # 16: train (blue-green)
    [0, 0, 230],      # 17: motorcycle (blue)
    [119, 11, 32]     # 18: bicycle (dark red)
]
model = None
transform = None
device = None

try:
    import torch
    import torchvision.transforms as transforms
    from model import UNet
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_channels = 3
    out_channels = 34  # Cityscapes has 34 classes
    model_path = 'checkpoint.pth.tar'
    
    model = UNet(in_channels=in_channels, out_channels=out_channels).to(device)
    
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model.eval()
        print(f"✓ Model loaded successfully from {model_path}")
    else:
        print(f"⚠️  Model file not found: {model_path}")
        model = None
    
    transform = transforms.Compose([
        transforms.Resize((512, 1024)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    print(f"✓ Device: {device}")
except ImportError as e:
    print(f"⚠️  Warning: PyTorch not available - {e}")
    print(f"⚠️  Python version: {sys.version}")
    print(f"⚠️  Install PyTorch with: pip install torch torchvision")
    print(f"⚠️  Server will run in demo mode")
except Exception as e:
    print(f"✗ Failed to load model: {e}")
    print(f"⚠️  Server will run in demo mode")

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/list-images')
def list_images():
    """List available images from frankfurt folder with pagination"""
    frankfurt_path = os.path.join(os.path.dirname(__file__), 'frankfurt')
    if not os.path.exists(frankfurt_path):
        return jsonify({'images': [], 'total': 0, 'hasMore': False})
    
    offset = int(request.args.get('offset', 0))
    limit = int(request.args.get('limit', 30))
    
    all_images = [f for f in os.listdir(frankfurt_path) 
                  if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    all_images = sorted(all_images)
    
    total = len(all_images)
    images = all_images[offset:offset + limit]
    has_more = (offset + limit) < total
    
    return jsonify({
        'images': images,
        'total': total,
        'hasMore': has_more,
        'offset': offset,
        'limit': limit
    })

@app.route('/api/frankfurt-images/<filename>', methods=['GET'])
@app.route('/frankfurt/<filename>', methods=['GET'])
def get_frankfurt_image(filename):
    """Serve a specific frankfurt image.

    Added alias route `/frankfurt/<filename>` so frontend requests to
    `/frankfurt/<name>` (legacy behavior) don't 404.
    """
    try:
        return send_from_directory('frankfurt', filename)
    except Exception as e:
        return jsonify({'error': str(e)}), 404

import base64
from io import BytesIO
import torch.nn.functional as F

# This color palette matches the trainId classes (same as above for consistency)
COLOR_PALETTE = [
    [128, 64, 128],   # 0: road (purple)
    [244, 35, 232],   # 1: sidewalk (pink)
    [70, 70, 70],     # 2: building (dark gray)
    [102, 102, 156],  # 3: wall (purple-gray)
    [190, 153, 153],  # 4: fence (light pink-gray)
    [153, 153, 153],  # 5: pole (gray)
    [250, 170, 30],   # 6: traffic light (orange)
    [220, 220, 0],    # 7: traffic sign (yellow)
    [107, 142, 35],   # 8: vegetation (olive green)
    [152, 251, 152],  # 9: terrain (light green)
    [70, 130, 180],   # 10: sky (steel blue)
    [220, 20, 60],    # 11: person (crimson)
    [255, 0, 0],      # 12: rider (red)
    [0, 0, 142],      # 13: car (dark blue)
    [0, 0, 70],       # 14: truck (darker blue)
    [0, 60, 100],     # 15: bus (blue)
    [0, 80, 100],     # 16: train (blue-green)
    [0, 0, 230],      # 17: motorcycle (blue)
    [119, 11, 32]     # 18: bicycle (dark red)
]

def create_segmentation_overlay(prediction_mask, original_size):
    """Create a colored segmentation mask"""
    import torch.nn.functional as F
    
    # prediction_mask should be 2D [H, W]
    if prediction_mask.dim() == 1:
        # If it's 1D, we need to reshape it back to 2D
        # Assuming it came from a [1, H, W] that was squeezed too much
        side = int(np.sqrt(prediction_mask.numel()))
        prediction_mask = prediction_mask.reshape(side, side)
    
    # Add batch and channel dimensions for interpolation [1, 1, H, W]
    prediction_resized = F.interpolate(
        prediction_mask.unsqueeze(0).unsqueeze(0).float(),
        size=(original_size[1], original_size[0]),  # (height, width)
        mode='nearest'
    ).squeeze().cpu().numpy().astype(np.uint8)
    
    # Create RGB image from prediction
    height, width = prediction_resized.shape
    rgb_mask = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Map each class to its color
    unique_classes = np.unique(prediction_resized)
    for class_idx in unique_classes:
        if class_idx < len(COLOR_PALETTE):
            mask = prediction_resized == class_idx
            rgb_mask[mask] = COLOR_PALETTE[class_idx]
    
    # Convert to PIL Image and then to base64
    mask_img = Image.fromarray(rgb_mask)
    buffered = BytesIO()
    mask_img.save(buffered, format="PNG")
    mask_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    return mask_base64

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if model is None or transform is None:
            return jsonify({
                'error': 'Model not loaded. Please install PyTorch: pip install torch torchvision',
                'demo_mode': True
            }), 503

        # Get original filename if available (for ground truth lookup)
        original_filename = request.form.get('filename', '')

        import torch
        import torchvision.transforms as transforms
        
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        original_size = img.size
        
        # Apply transform and keep the preprocessed tensor
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        # Create preprocessed image visualization (denormalize for display)
        # This shows the actual 512x1024 normalized image that goes into the model
        preprocessed_img = img_tensor.squeeze(0).cpu().clone()
        # Denormalize using ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        preprocessed_img = preprocessed_img * std + mean
        preprocessed_img = torch.clamp(preprocessed_img, 0, 1)
        
        # Convert to PIL Image (keep at model input size: 512x1024)
        preprocessed_pil = transforms.ToPILImage()(preprocessed_img)
        
        # Convert to base64
        buffered = io.BytesIO()
        preprocessed_pil.save(buffered, format="PNG")
        preprocessed_base64 = base64.b64encode(buffered.getvalue()).decode()
        preprocessed_image_src = f"data:image/png;base64,{preprocessed_base64}"
        with torch.no_grad():
            outputs = model(img_tensor)
            # For segmentation, get the class with highest probability for each pixel
            # outputs shape: [1, num_classes, H, W]
            predictions = torch.argmax(outputs, dim=1)  # Shape: [1, H, W]
            predictions = predictions.squeeze(0)  # Shape: [H, W] - remove batch dimension only
            
            # Debug: print shape
            print(f"Predictions shape: {predictions.shape}")
            
            # Get unique classes in the prediction
            unique_classes = torch.unique(predictions).cpu().numpy()
            
            # Calculate percentage of each class in the image
            total_pixels = predictions.numel()
            class_percentages = {}
            class_details = []
            
            for class_idx in unique_classes:
                count = (predictions == class_idx).sum().item()
                percentage = (count / total_pixels) * 100
                if class_idx < len(class_names):
                    class_name = class_names[class_idx]
                else:
                    class_name = f"class_{class_idx}"
                class_percentages[class_name] = round(percentage, 2)
                
                # Add color info for legend
                color = COLOR_PALETTE[class_idx % len(COLOR_PALETTE)]
                class_details.append({
                    'name': class_name,
                    'percentage': round(percentage, 2),
                    'color': f"rgb({color[0]}, {color[1]}, {color[2]})"
                })
            
            # Sort by percentage
            sorted_classes = sorted(class_percentages.items(), key=lambda x: x[1], reverse=True)
            class_details.sort(key=lambda x: x['percentage'], reverse=True)
            top_class = sorted_classes[0] if sorted_classes else ('unknown', 0)
            
            # Create segmentation overlay
            mask_base64 = create_segmentation_overlay(predictions, original_size)
            
            # Create class map for pixel lookups (resized to match original image)
            prediction_resized = F.interpolate(
                predictions.unsqueeze(0).unsqueeze(0).float(),
                size=(original_size[1], original_size[0]),  # (height, width)
                mode='nearest'
            ).squeeze().cpu().numpy().astype(np.uint8)
            
            # Store as flat list for easier transfer
            class_map = prediction_resized.flatten().tolist()
            
            # Check if ground truth is available
            metrics = None
            if original_filename:
                gt_path = get_ground_truth_path(original_filename)
                if gt_path:
                    try:
                        gt_mask = create_ground_truth_mask(gt_path, original_size[0], original_size[1])
                        metrics = calculate_metrics(prediction_resized, gt_mask)
                    except Exception as e:
                        print(f"Error calculating metrics: {e}")

        response_data = {
            'success': True,
            'prediction': top_class[0],
            'confidence': top_class[1] / 100.0,
            'probabilities': dict(sorted_classes[:10]),
            'class_details': class_details,
            'segmentation_mask': f"data:image/png;base64,{mask_base64}",
            'segmentation_info': {
                'total_classes_detected': len(unique_classes),
                'image_size': f"{original_size[0]}x{original_size[1]}"
            },
            'class_map': class_map,
            'class_map_dimensions': {
                'width': original_size[0],
                'height': original_size[1]
            },
            'has_ground_truth': metrics is not None,
            'preprocessed_image': preprocessed_image_src
        }
        
        if metrics:
            response_data['metrics'] = metrics
            
        return jsonify(response_data)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'model': 'UNet Segmentation',
        'model_loaded': model is not None,
        'classes': len(class_names),
        'sample_classes': class_names[:10],
        'device': str(device) if device else 'N/A',
        'python_version': sys.version
    })

def get_ground_truth_path(image_filename):
    """Get the corresponding ground truth JSON file path for an image"""
    # frankfurt_000000_000294_leftImg8bit.png -> frankfurt_000000_000294_gtFine_polygons.json
    base_name = image_filename.replace('_leftImg8bit.png', '')
    gt_filename = f"{base_name}_gtFine_polygons.json"
    gt_path = os.path.join(os.path.dirname(__file__), 'frankfurt-val', gt_filename)
    return gt_path if os.path.exists(gt_path) else None

def create_ground_truth_mask(gt_json_path, img_width, img_height):
    """Create a segmentation mask from ground truth JSON polygons"""
    with open(gt_json_path, 'r') as f:
        gt_data = json.load(f)
    
    # Create blank mask
    mask = np.zeros((img_height, img_width), dtype=np.uint8)
    
    # Draw each polygon
    for obj in gt_data['objects']:
        label = obj['label']
        if label in class_names:
            class_id = class_names.index(label)
            polygon = obj['polygon']
            
            # Create PIL image to draw polygon
            img = Image.new('L', (img_width, img_height), 0)
            draw = ImageDraw.Draw(img)
            draw.polygon([tuple(p) for p in polygon], fill=class_id)
            
            # Merge with main mask
            poly_mask = np.array(img)
            mask[poly_mask > 0] = class_id
    
    return mask

def calculate_metrics(predicted_mask, ground_truth_mask):
    """Calculate accuracy metrics between predicted and ground truth"""
    # Pixel-wise accuracy
    correct_pixels = np.sum(predicted_mask == ground_truth_mask)
    total_pixels = predicted_mask.size
    pixel_accuracy = (correct_pixels / total_pixels) * 100
    
    # Per-class IoU (Intersection over Union)
    iou_scores = {}
    present_classes = np.unique(np.concatenate([predicted_mask.flatten(), ground_truth_mask.flatten()]))
    
    for class_id in present_classes:
        if class_id >= len(class_names):
            continue
            
        pred_mask = (predicted_mask == class_id)
        gt_mask = (ground_truth_mask == class_id)
        
        intersection = np.sum(pred_mask & gt_mask)
        union = np.sum(pred_mask | gt_mask)
        
        if union > 0:
            iou = (intersection / union) * 100
            iou_scores[class_names[class_id]] = round(iou, 2)
    
    # Mean IoU
    mean_iou = np.mean(list(iou_scores.values())) if iou_scores else 0
    
    return {
        'pixel_accuracy': round(pixel_accuracy, 2),
        'mean_iou': round(mean_iou, 2),
        'per_class_iou': iou_scores
    }

@app.route('/api/ground-truth/<filename>', methods=['GET'])
def get_ground_truth(filename):
    """Get ground truth segmentation for a frankfurt image"""
    try:
        gt_path = get_ground_truth_path(filename)
        if not gt_path:
            return jsonify({'error': 'Ground truth not found', 'has_ground_truth': False}), 404
        
        # Load ground truth JSON
        with open(gt_path, 'r') as f:
            gt_data = json.load(f)
        
        img_width = gt_data['imgWidth']
        img_height = gt_data['imgHeight']
        
        # Create ground truth mask
        gt_mask = create_ground_truth_mask(gt_path, img_width, img_height)
        
        # Calculate class distribution
        unique_classes = np.unique(gt_mask)
        total_pixels = gt_mask.size
        class_details = []
        
        for class_id in unique_classes:
            if class_id >= len(class_names):
                continue
            count = np.sum(gt_mask == class_id)
            percentage = (count / total_pixels) * 100
            color = COLOR_PALETTE[class_id % len(COLOR_PALETTE)]
            
            class_details.append({
                'name': class_names[class_id],
                'percentage': round(percentage, 2),
                'color': f"rgb({color[0]}, {color[1]}, {color[2]})"
            })
        
        class_details.sort(key=lambda x: x['percentage'], reverse=True)
        
        # Create colored mask image
        rgb_mask = np.zeros((img_height, img_width, 3), dtype=np.uint8)
        for class_id in unique_classes:
            if class_id < len(COLOR_PALETTE):
                mask = gt_mask == class_id
                rgb_mask[mask] = COLOR_PALETTE[class_id]
        
        mask_img = Image.fromarray(rgb_mask)
        buffered = BytesIO()
        mask_img.save(buffered, format="PNG")
        mask_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        return jsonify({
            'has_ground_truth': True,
            'ground_truth_mask': f"data:image/png;base64,{mask_base64}",
            'class_details': class_details,
            'class_map': gt_mask.flatten().tolist(),
            'class_map_dimensions': {
                'width': img_width,
                'height': img_height
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e), 'has_ground_truth': False}), 500


@app.route('/script.js', methods=['GET'])
def get_script():
    """Serve the script.js file"""
    return send_from_directory('static', 'script.js')

@app.route('/styles.css', methods=['GET'])
def get_styles():
    """Serve the styles.css file"""
    return send_from_directory('static', 'styles.css')


if __name__ == '__main__':
    os.makedirs('static', exist_ok=True)
    print(f"\n🚀 Server starting on http://localhost:4470")
    if model:
        print(f"📱 Device: {device}")
        print(f"🎯 Model: UNet Segmentation")
        print(f"🏷️  Classes: {len(class_names)} (Cityscapes full dataset)")
        print(f"🎨 Colors: {len(COLOR_PALETTE)} color mappings")
    else:
        print(f"⚠️  Running in demo mode - PyTorch not available")
    print(f"🌐 Open http://localhost:4470 in your browser\n")
    app.run(debug=True, host='0.0.0.0', port=4470)
