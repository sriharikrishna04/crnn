import os
import argparse
import string
from tqdm import tqdm
import numpy as np
import cv2
import keras.backend as K
from keras.models import model_from_json, load_model

from utils import pad_image, resize_image, create_result_subdir
from STN.spatial_transformer import SpatialTransformer
from models import CRNN, CRNN_STN
from license_plate_config import cfg

def set_gpus():
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpus)[1:-1]

def create_output_directory():
    os.makedirs('eval', exist_ok=True)
    output_subdir = create_result_subdir('eval')
    print('Output directory: ' + output_subdir)
    return output_subdir

def collect_data():
    """Collect image files for evaluation"""
    if os.path.isfile(cfg.data_path):
        return [cfg.data_path]
    else:
        files = [os.path.join(cfg.data_path, f) for f in os.listdir(cfg.data_path) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]
        return files

def load_image(img_path):
    """Load image in grayscale or color"""
    if cfg.nb_channels == 1:
        return cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    else:
        return cv2.imread(img_path)

def extract_license_plate_region(img, bbox=None):
    """
    Extract license plate region from vehicle image
    If bbox is provided, use it; otherwise, assume the entire image is the license plate
    """
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        # Ensure coordinates are within image bounds
        height, width = img.shape[:2]
        x1 = max(0, min(x1, width))
        y1 = max(0, min(y1, height))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))
        
        license_plate = img[y1:y2, x1:x2]
    else:
        # Assume the entire image is the license plate
        license_plate = img
    
    return license_plate

def preprocess_license_plate(license_plate):
    """Preprocess license plate image for model input"""
    # Resize or pad the license plate to target size
    if license_plate.shape[1] / license_plate.shape[0] < 6.4:
        license_plate = pad_image(license_plate, (cfg.width, cfg.height), cfg.nb_channels)
    else:
        license_plate = resize_image(license_plate, (cfg.width, cfg.height))
    
    # Normalize and format for model input
    if cfg.nb_channels == 1:
        license_plate = license_plate.transpose([1, 0])
    else:
        license_plate = license_plate.transpose([1, 0, 2])
    
    license_plate = np.flip(license_plate, 1)
    license_plate = license_plate / 255.0
    
    if cfg.nb_channels == 1:
        license_plate = license_plate[:, :, np.newaxis]
    
    return license_plate

def predict_text(model, img):
    """Predict text from license plate image"""
    y_pred = model.predict(img[np.newaxis, :, :, :])
    shape = y_pred[:, 2:, :].shape
    ctc_decode = K.ctc_decode(y_pred[:, 2:, :], input_length=np.ones(shape[0])*shape[1])[0][0]
    ctc_out = K.get_value(ctc_decode)[:, :cfg.label_len]
    result_str = ''.join([cfg.characters[c] for c in ctc_out[0]])
    result_str = result_str.replace(' ', '')  # Remove spaces
    return result_str

def evaluate_single_image(model, img_path, bbox=None):
    """Evaluate a single vehicle image"""
    img = load_image(img_path)
    if img is None:
        print(f"Could not load image: {img_path}")
        return None
    
    # Extract license plate region
    license_plate = extract_license_plate_region(img, bbox)
    
    # Preprocess for model
    processed_img = preprocess_license_plate(license_plate)
    
    # Predict text
    result = predict_text(model, processed_img)
    
    return result

def evaluate_batch(model, data, output_subdir, bbox_file=None):
    """Evaluate a batch of images"""
    bboxes = {}
    
    # Load bounding boxes if provided
    if bbox_file and os.path.exists(bbox_file):
        with open(bbox_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    img_name = parts[0]
                    bbox = [int(x) for x in parts[1:5]]
                    bboxes[img_name] = bbox
    
    for filepath in tqdm(data):
        img_name = os.path.basename(filepath)
        bbox = bboxes.get(img_name, None)
        
        result = evaluate_single_image(model, filepath, bbox)
        
        if result is not None:
            output_file = img_name[:-4] + '.txt'
            with open(os.path.join(output_subdir, output_file), 'w') as f:
                f.write(result)
            print(f"{img_name}: {result}")

def evaluate_with_annotations(model, annotation_file, output_subdir):
    """Evaluate using annotation file with bounding boxes"""
    with open(annotation_file, 'r') as f:
        annotations = []
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6:
                annotation = {
                    'image_path': parts[0],
                    'x1': int(parts[1]),
                    'y1': int(parts[2]),
                    'x2': int(parts[3]),
                    'y2': int(parts[4]),
                    'label': ' '.join(parts[5:])
                }
                annotations.append(annotation)
    
    correct_predictions = 0
    total_predictions = 0
    
    for annotation in tqdm(annotations):
        img_path = os.path.join(cfg.base_dir, annotation['image_path'])
        bbox = [annotation['x1'], annotation['y1'], annotation['x2'], annotation['y2']]
        true_label = annotation['label'].upper().strip()
        
        result = evaluate_single_image(model, img_path, bbox)
        
        if result is not None:
            total_predictions += 1
            if result == true_label:
                correct_predictions += 1
            
            print(f"Image: {annotation['image_path']}")
            print(f"True: {true_label}")
            print(f"Predicted: {result}")
            print(f"Correct: {result == true_label}")
            print("-" * 30)
    
    accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
    print(f"Overall Accuracy: {accuracy:.3f} ({correct_predictions}/{total_predictions})")

def main():
    set_gpus()
    output_subdir = create_output_directory()
    
    # Load model
    if cfg.model == 'CRNN_STN':
        _, model = CRNN_STN(cfg)
    else:
        _, model = CRNN(cfg)
    
    # Check for model path, default to pretrained model if not specified
    model_path = cfg.model_path if hasattr(cfg, 'model_path') and cfg.model_path else 'prediction_model.hdf5'
    
    if os.path.exists(model_path):
        model.load_weights(model_path)
        print(f"Model loaded from: {model_path}")
    else:
        print(f"Model file not found: {model_path}")
        print("Please ensure prediction_model.hdf5 is in the current directory")
        return
    
    # Evaluation mode
    if hasattr(cfg, 'annotation_file') and cfg.annotation_file:
        # Evaluate with annotations
        evaluate_with_annotations(model, cfg.annotation_file, output_subdir)
    else:
        # Evaluate single images or batch
        data = collect_data()
        if len(data) == 1:
            result = evaluate_single_image(model, data[0])
            print(f'Detected result: {result}')
        else:
            evaluate_batch(model, data, output_subdir)

if __name__ == '__main__':
    main() 