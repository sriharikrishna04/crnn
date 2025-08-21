#!/usr/bin/env python3
"""
Quick test script for license plate recognition
Test a single image with the pretrained model
"""

import os
import sys
import argparse
import cv2
import numpy as np
import keras.backend as K
from keras.models import load_model

from models import CRNN_STN, CRNN
from license_plate_config import cfg
from utils import pad_image, resize_image

def set_gpus():
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpus)[1:-1]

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
        print(f"Extracted license plate region: {x1},{y1} to {x2},{y2}")
    else:
        # Assume the entire image is the license plate
        license_plate = img
        print("Using entire image as license plate")
    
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

def test_single_image(model_path, image_path, bbox=None):
    """Test a single image with the trained model"""
    
    # Load the model
    if cfg.model == 'CRNN_STN':
        _, model = CRNN_STN(cfg)
    else:
        _, model = CRNN(cfg)
    
    if os.path.exists(model_path):
        model.load_weights(model_path)
        print(f"Model loaded from: {model_path}")
    else:
        print(f"Model file not found: {model_path}")
        return
    
    # Load and process the image
    img = load_image(image_path)
    if img is None:
        print(f"Could not load image: {image_path}")
        return
    
    print(f"Original image shape: {img.shape}")
    
    # Extract license plate region if bbox provided
    license_plate = extract_license_plate_region(img, bbox)
    print(f"License plate shape: {license_plate.shape}")
    
    # Preprocess for model
    processed_img = preprocess_license_plate(license_plate)
    print(f"Processed image shape: {processed_img.shape}")
    
    # Predict text
    result = predict_text(model, processed_img)
    
    print("\n" + "="*50)
    print("PREDICTION RESULT")
    print("="*50)
    print(f"Image: {image_path}")
    if bbox:
        print(f"Bounding Box: {bbox}")
    print(f"Predicted Text: {result}")
    print("="*50)
    
    return result

def main():
    parser = argparse.ArgumentParser(description='Quick test for license plate recognition')
    parser.add_argument('--model_path', type=str, default='prediction_model.hdf5',
                       help='Path to the trained model (.hdf5 file) - defaults to prediction_model.hdf5')
    parser.add_argument('--image_path', type=str, required=True,
                       help='Path to the test image')
    parser.add_argument('--bbox', type=int, nargs=4, default=None,
                       help='Bounding box coordinates: x1 y1 x2 y2')
    parser.add_argument('--gpus', type=int, nargs='*', default=[0],
                       help='GPU devices to use')
    
    args = parser.parse_args()
    
    # Set GPU configuration
    cfg.gpus = args.gpus
    set_gpus()
    
    # Test the image
    test_single_image(args.model_path, args.image_path, args.bbox)

if __name__ == '__main__':
    main() 