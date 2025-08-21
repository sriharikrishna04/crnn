import os
import json
import argparse
from pathlib import Path

def convert_annotations_to_text_format(input_file, output_file, format_type='json'):
    """
    Convert annotations from various formats to the text format expected by the model
    
    Expected output format:
    image_path x1 y1 x2 y2 label
    """
    
    annotations = []
    
    if format_type == 'json':
        # Load JSON annotations
        with open(input_file, 'r') as f:
            data = json.load(f)
        
        # Handle different JSON formats
        if isinstance(data, list):
            # List of annotations
            for item in data:
                if 'image' in item and 'bbox' in item and 'text' in item:
                    annotations.append({
                        'image_path': item['image'],
                        'x1': item['bbox'][0],
                        'y1': item['bbox'][1],
                        'x2': item['bbox'][2],
                        'y2': item['bbox'][3],
                        'label': item['text']
                    })
        elif isinstance(data, dict):
            # Dictionary with image keys
            for image_path, info in data.items():
                if 'bbox' in info and 'text' in info:
                    annotations.append({
                        'image_path': image_path,
                        'x1': info['bbox'][0],
                        'y1': info['bbox'][1],
                        'x2': info['bbox'][2],
                        'y2': info['bbox'][3],
                        'label': info['text']
                    })
    
    elif format_type == 'txt':
        # Load text annotations (assuming format: image_path x1 y1 x2 y2 label)
        with open(input_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 6:
                    annotations.append({
                        'image_path': parts[0],
                        'x1': int(parts[1]),
                        'y1': int(parts[2]),
                        'x2': int(parts[3]),
                        'y2': int(parts[4]),
                        'label': ' '.join(parts[5:])
                    })
    
    # Write to output file
    with open(output_file, 'w') as f:
        for ann in annotations:
            f.write(f"{ann['image_path']} {ann['x1']} {ann['y1']} {ann['x2']} {ann['y2']} {ann['label']}\n")
    
    print(f"Converted {len(annotations)} annotations to {output_file}")

def split_train_val(annotation_file, train_ratio=0.8, output_dir='data/license_plates'):
    """
    Split annotations into training and validation sets
    """
    # Read all annotations
    annotations = []
    with open(annotation_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6:
                annotations.append(line.strip())
    
    # Shuffle annotations
    import random
    random.shuffle(annotations)
    
    # Split into train and val
    split_idx = int(len(annotations) * train_ratio)
    train_annotations = annotations[:split_idx]
    val_annotations = annotations[split_idx:]
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Write train annotations
    train_file = os.path.join(output_dir, 'train_annotations.txt')
    with open(train_file, 'w') as f:
        for ann in train_annotations:
            f.write(ann + '\n')
    
    # Write val annotations
    val_file = os.path.join(output_dir, 'val_annotations.txt')
    with open(val_file, 'w') as f:
        for ann in val_annotations:
            f.write(ann + '\n')
    
    print(f"Split {len(annotations)} annotations:")
    print(f"  Training: {len(train_annotations)} -> {train_file}")
    print(f"  Validation: {len(val_annotations)} -> {val_file}")

def validate_annotations(annotation_file, image_dir):
    """
    Validate that all images referenced in annotations exist
    """
    missing_images = []
    valid_annotations = []
    
    with open(annotation_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            parts = line.strip().split()
            if len(parts) >= 6:
                image_path = parts[0]
                full_image_path = os.path.join(image_dir, image_path)
                
                if not os.path.exists(full_image_path):
                    missing_images.append((line_num, image_path))
                else:
                    valid_annotations.append(line.strip())
    
    if missing_images:
        print(f"Warning: {len(missing_images)} missing images:")
        for line_num, img_path in missing_images[:10]:  # Show first 10
            print(f"  Line {line_num}: {img_path}")
        if len(missing_images) > 10:
            print(f"  ... and {len(missing_images) - 10} more")
    
    print(f"Valid annotations: {len(valid_annotations)}")
    return valid_annotations

def create_sample_annotation():
    """
    Create a sample annotation file for reference
    """
    sample_content = """# Sample annotation file format
# Each line should contain: image_path x1 y1 x2 y2 label
# Where:
#   image_path: relative path to the image file
#   x1, y1: top-left corner of license plate bounding box
#   x2, y2: bottom-right corner of license plate bounding box
#   label: the text on the license plate

vehicle_001.jpg 100 200 300 250 RJ10AY2345
vehicle_002.jpg 150 180 350 230 MH12CD5678
vehicle_003.jpg 120 220 320 270 KA01EF9012
"""
    
    with open('sample_annotations.txt', 'w') as f:
        f.write(sample_content)
    
    print("Created sample_annotations.txt")

def main():
    parser = argparse.ArgumentParser(description='Prepare license plate dataset')
    parser.add_argument('--action', choices=['convert', 'split', 'validate', 'sample'], 
                       required=True, help='Action to perform')
    parser.add_argument('--input', type=str, help='Input annotation file')
    parser.add_argument('--output', type=str, help='Output annotation file')
    parser.add_argument('--format', choices=['json', 'txt'], default='json', 
                       help='Input format for conversion')
    parser.add_argument('--train_ratio', type=float, default=0.8, 
                       help='Ratio for train/val split')
    parser.add_argument('--image_dir', type=str, help='Directory containing images')
    parser.add_argument('--output_dir', type=str, default='data/license_plates', 
                       help='Output directory for split files')
    
    args = parser.parse_args()
    
    if args.action == 'convert':
        if not args.input or not args.output:
            print("Error: --input and --output required for convert action")
            return
        convert_annotations_to_text_format(args.input, args.output, args.format)
    
    elif args.action == 'split':
        if not args.input:
            print("Error: --input required for split action")
            return
        split_train_val(args.input, args.train_ratio, args.output_dir)
    
    elif args.action == 'validate':
        if not args.input or not args.image_dir:
            print("Error: --input and --image_dir required for validate action")
            return
        validate_annotations(args.input, args.image_dir)
    
    elif args.action == 'sample':
        create_sample_annotation()

if __name__ == '__main__':
    main() 