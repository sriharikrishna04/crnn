#!/usr/bin/env python3
"""
Complete workflow for license plate recognition from XML annotations
This script handles the entire process from XML annotations to training
"""

import os
import sys
import argparse
import random
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"COMMAND: {command}")
    print(f"{'='*60}")
    
    result = os.system(command)
    if result != 0:
        print(f"ERROR: Command failed with exit code {result}")
        sys.exit(1)
    
    print(f"SUCCESS: {description} completed")

def create_directory_structure(base_dir):
    """Create the required directory structure"""
    directories = [
        base_dir,
        os.path.join(base_dir, 'images'),
        os.path.join(base_dir, 'annotations'),
        os.path.join(base_dir, 'train_annotations'),
        os.path.join(base_dir, 'val_annotations')
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")

def copy_images_to_structure(image_dir, target_dir):
    """Copy images to the target directory"""
    print(f"\nCopying images from {image_dir} to {target_dir}")
    
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.JPG', '.JPEG', '.PNG']
    copied_count = 0
    
    for ext in image_extensions:
        for img_file in Path(image_dir).glob(f"*{ext}"):
            target_file = os.path.join(target_dir, img_file.name)
            if not os.path.exists(target_file):
                import shutil
                shutil.copy2(img_file, target_file)
                copied_count += 1
    
    print(f"Copied {copied_count} images")

def main():
    parser = argparse.ArgumentParser(description='Complete workflow for license plate recognition from XML annotations')
    parser.add_argument('--dataset_root', type=str, required=True, 
                       help='Root directory containing the dataset (number-plate-dataset)')
    parser.add_argument('--ground_truth_images', type=str, default='1.ground truth images/ground truth images',
                       help='Subdirectory containing ground truth images (relative to dataset_root)')
    parser.add_argument('--hazy_images', type=str, default='2.new hazy dataset/new hazy dataset',
                       help='Subdirectory containing hazy images (relative to dataset_root)')
    parser.add_argument('--xml_annotations', type=str, default='3.ground truth annotates/ground truth annotates',
                       help='Subdirectory containing XML annotations (relative to dataset_root)')
    parser.add_argument('--use_hazy_images', action='store_true',
                       help='Use hazy images instead of ground truth images')
    parser.add_argument('--output_dir', type=str, default='data/license_plates',
                       help='Output directory for processed data')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='Ratio for train/validation split (default: 0.8)')
    parser.add_argument('--skip_training', action='store_true',
                       help='Skip training and only prepare data')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    parser.add_argument('--batch_size', type=int, default=256,
                       help='Batch size for training (default: 256)')
    
    args = parser.parse_args()
    
    # Construct full paths
    xml_dir = os.path.join(args.dataset_root, args.xml_annotations)
    if args.use_hazy_images:
        image_dir = os.path.join(args.dataset_root, args.hazy_images)
        image_type = "hazy"
    else:
        image_dir = os.path.join(args.dataset_root, args.ground_truth_images)
        image_type = "ground truth"
    
    print("LICENSE PLATE RECOGNITION WORKFLOW")
    print("=" * 60)
    print(f"Dataset Root: {args.dataset_root}")
    print(f"XML Directory: {xml_dir}")
    print(f"Image Directory: {image_dir}")
    print(f"Image Type: {image_type}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Train/Val Ratio: {args.train_ratio}")
    print(f"Training Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print("=" * 60)
    
    # Step 1: Create directory structure
    print("\nSTEP 1: Creating directory structure...")
    create_directory_structure(args.output_dir)
    
    # Step 2: Copy images to the structure
    print("\nSTEP 2: Copying images...")
    images_dir = os.path.join(args.output_dir, 'images')
    copy_images_to_structure(image_dir, images_dir)
    
    # Step 3: Convert XML annotations to text format
    print("\nSTEP 3: Converting XML annotations...")
    annotations_file = os.path.join(args.output_dir, 'all_annotations.txt')
    convert_cmd = f"python xml_to_license_plate_annotations.py --action convert --xml_dir {xml_dir} --output {annotations_file} --image_dir images"
    run_command(convert_cmd, "Convert XML annotations to text format")
    
    # Step 4: Validate annotations
    print("\nSTEP 4: Validating annotations...")
    validate_cmd = f"python xml_to_license_plate_annotations.py --action validate --xml_dir {xml_dir} --image_dir {images_dir}"
    run_command(validate_cmd, "Validate annotations and images")
    
    # Step 5: Split into train/validation sets
    print("\nSTEP 5: Splitting into train/validation sets...")
    split_cmd = f"python prepare_license_plate_data.py --action split --input {annotations_file} --train_ratio {args.train_ratio} --output_dir {args.output_dir}"
    run_command(split_cmd, "Split annotations into train/validation sets")
    
    # Step 6: Display dataset statistics
    print("\nSTEP 6: Dataset Statistics...")
    try:
        with open(os.path.join(args.output_dir, 'train_annotations.txt'), 'r') as f:
            train_count = len(f.readlines())
        with open(os.path.join(args.output_dir, 'val_annotations.txt'), 'r') as f:
            val_count = len(f.readlines())
        
        print(f"Training samples: {train_count}")
        print(f"Validation samples: {val_count}")
        print(f"Total samples: {train_count + val_count}")
        
        # Show some sample annotations
        print("\nSample annotations:")
        with open(os.path.join(args.output_dir, 'train_annotations.txt'), 'r') as f:
            for i, line in enumerate(f):
                if i < 5:  # Show first 5
                    print(f"  {line.strip()}")
                else:
                    break
        
    except Exception as e:
        print(f"Error reading statistics: {e}")
    
    # Step 7: Train the model (if not skipped)
    if not args.skip_training:
        print("\nSTEP 7: Training the model...")
        train_cmd = f"python license_plate_train.py --base_dir {args.output_dir} --nb_epochs {args.epochs} --batch_size {args.batch_size}"
        run_command(train_cmd, "Train the license plate recognition model")
        
        print("\nSTEP 8: Training completed!")
        print("You can now use the trained model for evaluation:")
        print(f"python license_plate_eval.py --model_path result/001/license_plate_prediction_model.{args.epochs:03d}.hdf5 --annotation_file {args.output_dir}/val_annotations.txt")
    else:
        print("\nSTEP 7: Training skipped (--skip_training flag used)")
        print("To train the model manually, run:")
        print(f"python license_plate_train.py --base_dir {args.output_dir} --nb_epochs {args.epochs} --batch_size {args.batch_size}")
    
    print("\n" + "=" * 60)
    print("WORKFLOW COMPLETED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == '__main__':
    main() 