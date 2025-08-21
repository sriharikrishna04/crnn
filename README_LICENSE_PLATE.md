# License Plate Recognition with CRNN

This is a modified version of the CRNN (Convolutional Recurrent Neural Network) implementation specifically adapted for license plate recognition. The system can extract license plate regions from vehicle images using bounding box annotations and recognize the text on the plates.

## Features

- **License Plate Extraction**: Automatically extracts license plate regions from vehicle images using bounding box coordinates
- **Text Recognition**: Recognizes license plate text using CRNN with optional Spatial Transformer Network (STN)
- **Flexible Annotation Format**: Supports multiple annotation formats (JSON, text)
- **Multi-GPU Training**: Supports distributed training across multiple GPUs
- **Comprehensive Evaluation**: Provides word-level and character-level accuracy metrics

## Dataset Requirements

Your dataset should contain:
1. **Vehicle Images**: Full vehicle images containing license plates
2. **Annotations**: Bounding box coordinates and text labels for each license plate

### Annotation Format

The system expects annotations in the following format:
```
image_path x1 y1 x2 y2 label
```

Where:
- `image_path`: Relative path to the vehicle image file
- `x1, y1`: Top-left corner coordinates of the license plate bounding box
- `x2, y2`: Bottom-right corner coordinates of the license plate bounding box
- `label`: The text on the license plate (e.g., "RJ10AY2345")

Example:
```
vehicle_001.jpg 100 200 300 250 RJ10AY2345
vehicle_002.jpg 150 180 350 230 MH12CD5678
vehicle_003.jpg 120 220 320 270 KA01EF9012
```

## Installation

1. Install the required dependencies:
```bash
pip install tensorflow keras opencv-python numpy tqdm
```

2. Ensure you have the original CRNN files in your project directory:
   - `models.py`
   - `utils.py`
   - `STN/spatial_transformer.py`

3. **Pretrained Model**: The project includes a pretrained model `prediction_model.hdf5` that you can use immediately for testing without training.

## Dataset Preparation

### Step 1: Prepare Your Annotations

#### For XML Annotations (Pascal VOC format)
If your annotations are in XML format (like the example you provided), use the XML converter:

```bash
# Convert XML annotations to text format
python xml_to_license_plate_annotations.py --action convert --xml_dir path/to/xml/files --output annotations.txt --image_dir images

# Validate XML annotations
python xml_to_license_plate_annotations.py --action validate --xml_dir path/to/xml/files --image_dir path/to/images
```

#### For Other Formats
If your annotations are in a different format, convert them using the provided utility:

```bash
# Convert from JSON format
python prepare_license_plate_data.py --action convert --input annotations.json --output annotations.txt --format json

# Convert from text format
python prepare_license_plate_data.py --action convert --input annotations.txt --output formatted_annotations.txt --format txt
```

#### Complete Workflow for XML Annotations
For a complete automated workflow from XML annotations to training:

```bash
# For ground truth images
python workflow_xml_to_training.py --dataset_root path/to/number-plate-dataset --epochs 100 --batch_size 128

# For hazy images
python workflow_xml_to_training.py --dataset_root path/to/number-plate-dataset --use_hazy_images --epochs 100 --batch_size 128
```

### Step 2: Split into Train/Validation Sets

```bash
python prepare_license_plate_data.py --action split --input annotations.txt --train_ratio 0.8
```

This will create:
- `data/license_plates/train_annotations.txt`
- `data/license_plates/val_annotations.txt`

### Step 3: Validate Your Dataset

```bash
python prepare_license_plate_data.py --action validate --input annotations.txt --image_dir path/to/your/images
```

### Step 4: Create Sample Annotation (for reference)

```bash
python prepare_license_plate_data.py --action sample
```

## Training

### Basic Training

```bash
python license_plate_train.py
```

### Custom Configuration

You can modify the training parameters in `license_plate_config.py` or pass them as command-line arguments:

```bash
python license_plate_train.py --base_dir data/license_plates --batch_size 128 --nb_epochs 100 --lr 0.001
```

### Key Configuration Parameters

- `--width`: Image width (default: 200)
- `--height`: Image height (default: 31)
- `--label_len`: Maximum label length (default: 12)
- `--characters`: Character set (default: "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ ")
- `--batch_size`: Batch size (default: 256)
- `--nb_epochs`: Number of training epochs (default: 50)
- `--model`: Model type - CRNN or CRNN_STN (default: CRNN_STN)

## Evaluation

### Quick Test with Single Image (Using Pretrained Model)

```bash
# Test with a single image (uses pretrained model by default)
python quick_test.py --image_path "path/to/test/image.jpg"

# Test with bounding box coordinates
python quick_test.py --image_path "path/to/vehicle.jpg" --bbox 587 281 695 315

# Test with custom model
python quick_test.py --model_path "result/001/license_plate_prediction_model.100.hdf5" --image_path "path/to/test/image.jpg"
```

### Evaluate Single Image

```bash
python license_plate_eval.py --model_path result/001/license_plate_prediction_model.050.hdf5 --data_path vehicle_image.jpg
```

### Evaluate Batch of Images

```bash
python license_plate_eval.py --model_path result/001/license_plate_prediction_model.050.hdf5 --data_path test_images/
```

### Evaluate with Annotations (for accuracy measurement)

```bash
python license_plate_eval.py --model_path result/001/license_plate_prediction_model.050.hdf5 --annotation_file test_annotations.txt
```

## Model Architecture

The system provides two model variants:

### 1. CRNN_STN (Recommended)
- Convolutional layers for feature extraction
- Spatial Transformer Network for text rectification
- Bidirectional LSTM layers for sequence processing
- CTC loss for sequence learning

### 2. CRNN
- Standard CRNN without spatial transformation
- Suitable for well-aligned license plates

## Data Processing Pipeline

1. **Image Loading**: Loads the full vehicle image
2. **License Plate Extraction**: Extracts the license plate region using bounding box coordinates
3. **Preprocessing**: Resizes/pads the license plate to the target size (200x31)
4. **Normalization**: Converts to grayscale and normalizes pixel values
5. **Model Input**: Formats the image for model input

## Character Set

The default character set includes:
- Numbers: 0-9
- Uppercase letters: A-Z
- Space character

You can customize this in the configuration file based on your dataset requirements.

## Training Tips

1. **Data Quality**: Ensure your bounding box annotations are accurate
2. **Image Quality**: Use high-quality images with clear license plates
3. **Data Augmentation**: Consider adding data augmentation for better generalization
4. **Learning Rate**: Start with the default learning rate and adjust based on training progress
5. **Batch Size**: Adjust batch size based on your GPU memory

## Troubleshooting

### Common Issues

1. **Memory Errors**: Reduce batch size or image dimensions
2. **Poor Accuracy**: Check annotation quality and image preprocessing
3. **Training Not Converging**: Adjust learning rate or model architecture
4. **Missing Images**: Validate your dataset using the provided utility

### Performance Optimization

1. **Multi-GPU Training**: Use multiple GPUs for faster training
2. **Data Loading**: Use multiple workers for data loading
3. **Model Architecture**: Choose CRNN_STN for better performance on rotated text

## Example Usage

### Complete Training Pipeline

```bash
# 1. Prepare dataset
python prepare_license_plate_data.py --action convert --input raw_annotations.json --output annotations.txt --format json
python prepare_license_plate_data.py --action split --input annotations.txt --train_ratio 0.8

# 2. Train model
python license_plate_train.py --base_dir data/license_plates --nb_epochs 100

# 3. Evaluate model
python license_plate_eval.py --model_path result/001/license_plate_prediction_model.100.hdf5 --annotation_file data/license_plates/val_annotations.txt
```

### Custom Character Set

If your license plates contain special characters, modify the character set in `license_plate_config.py`:

```python
parser.add_argument('--characters', type=str, default='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ -')
```

## Output

The training process will generate:
- Model checkpoints in the `result/` directory
- Training logs in `tb_log/` directory
- Evaluation results in `eval/` directory

## License

This implementation is based on the original CRNN project and is provided for educational and research purposes. 