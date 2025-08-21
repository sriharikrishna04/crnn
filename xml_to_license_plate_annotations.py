import os
import xml.etree.ElementTree as ET
import argparse
from pathlib import Path

def parse_xml_annotation(xml_file):
    """
    Parse a single XML annotation file and extract license plate information
    """
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        # Extract image information
        filename = root.find('filename').text
        size = root.find('size')
        width = int(size.find('width').text)
        height = int(size.find('height').text)
        
        # Extract object information (license plate)
        objects = []
        for obj in root.findall('object'):
            name = obj.find('name').text  # This is the license plate text
            bndbox = obj.find('bndbox')
            
            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)
            
            objects.append({
                'filename': filename,
                'text': name,
                'xmin': xmin,
                'ymin': ymin,
                'xmax': xmax,
                'ymax': ymax,
                'width': width,
                'height': height
            })
        
        return objects
    
    except Exception as e:
        print(f"Error parsing {xml_file}: {e}")
        return []

def convert_xml_annotations_to_text(xml_dir, output_file, image_dir=None):
    """
    Convert all XML annotation files to the text format expected by the license plate recognition system
    
    Output format: image_path x1 y1 x2 y2 label
    """
    xml_files = []
    
    # Find all XML files in the directory
    for ext in ['*.xml', '*.XML']:
        xml_files.extend(Path(xml_dir).glob(ext))
    
    if not xml_files:
        print(f"No XML files found in {xml_dir}")
        return
    
    print(f"Found {len(xml_files)} XML annotation files")
    
    all_annotations = []
    
    for xml_file in xml_files:
        annotations = parse_xml_annotation(xml_file)
        all_annotations.extend(annotations)
    
    print(f"Total annotations extracted: {len(all_annotations)}")
    
    # Write to output file
    with open(output_file, 'w', encoding='utf-8') as f:
        for ann in all_annotations:
            # Handle different image extensions (jpg, png, JPG, PNG)
            base_filename = os.path.splitext(ann['filename'])[0]
            
            # Check for different possible image extensions
            possible_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
            image_found = False
            
            for ext in possible_extensions:
                if image_dir:
                    potential_image_path = os.path.join(image_dir, base_filename + ext)
                    if os.path.exists(potential_image_path):
                        image_path = os.path.join('images', base_filename + ext)
                        image_found = True
                        break
                else:
                    potential_image_path = base_filename + ext
                    if os.path.exists(potential_image_path):
                        image_path = potential_image_path
                        image_found = True
                        break
            
            if not image_found:
                # Use original filename if no matching image found
                if image_dir:
                    image_path = os.path.join('images', ann['filename'])
                else:
                    image_path = ann['filename']
            
            # Write in the format: image_path x1 y1 x2 y2 label
            line = f"{image_path} {ann['xmin']} {ann['ymin']} {ann['xmax']} {ann['ymax']} {ann['text']}\n"
            f.write(line)
    
    print(f"Annotations written to: {output_file}")
    
    # Print some statistics
    unique_texts = set(ann['text'] for ann in all_annotations)
    print(f"Unique license plate texts: {len(unique_texts)}")
    print(f"Sample texts: {list(unique_texts)[:10]}")

def validate_xml_annotations(xml_dir, image_dir):
    """
    Validate that all images referenced in XML annotations exist
    """
    xml_files = []
    for ext in ['*.xml', '*.XML']:
        xml_files.extend(Path(xml_dir).glob(ext))
    
    missing_images = []
    valid_annotations = []
    
    for xml_file in xml_files:
        annotations = parse_xml_annotation(xml_file)
        for ann in annotations:
            image_path = os.path.join(image_dir, ann['filename'])
            if not os.path.exists(image_path):
                missing_images.append(ann['filename'])
            else:
                valid_annotations.append(ann)
    
    if missing_images:
        print(f"Warning: {len(missing_images)} missing images:")
        for img in missing_images[:10]:
            print(f"  {img}")
        if len(missing_images) > 10:
            print(f"  ... and {len(missing_images) - 10} more")
    
    print(f"Valid annotations: {len(valid_annotations)}")
    return valid_annotations

def create_sample_xml():
    """
    Create a sample XML annotation file for reference
    """
    sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
<annotation>
	<folder>Ground Truth images</folder>
	<filename>1.jpg</filename>
	<path>D:\\Projects\\Project phase 1\\Ground Truth images\\1.jpg</path>
	<source>
		<database>Unknown</database>
	</source>
	<size>
		<width>806</width>
		<height>466</height>
		<depth>3</depth>
	</size>
	<segmented>0</segmented>
	<object>
		<n>MH15-TC-554</n>
		<pose>Unspecified</pose>
		<truncated>0</truncated>
		<difficult>0</difficult>
		<bndbox>
			<xmin>587</xmin>
			<ymin>281</ymin>
			<xmax>695</xmax>
			<ymax>315</ymax>
		</bndbox>
	</object>
</annotation>"""
    
    with open('sample_annotation.xml', 'w', encoding='utf-8') as f:
        f.write(sample_xml)
    
    print("Created sample_annotation.xml")

def main():
    parser = argparse.ArgumentParser(description='Convert XML annotations to license plate recognition format')
    parser.add_argument('--action', choices=['convert', 'validate', 'sample'], 
                       required=True, help='Action to perform')
    parser.add_argument('--xml_dir', type=str, help='Directory containing XML annotation files')
    parser.add_argument('--output', type=str, help='Output annotation file')
    parser.add_argument('--image_dir', type=str, help='Directory containing images (for validation)')
    
    args = parser.parse_args()
    
    if args.action == 'convert':
        if not args.xml_dir or not args.output:
            print("Error: --xml_dir and --output required for convert action")
            return
        convert_xml_annotations_to_text(args.xml_dir, args.output, args.image_dir)
    
    elif args.action == 'validate':
        if not args.xml_dir or not args.image_dir:
            print("Error: --xml_dir and --image_dir required for validate action")
            return
        validate_xml_annotations(args.xml_dir, args.image_dir)
    
    elif args.action == 'sample':
        create_sample_xml()

if __name__ == '__main__':
    main() 