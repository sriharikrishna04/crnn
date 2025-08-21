import os
import cv2
import numpy as np
import json
import abc
import keras

class LicensePlateGenerator(keras.utils.Sequence):
    """Data generator for license plate recognition with bounding box annotations"""
    
    __metaclass__ = abc.ABCMeta

    def __init__(self, base_dir, annotation_file, batch_size, img_size, nb_channels, 
                 timesteps, label_len, characters, shuffle=True):
        self.base_dir = base_dir
        self.annotation_file = annotation_file
        self.batch_size = batch_size
        self.img_size = img_size
        self.nb_channels = nb_channels
        self.label_len = label_len
        self.characters = characters
        self.timesteps = timesteps
        self.shuffle = shuffle
        self.annotations = self.read_annotation_file()
        self.nb_samples = len(self.annotations)
        self.on_epoch_end()

    def __len__(self):
        '''Denotes the number of batches per epoch'''
        return int(np.floor(self.nb_samples / self.batch_size))

    def __getitem__(self, index):
        '''Generates one batch of data'''
        indices = self.indices[index*self.batch_size:(index+1)*self.batch_size]
        batch_annotations = [self.annotations[i] for i in indices]
        X, y = self._generate_data(batch_annotations)
        return X, y

    def on_epoch_end(self):
        self.indices = np.arange(self.nb_samples)
        if self.shuffle:
            np.random.shuffle(self.indices)

    def read_annotation_file(self):
        """Read annotation file - supports multiple formats"""
        annotations = []
        
        # Check if it's a JSON file
        if self.annotation_file.endswith('.json'):
            with open(self.annotation_file, 'r') as f:
                annotations = json.load(f)
        else:
            # Assume it's a text file with format: image_path x1 y1 x2 y2 label
            with open(self.annotation_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 6:  # image_path x1 y1 x2 y2 label
                        annotation = {
                            'image_path': parts[0],
                            'x1': int(parts[1]),
                            'y1': int(parts[2]),
                            'x2': int(parts[3]),
                            'y2': int(parts[4]),
                            'label': ' '.join(parts[5:])
                        }
                        annotations.append(annotation)
        
        return annotations

    def extract_license_plate(self, img_path, bbox):
        """Extract license plate region from vehicle image using bounding box"""
        # Load the full vehicle image
        if self.nb_channels == 1:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        else:
            img = cv2.imread(img_path)
        
        if img is None:
            raise ValueError(f"Could not load image: {img_path}")
        
        # Extract the license plate region
        x1, y1, x2, y2 = bbox['x1'], bbox['y1'], bbox['x2'], bbox['y2']
        
        # Ensure coordinates are within image bounds
        height, width = img.shape[:2]
        x1 = max(0, min(x1, width))
        y1 = max(0, min(y1, height))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))
        
        # Extract the license plate region
        license_plate = img[y1:y2, x1:x2]
        
        if license_plate.size == 0:
            raise ValueError(f"Invalid bounding box for image: {img_path}")
        
        return license_plate

    def preprocess_license_plate(self, license_plate):
        """Preprocess the extracted license plate image"""
        # Resize or pad the license plate to target size
        if license_plate.shape[1] / license_plate.shape[0] < 6.4:
            # Pad the image
            license_plate = self.pad_image(license_plate)
        else:
            # Resize the image
            license_plate = self.resize_image(license_plate)
        
        # Normalize and format for model input
        if self.nb_channels == 1:
            license_plate = license_plate.transpose([1, 0])
        else:
            license_plate = license_plate.transpose([1, 0, 2])
        
        license_plate = np.flip(license_plate, 1)
        license_plate = license_plate / 255.0
        
        if self.nb_channels == 1:
            license_plate = license_plate[:, :, np.newaxis]
        
        return license_plate

    def pad_image(self, img):
        """Pad image to maintain aspect ratio"""
        img_reshape = cv2.resize(img, (int(self.img_size[1] / img.shape[0] * img.shape[1]), self.img_size[1]))
        if self.nb_channels == 1:
            padding = np.zeros((self.img_size[1], self.img_size[0] - int(self.img_size[1] / img.shape[0] * img.shape[1])), dtype=np.int32)
        else:
            padding = np.zeros((self.img_size[1], self.img_size[0] - int(self.img_size[1] / img.shape[0] * img.shape[1]), self.nb_channels), dtype=np.int32)
        img = np.concatenate([img_reshape, padding], axis=1)
        return img

    def resize_image(self, img):
        """Resize image to target size"""
        img = cv2.resize(img, self.img_size, interpolation=cv2.INTER_CUBIC)
        img = np.asarray(img)
        return img

    def encode_label(self, label):
        """Encode text label to character indices"""
        # Convert to uppercase and remove extra spaces
        label = label.upper().strip()
        
        # Encode each character
        encoded = []
        for c in label:
            if c in self.characters:
                encoded.append(self.characters.find(c))
            else:
                # If character not in vocabulary, skip or use space
                encoded.append(self.characters.find(' '))
        
        # Pad or truncate to label_len
        while len(encoded) < self.label_len:
            encoded.append(self.characters.find(' '))  # Use space for padding
        
        return encoded[:self.label_len]

    @abc.abstractmethod
    def _generate_data(self, batch_annotations):
        '''Method to generate batches of data'''
        pass


class LicensePlateTrainGenerator(LicensePlateGenerator):
    """Training generator for license plate recognition"""

    def _generate_data(self, batch_annotations):
        x = np.zeros((self.batch_size, *self.img_size, self.nb_channels))
        y = np.zeros((self.batch_size, self.label_len), dtype=np.uint8)

        for i, annotation in enumerate(batch_annotations):
            try:
                # Extract license plate from vehicle image
                img_path = os.path.join(self.base_dir, annotation['image_path'])
                license_plate = self.extract_license_plate(img_path, annotation)
                
                # Preprocess the license plate
                processed_img = self.preprocess_license_plate(license_plate)
                x[i] = processed_img
                
                # Encode the label
                encoded_label = self.encode_label(annotation['label'])
                y[i] = encoded_label
                
            except Exception as e:
                print(f"Error processing annotation {annotation}: {e}")
                # Use a default/empty image and label
                x[i] = np.zeros((*self.img_size, self.nb_channels))
                y[i] = [self.characters.find(' ')] * self.label_len

        return [x, y, np.ones(self.batch_size) * int(self.timesteps - 2), np.ones(self.batch_size) * self.label_len], y


class LicensePlateValGenerator(LicensePlateGenerator):
    """Validation generator for license plate recognition"""

    def _generate_data(self, batch_annotations):
        x = np.zeros((self.batch_size, *self.img_size, self.nb_channels))
        y = []

        for i, annotation in enumerate(batch_annotations):
            try:
                # Extract license plate from vehicle image
                img_path = os.path.join(self.base_dir, annotation['image_path'])
                license_plate = self.extract_license_plate(img_path, annotation)
                
                # Preprocess the license plate
                processed_img = self.preprocess_license_plate(license_plate)
                x[i] = processed_img
                
                # Store original label for evaluation
                y.append(annotation['label'].upper().strip())
                
            except Exception as e:
                print(f"Error processing annotation {annotation}: {e}")
                # Use a default/empty image and label
                x[i] = np.zeros((*self.img_size, self.nb_channels))
                y.append("")

        return x, y 