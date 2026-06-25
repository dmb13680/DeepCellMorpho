import math
import random
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
import tifffile
import torch
from PIL import Image
from skimage.filters import threshold_otsu
from torch.utils.data import Dataset
from torchvision import transforms
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

class CropHighestIntensityRegion:
    """Crop a specified number of random regions from the top X highest intensity regions from an image.
    
    Parameters:
    crop_size (int): The size of the crop (height, width).
    num_regions (int): The number of top regions to consider.
    num_crops (int): The number of regions to crop from the top regions.
    intensity_threshold (float): The minimum mean intensity for a region to be considered non-black.
    """
    def __init__(self, crop_size: int, num_regions: int = 8, num_crops: int = 4, intensity_threshold: float = 0.001):
        self.crop_size = (crop_size, crop_size)
        self.num_regions = num_regions
        self.num_crops = num_crops
        self.intensity_threshold = intensity_threshold
    
    def __call__(self, img: Image.Image) -> torch.Tensor:
        """Crop a specified number of random regions from the top X highest intensity regions from an image.
        
        Parameters:
        img (PIL.Image.Image): The input image.
        
        Returns:
        torch.Tensor: The cropped images stacked along the batch dimension.
        """
        # Convert image to numpy array
        img_array = np.array(img)
        # Assume the image has shape (H, W, C) where C is the number of channels
        img_height, img_width, num_channels = img_array.shape
        # Ensure the crop size is not larger than the image dimensions
        crop_height, crop_width = self.crop_size
  
        # Calculate the grid size based on the crop size
        grid_height = (img_height + crop_height - 1) // crop_height  # Round up division
        grid_width = (img_width + crop_width - 1) // crop_width  # Round up division
        # Convert the first channel to grayscale for intensity calculation
        first_channel = img_array[:, :, 0]  # Use the first channel for intensity calculation
        
        # Compute Otsu's threshold
        otsu_thresh = threshold_otsu(first_channel)
        
        # Create a binary mask based on the Otsu threshold
        otsu_mask = (first_channel > otsu_thresh).astype(int)  # Convert boolean array to int array
        
        # Initialize a list to store the intensity sums and their corresponding top-left corners
        intensity_sums = []
        # Iterate over each grid cell
        for i in range(grid_height):
            for j in range(grid_width):
                # Calculate the sum of intensities in the current grid cell
                top = i * crop_height
                left = j * crop_width
                # Ensure the window does not exceed the image dimensions
                bottom = min(top + crop_height, img_height)
                right = min(left + crop_width, img_width)
                current_window = otsu_mask[top:bottom, left:right]
                current_intensity_sum = np.sum(current_window)
                intensity_sums.append((current_intensity_sum, (top, left)))
        
        # Sort the intensity sums in descending order and select the top x
        intensity_sums.sort(reverse=True, key=lambda x: x[0])
        top_k_regions = intensity_sums[:self.num_regions]
        
        # Filter out black tiles based on intensity threshold
        non_black_regions = []
        for intensity_sum, (top, left) in top_k_regions:
            bottom = top + crop_height
            right = left + crop_width
            cropped_img_array = img_array[top:top + crop_height, left:left + crop_width, :]
            cropped_otsu_mask = otsu_mask[top:top + crop_height, left:left + crop_width]
            if np.mean(cropped_otsu_mask) > self.intensity_threshold:
                non_black_regions.append((intensity_sum, (top, left)))
        
        # If there are fewer non-black regions than num_crops, adjust num_crops
        num_crops_to_select = min(len(non_black_regions), self.num_crops)
        
        # Randomly select the specified number of regions from the non-black regions
        if len(non_black_regions) > 0:
            selected_regions = random.sample(non_black_regions, num_crops_to_select)
        else:
            # Raise an exception if no valid regions are found
            raise ValueError("No valid non-black regions found in the image.")
        
        cropped_images = []
        for _, best_crop in selected_regions:
            # Crop the original image using the selected region's coordinates
            top, left = best_crop
            bottom = top + crop_height
            right = left + crop_width
            # Adjust the crop coordinates to ensure the crop is fully within the image boundaries
            if bottom > img_height:
                top = img_height - crop_height
            if right > img_width:
                left = img_width - crop_width
            cropped_img_array = img_array[top:top + crop_height, left:left + crop_width, :]
            cropped_images.append(cropped_img_array)
        
        # If there are fewer cropped images than self.num_crops, repeat some images
        while len(cropped_images) < self.num_crops:
            cropped_images.append(random.choice(cropped_images))
        
        # Stack the cropped images along the batch dimension
        cropped_images = np.stack(cropped_images, axis=0)
        return torch.from_numpy(cropped_images)
    

class RandomFlip:
    """Randomly flip an image horizontally and/or vertically.
    
    Parameters:
    prob (list): The probability of flipping the image horizontally and vertically.
    direction (list): The directions in which to flip the image.
    """
    def __init__(self, prob=[0.5, 0.5], direction=["horizontal", "vertical"]):
        self.prob = prob
        self.direction = direction
    def __call__(self, images):
        if not isinstance(images, list):
            images = [images]
        
        flipped_images = []
        for image in images:
            if "horizontal" in self.direction and random.random() < self.prob[0]:
                image = np.flip(image, axis=1)
            if "vertical" in self.direction and random.random() < self.prob[1]:
                image = np.flip(image, axis=0)
            flipped_images.append(image)
        
        return flipped_images

def normalize_min_max_by_channel(img: np.ndarray) -> np.ndarray:
    """Normalize each channel of the image to the range [0, 1] using min-max normalization.

    Parameters:
    img (np.ndarray): The input image with shape (C, H, W).
    Returns:
    np.ndarray: The normalized image with the same shape as the input.

    """
    # Initialize an array to store the normalized image
    normalized_img = np.zeros_like(img, dtype=np.float32)
    # Iterate over each channel
    for c in range(img.shape[0]):
        channel = img[c]
        min_val = channel.min()
        max_val = channel.max()
        # Avoid division by zero
        if max_val > min_val:
            normalized_img[c] = (channel - min_val) / (max_val - min_val)
        else:
            normalized_img[c] = channel  # If min and max are the same, the channel is already normalized
    return normalized_img

def Preprocessing_ClipPercentile(img, low_p, upper_p):
    """Clip the intensity of the image based on the percentile."""
    lower_intensity = np.percentile(img, low_p)
    upper_intensity = np.percentile(img, upper_p)
    img_clipped = np.clip(img, a_min=lower_intensity, a_max=upper_intensity)
    return img_clipped

def preprocess_and_normalize_channel(channel, low_p, upper_p):
    """Preprocess and normalize a single channel."""
    channel = Preprocessing_ClipPercentile(channel, low_p, upper_p)
    cmin = channel.min()
    cmax = channel.max()
    channel = ((channel - cmin) / (cmax - cmin)).astype(np.float32)
    return channel

def preprocess_image(image, low_p, upper_p):
    """
    Apply Preprocessing_ClipPercentile and normalization to each channel of the image.

    Parameters:
    image (numpy.ndarray): The image with shape (num_channels, height, width).
    low_p (float): The lower percentile for clipping.
    upper_p (float): The upper percentile for clipping.

    Returns:
    numpy.ndarray: The image with preprocessed and normalized channels.
    """
    num_channels, height, width = image.shape
    preprocessed_image = np.zeros_like(image, dtype=np.float32)

    for c in range(num_channels):
        preprocessed_image[c] = preprocess_and_normalize_channel(image[c], low_p, upper_p)

    return preprocessed_image

def get_all_crops(image, crop_size):
    """
    Get all possible non-overlapping crops of an image and resize any that do not match the crop size.

    Parameters:
    image (np.ndarray): The input image with shape (H, W, C).
    crop_size (tuple): The size of the crop (height, width).

    Returns:
    list: A list of all possible non-overlapping crops as numpy arrays.
    """
    h, w, _ = image.shape
    crop_height, crop_width = crop_size, crop_size
    crops = []

    # Calculate the number of crops that fit in the image dimensions
    num_crops_h = int(h // crop_height)
    num_crops_w = int(w // crop_width)

    for i in range(num_crops_h):
        for j in range(num_crops_w):
            crop = image[i * crop_height:(i + 1) * crop_height, j * crop_width:(j + 1) * crop_width]

            # Check if the crop size matches the desired crop size
            if crop.shape[0] != crop_height or crop.shape[1] != crop_width:
                crop = np.array(Image.fromarray(crop).resize((crop_width, crop_height)))

            crops.append(crop)

    return crops

class GetAllCrops:
    def __init__(self, crop_size):
        self.crop_size = crop_size
        if crop_size == 224:
            self.num_crops = 4
        else:
            self.num_crops = 4
    def __call__(self, image):
        crops = get_all_crops(image, self.crop_size)
        # Ensure the list of crops has exactly the required number of crops
        if len(crops) < self.num_crops:
            raise ValueError(f"Expected at least {self.num_crops} crops, but got {len(crops)}.")
        else:
            crops = crops[:self.num_crops]
        return torch.stack([torch.from_numpy(crop.copy()).permute(2, 0, 1) for crop in crops])

def build_transform(is_train, crop_size):
    # Train transform
    if is_train:
        transform = [
            normalize_min_max_by_channel,
            CropHighestIntensityRegion(crop_size=crop_size),
            # RandomFlip(prob=[0.5, 0.5], direction=["horizontal", "vertical"]),
        ]
    else:
        # Eval transform
        transform = [
            normalize_min_max_by_channel,
            GetAllCrops(crop_size=crop_size),  # Get all four corner crops
        ]
    return transform

def load_image(img_path):
        """
        Load an image or a list of images, and supports both TIFF and PNG formats.
        
        Parameters:
            img_path (str or list): The path to the image or a list of image paths.
            
        Returns:
            images (list): List of numpy arrays containing the loaded images if a list is given,
                        or a single numpy array if a single image is provided.
        """
        if isinstance(img_path, list):  # Check if img_path is a list
            images = []
            for path in img_path:
                # Read multi-channel images based on file format
                if path.endswith('.tiff') or path.endswith('.tif'):
                    image = tifffile.imread(path)  # Read TIFF image
                elif path.endswith('.png'):
                    image = np.array(Image.open(path))  # Read PNG image
                else:
                    raise ValueError("Unsupported file format. Please provide a TIFF or PNG image.")
                
                images.append(image)  # Append the loaded image to the list
            images = np.stack(images, axis=0)  # Stack images along a new dimension
            # print(images.shape)
            return images  # Return the list of images
        else:
            # If img_path is a single image path
            if img_path.endswith('.tiff') or img_path.endswith('.tif'):
                return tifffile.imread(img_path)  # Read TIFF image
            elif img_path.endswith('.png'):
                return np.array(Image.open(img_path))  # Read PNG image
            else:
                raise ValueError("Unsupported file format. Please provide a TIFF or PNG image.")

class HCIDataset(Dataset):
    """Custom dataset for the HCI dataset.

    Args:
        image_paths (list): List of image paths.
        transform (list): List of transformations to apply to the images.

    Returns:
        np.ndarray: The transformed image.

    """

    def __init__(self, image_paths, transform=None, is_train=True):
        self.image_paths = image_paths
        self.transform = transform
        self.is_train = is_train

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        while True:
 
            img_path = self.image_paths[idx]

            # image = tifffile.imread(img_path)
            # Load the image
            image = load_image(img_path)
            # Check if the image is 16-bit and convert to 8-bit if necessary
            if image.dtype == np.uint16:
                image = preprocess_image(image, 0.01, 99.9)

            if image.shape[0] == 5:
                # Move the first dimension to the end
                image = np.transpose(image, (1, 2, 0))
                
            # Normalize the image if the max and min are not between 0 and 1
            if image.max() > 1 or image.min() < 0:
                # Normalize the image to the range [0, 1]
                image = (image / 255).astype(np.float32)

            # toy label
            label = img_path

            if self.transform:
                try:
                    for t in self.transform:
                        image = t(image)
                    if self.is_train:
                        image = image.permute(0, 3, 1, 2)
                    return image, label
                except ValueError as e:
                    print(f"Skipping image {img_path}: {e}")
                    idx = (idx + 1) % len(self.image_paths)
                    continue

            return image, label

def build_dataset(is_train, args):
    transform = build_transform(is_train, crop_size=args.input_size)

    # Load the metadata
    metadata = pd.read_pickle(args.data_path)
    if is_train:
        # Extract the image paths from the DataFrame
        image_paths = metadata["image_path_list_8bit"].tolist()
    else:
        # # Extract the image paths from the DataFrame
        # image_paths = metadata["image_path_list"].tolist()
        try:
            image_paths = metadata["image_path_list"].tolist()
        except KeyError:
            image_paths = metadata["image_path_list_8bit"].tolist()

    if args.debug:
        image_paths = image_paths[:3]

    # Create the custom dataset
    dataset = HCIDataset(image_paths, transform=transform, is_train=is_train)

    return dataset

