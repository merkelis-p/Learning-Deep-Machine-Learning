import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torch
from cityscapesscripts.helpers.labels import id2label


class CityscapesDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        self.images = []
        self.masks = []

        # Populate the lists with file paths
        for city in os.listdir(images_dir):
            city_image_dir = os.path.join(images_dir, city)
            city_mask_dir = os.path.join(masks_dir, city)
            if not os.path.isdir(city_image_dir):
                continue

            for file_name in os.listdir(city_image_dir):
                if file_name.endswith('_leftImg8bit.png'):
                    image_path = os.path.join(city_image_dir, file_name)
                    mask_name = file_name.replace('leftImg8bit', 'gtFine_labelIds')
                    mask_path = os.path.join(city_mask_dir, mask_name)
                    self.images.append(image_path)
                    self.masks.append(mask_path)

    def __getitem__(self, index):
        image_path = self.images[index]
        mask_path = self.masks[index]

        image = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        if self.transform:
            transformed = self.transform(image=np.array(image), mask=np.array(mask))
            image = transformed['image']
            mask = transformed['mask']

        # Convert the PIL mask image to a numpy array
        mask = np.array(mask)

        # Convert mask label IDs to train IDs
        mask_train_ids = np.full(mask.shape, 255, dtype=np.int64)  # Default ignore index
        for label_id, label in id2label.items():
            mask_train_ids[mask == label_id] = label.trainId if not label.ignoreInEval else 255

        # Convert the numpy array to a tensor
        mask = torch.from_numpy(mask_train_ids).long()

        return image, mask

    def __len__(self):
        return len(self.images)
