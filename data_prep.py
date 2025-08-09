import numpy as np
import cv2
import torch
from torch.utils.data import Dataset


''' this class will helps us prepare the data to be compatible with the 
    pythorch model i.e : normalisation / to torch matrix '''
    
class Drive_dataset(Dataset):
    def __init__(self, images_path, manuals_path):
        self.images_path = images_path
        self.manuals_path = manuals_path
        self.cardinal_sample = len(images_path)
        
    def __getitem__(self, index):
        # images preparation :
        image = cv2.imread(self.images_path[index], cv2.IMREAD_COLOR)
        image = image.astype(np.float32)
        image /= 255.0  # format (512, 512, 3)
        image = np.transpose(image, (2, 0, 1)) ## format (3, 512, 512) with permutation (2, 0 , 1)
        image = image.astype(np.float32)
        image = torch.from_numpy(image)
        
        # manuals preparation :
        manual = cv2.imread(self.manuals_path[index], cv2.IMREAD_GRAYSCALE)
        manual = manual.astype(np.float32)
        manual /= 255.0  # format (512,512)
        manual = np.expand_dims(manual, axis=0) # format (1, 512, 512)
        manual = manual.astype(np.float32)
        manual = torch.from_numpy(manual)
        
        return image, manual
    
    def __len__(self):
        return self.cardinal_sample
    
