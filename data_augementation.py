import os
import numpy as np
import cv2
from glob import glob
from tqdm import tqdm  # for progress bars
import imageio # to read the gif masks
# for data augmentation we use the albumentations library
from albumentations import HorizontalFlip, VerticalFlip, Rotate



def create_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)
        
        
def load_data(path):
    train_x = sorted(glob(os.path.join(path, r'DRIVE\training\images', '*.tif')))
    train_y = sorted(glob(os.path.join(path, r'DRIVE\training\1st_manual', '*.gif')))
    
    test_x = sorted(glob(os.path.join(path, r'DRIVE\test\images', '*.tif')))
    test_y = sorted(glob(os.path.join(path, r'DRIVE\test\1st_manual', '*.gif')))
    
    return (train_x, train_y), (test_x, test_y)



def augment_image(images, manuals, save_path, augment=True):
    size = (512,512)
    
    for idx, data in enumerate(tqdm(zip(images,manuals), total=len(images))):
        x = data[0] 
        y = data[1]
        name1 = x.split('\\')[-1].split('.')[0]
        name2 = y.split('\\')[-1].split('.')[0]
        
        x = cv2.imread(x, cv2.IMREAD_COLOR)
        y = imageio.mimread(y)[0]
        
        if augment == False:
            X = [x]
            Y = [y]
                    
        else:
            # Horizontal flip:
            aug = HorizontalFlip(p=1.0)
            augmented = aug(image=x, mask=y)
            x1 = augmented['image']
            y1 = augmented['mask']
            
            
            # Vertical flip:
            aug = VerticalFlip(p=1.0)
            augmented = aug(image=x, mask=y)
            x2 = augmented['image']
            y2 = augmented['mask']
            
            # 45deg Rotations :
            aug = Rotate(limit=45, p=1.0)
            augmented = aug(image=x, mask=y)
            x3 = augmented['image']
            y3 = augmented['mask']
            
            X = [x,x1,x2,x3]
            Y = [y,y1,y2,y3]
            
        index = 0
        for x,y in zip(X,Y):
            x = cv2.resize(x,size)
            y = cv2.resize(y,size)

            save_name1 = f'{name1}_{index}.png' 
            save_name2 = f'{name2}_{index}.png'
            
            image_path1 = os.path.join(save_path+'\image',save_name1)
            image_path2 = os.path.join(save_path+'\manual',save_name2)
            cv2.imwrite(image_path1,x)
            cv2.imwrite(image_path2,y)
            index +=1
            
        
    
    
if __name__ == '__main__':
    np.random.seed(42)
    
    '''we load the data'''
    current_path = os.getcwd()
    (train_x, train_y), (test_x, test_y) = load_data(current_path)
    
    # print(f'Train: {len(train_x)} - {len(train_y)}')
    # print(f'Test: {len(test_x)} - {len(test_y)}')
    
    
    '''we create a new directories for the new data'''
    create_directory(r'new_data\train\image')
    create_directory(r'new_data\train\manual')
    create_directory(r'new_data\test\image')
    create_directory(r'new_data\test\manual')
    
    
    '''we augment the training data'''
    augment_image(train_x,train_y, r'new_data\train')
    
    '''we resize the testing data'''
    augment_image(test_x,test_y, r'new_data\test',augment=False)