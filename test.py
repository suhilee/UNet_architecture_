import os
import time
from operator import add
import numpy as np
from glob import glob
import cv2
from tqdm import tqdm 
import torch
from sklearn.metrics import accuracy_score, f1_score, jaccard_score, precision_score, recall_score

from model import U_NET
from tools import create_dir, seeding



def metrics_calculator(y_true, y_predicted):
    # here we assume that both the y_true and y_predicted are normalised (over 255)
    # we will binrize both inputs with threshold of t=0.5

    # we load back our inputs to the cpu and store them as numpy arrays
    y_true = y_true.cpu().numpy()
    y_predicted = y_predicted.cpu().numpy()
    
    y_true = y_true > 0.5
    y_true = y_true.astype(np.uint8)
    y_true = y_true.reshape(-1)
    
    y_predicted = y_predicted > 0.5
    y_predicted = y_predicted.astype(np.uint8)
    y_predicted = y_predicted.reshape(-1)
    
    score_jaccard = jaccard_score(y_true, y_predicted)
    score_f1 = f1_score(y_true, y_predicted)
    score_recall = recall_score(y_true, y_predicted)
    score_precision = precision_score(y_true, y_predicted)
    score_acc = accuracy_score(y_true, y_predicted)

    return [score_jaccard, score_f1, score_recall, score_precision, score_acc]

def gray_prep(manual):
    manual = np.expand_dims(manual, axis=-1)    # format (512, 512, 1)
    manual = np.concatenate([manual, manual, manual], axis=-1)  # format (512, 512, 3)
    return manual

if __name__ == '__main__':
    ''' we fix the seeding '''
    seeding(42)
    
    ''' we create a folder for our U-NET results '''
    create_dir('UNET_results')
    
    # we load the test dataset 
    current_path = os.getcwd()
    test_x = sorted(glob(os.path.join(current_path, r'new_data\test\image\*.png')))
    test_y = sorted(glob(os.path.join(current_path, r'new_data\test\manual\*.png')))
    
    '''we load the parameters we learnt (stored in the checkpoint file)'''
    
    checkpoint_path = r'files\checkpoint.pth'
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = U_NET()
    model = model.to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    
    # setting the model in the evaluation mode 
    model.eval()
    
    
    # we collect the metrics used in the evaluation in 'metrics_score'
    metrics_score = [0, 0, 0, 0, 0]
    execution_time = []
    
    
    for idx, data in enumerate(tqdm(zip(test_x, test_y), total=len(test_y))):
        x = data[0] 
        y = data[1]
        name1 = x.split('\\')[-1].split('.')[0]
        name2 = y.split('\\')[-1].split('.')[0]
        
        # images preparation :
        image_original = cv2.imread(x, cv2.IMREAD_COLOR)
        image = image_original.astype(np.float32)
        image /= 255.0  # format (512, 512, 3)
        image = np.transpose(image, (2, 0, 1)) ## format (3, 512, 512) with permutation (2, 0 , 1)
        image = np.expand_dims(image, axis=0) ## format (1, 3, 512, 512) for batch dimension
        image = image.astype(np.float32)
        image = torch.from_numpy(image)
        image = image.to(device)
        
        
        # manuals preparation :
        manual_original = cv2.imread(y, cv2.IMREAD_GRAYSCALE)
        manual = manual_original.astype(np.float32)
        manual /= 255.0  # format (512,512)
        manual = np.expand_dims(manual, axis=0) # format (1, 512, 512)
        manual = np.expand_dims(manual, axis=0)  # format (1, 1, 512, 512) for batch dimension
        manual = manual.astype(np.float32)
        manual = torch.from_numpy(manual)
        manual = manual.to(device)
        
        # Testing :
        with torch.no_grad():
            # we will calculate the time taken to output each prediction
            start_time = time.time()
            
            prediction = model(image)
            prediction = torch.sigmoid(prediction)
            
            end_time = time.time()
            interval_size = end_time - start_time
            execution_time.append(interval_size)
            
            instance_score = metrics_calculator(prediction, manual)
            
            # we use the add operator to increment all metrics simulatinusly through iterations
            metrics_score = list(map(add,metrics_score, instance_score))
            
            # we drop the batch dimension to prepare for saving results
            prediction = prediction[0].cpu().numpy() # format (1, 512, 512)
            prediction = np.squeeze(prediction, axis=0) # format (512,512)
            prediction = prediction > 0.5
            prediction = np.array(prediction, dtype=np.uint8)
            
            # we triple the layer to concatenate the rgb image with the manuals and the predictions in one image
            ready_manual = gray_prep(manual_original)
            ready_prediction = gray_prep(prediction)
            ready_prediction *= 255
            
            # we create a separator for the images :
            separator = np.ones((512, 5, 3)) * 100 
            
            full_image = np.concatenate(
                [image_original, separator, ready_manual, separator, ready_prediction], axis=1
            )
            
            cv2.imwrite(f'final__{idx}.png', full_image)
        
    
    # now we normalise the scores :
    
    jaccard = metrics_score[0]/len(test_x)
    f1 = metrics_score[1]/len(test_x)
    recall = metrics_score[2]/len(test_x)
    precision = metrics_score[3]/len(test_x)
    acc = metrics_score[4]/len(test_x)
    print(f"Jaccard: {jaccard:1.4f} - F1: {f1:1.4f} - Recall: {recall:1.4f} - Precision: {precision:1.4f} - Acc: {acc:1.4f}")
    