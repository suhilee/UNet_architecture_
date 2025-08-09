import os
import time
from glob import glob
from tqdm import tqdm  # progress bar

import torch
from torch.utils.data import DataLoader
import torch.nn as nn

from data_prep import Drive_dataset
from model import U_NET
from loss import Dice_loss, Dice_BCE_loss
from tools import seeding, create_dir, epoch_time

################################################################### 


def train(model, loader, optimizer, loss_func, device):
    running_loss = 0
    
    # turning the model to the training mode
    model.train()
    
    for images, manuals in loader:
        
        # we move the data to the GPU 
        images = images.to(device, dtype=torch.float32)
        manuals = manuals.to(device, dtype=torch.float32)
        
        # we reset the optimizer's gradients
        optimizer.zero_grad()
        
        # forward pass
        predictions = model(images)
        
        # loss calculation 
        loss = loss_func(predictions, manuals)
        
        # backward pass : computing the gradients values
        loss.backward()
        
        # optimize the model parameters 
        optimizer.step()
        
        # updating the runtime_loss 
        running_loss += loss.item()
        
        # averaginig the loss 
        loss_over_epoch = running_loss / len(loader)
    
    return loss_over_epoch
        

def validate(model, loader, loss_func, device):
    running_loss = 0
    
    # turning the model to the evaluation mode
    model.eval()
    
    # freezing the learning :
    with torch.no_grad():
        for images, manuals in loader:
            images = images.to(device, dtype=torch.float32)
            manuals = manuals.to(device, dtype=torch.float32)
            
            predictions = model(images)
            
            loss = loss_func(predictions, manuals)
            
            running_loss += loss.item()
            
            loss_over_epoch = running_loss / len(loader)
            
        return loss_over_epoch
    
    
if __name__ == '__main__':
    # we fix randomness for reproducibility 
    seeding(42)
    
    # we create a directory for files
    create_dir('files')
    
    # we load the augmented data
    path = os.getcwd()
    
    train_x = sorted(glob(os.path.join(path,r'new_data\train\image\*')))
    train_y = sorted(glob(os.path.join(path,r'new_data\train\manual\*')))
    
    test_x = sorted(glob(os.path.join(path,r'new_data\test\image\*')))
    test_y = sorted(glob(os.path.join(path,r'new_data\test\manual\*')))
    
    # print(len(train_x))
    # print(len(test_x))
    
    """ Hyperparameters """
    Height = 512
    Weidth = 512
    size = (Height, Weidth)
    batch_size = 2
    num_epochs = 50
    learning_rate = 1e-4
    
    # we will save the trained model state here :
    checkpoint_path = r'files\checkpoint.pth'
    
    ''' Dataset and loader '''
    train_dataset = Drive_dataset(train_x, train_y)
    test_dataset = Drive_dataset(test_x, test_y)
    
    train_data_loader = DataLoader(
        dataset = train_dataset,
        batch_size = batch_size,
        shuffle = True,
        num_workers = 8
    )
    
    test_data_loader = DataLoader(
        dataset = test_dataset,
        batch_size = batch_size,
        shuffle = False,
        num_workers = 8
    )
    
    
    ''' Training setup '''
    my_device = torch.device('cuda')
    model = U_NET()
    model = model.to(device=my_device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr= learning_rate)
    schedular = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, verbose=True)
    loss_fct = Dice_BCE_loss()
    
    
    ''' Training phase '''
    best_validation_loss = float('inf')
    
    for epoch in tqdm(range(num_epochs), desc="Training Epochs", unit="epoch"):
        start_time = time.time()
        
        # feedforward and backprobagation 
        loss_train = train(model, train_data_loader, optimizer, loss_fct, my_device)
        loss_validation = validate(model, test_data_loader, loss_fct, my_device)
        
        
        # we save the model if it's better than the previous ones
        if loss_validation < best_validation_loss:
            information2 = f' Validation loss improved from {best_validation_loss : 2.3f} to {loss_validation : 2.3f}'
            print(information2)
            best_validation_loss = loss_validation
            torch.save(model.state_dict(), checkpoint_path)
            
            
        end_time = time.time()
        
        mins, secs = epoch_time(start_time, end_time)
        
        information = f'Epoch : {epoch+1 :02} | Epoch time : {mins}m {secs}s \n'
        information += f'\t Train loss : {loss_train:.3f} \n'
        information += f'\t Validation loss : {loss_validation:.3f} \n'
        
        tqdm.write(information)