import torch 
import torch.nn as nn
import torch.nn.functional as func


class Dice_loss(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, input_image, ground_truth, epsilon=1):
        
        # in case we are not using sigmoid in the end of the model
        input_image = torch.sigmoid(input_image)
        
        # we flatten the data 
        input_image = input_image.view(-1)
        ground_truth = ground_truth.view(-1)
        
        intersection = (input_image * ground_truth).sum()
        dice = (2.0 * intersection + epsilon) / (input_image.sum() + ground_truth.sum() + epsilon)
        
        
        return 1 - dice.mean()
    
    

class Dice_BCE_loss(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, input_image, ground_truth, epsilon=1):
        
        # in case we are not using the sigmoid in the end of the model
        input_image = torch.sigmoid(input_image)
        
        # we flatten the data 
        input_image = input_image.view(-1)
        ground_truth = ground_truth.view(-1)
        
        intersection = (input_image * ground_truth).sum()
        dice = (2.0 * intersection + epsilon) / (input_image.sum() + ground_truth.sum() + epsilon)
        
        dice_loss = 1 - dice
        bce = func.binary_cross_entropy(input_image, ground_truth, reduction='mean')
        
        final_loss = bce + dice_loss.mean()
        
        return final_loss
    