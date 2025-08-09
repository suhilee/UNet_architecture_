
# U-Net Based Retinal Vessel Segmentation (PyTorch)

This project implements a **U-Net architecture** in PyTorch to perform **retinal vessel segmentation** from fundus images.  
It uses the **DRIVE dataset** for training and evaluation.

![U-Net Architecture](u-net-architecture.png)

## 📂 Project Structure

.

├── data_augementation.py # Data augmentation utilities

├── data_prep.py # Data preprocessing scripts

├── loss.py # Custom loss functions

├── model.py # U-Net model definition

├── test.py # Model evaluation script

├── tools.py # Helper functions

├── train.py # Model training script

├── scores.txt # Saved evaluation metrics

├── DRIVE/ # Original DRIVE dataset (train/test/manual/masks)

├── new_data/ # Augmented dataset

├── my_final_results/ # Model output segmentation results

├── files/checkpoint.pth # Saved trained model weights

└── UNET_paper_2015.pdf # Original U-Net paper

## 📊 Dataset

This project uses the **DRIVE dataset** for retinal vessel segmentation.  
Folder structure:

- **training**  
  - `images`: Fundus images for training  
  - `1st_manual`: Ground truth vessel masks  
  - `mask`: Binary masks  

- **test**  
  - `images`: Fundus images for testing  
  - `1st_manual`: Ground truth vessel masks  
  - `mask`: Binary masks  

- **new_data**: Contains augmented training and test images.


## 📚 References
- Ronneberger et al., **"U-Net: Convolutional Networks for Biomedical Image Segmentation"** (2015). [PDF](UNET_paper_2015.pdf) | [arXiv link](https://arxiv.org/abs/1505.04597)

📈 Results
Segmentation examples are saved in my_final_results.

Evaluation scores are available in scores.txt.