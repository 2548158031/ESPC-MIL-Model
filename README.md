<div align="center">

# Weakly-Supervised Ultrasound Image Segmentation with Elliptical Shape Prior Constraint

#### Updated on Oct. 24, 2025



#### In US examinations, the elliptical region formed by intersecting lines used by radiologists for target annotation serves as a crucial prior information. Therefore, we propose a novel weakly supervised method called elliptical shape prior constraint MIL (ESPC-MIL) for pixel-level segmentation of US images.


<hr style=" height:2px;border:none;border-top:2px dotted #185598;" />

## ✨Paper

This repository provides the official implementation of ESPC-MIL Model.

**Weakly-Supervised Ultrasound Image Segmentation with Elliptical Shape Prior Constraint** (Artificial Intelligence in Medicine, *Under Review*)



## ✨Architecture of ESPC-MIL
An overview of our method is presented in Fig. 1.

<img src="[ESPC-MIL.png](https://github.com/CYWang-kayla/ESPC-MIL-Model/blob/main/documents/ESPC-MIL.png)" style="zoom: 67%;" />

Fig. 1 The framework of elliptical shape prior constraint multiple instance learning (ESPC-MIL). The multiple instance learning based on elliptic shape prior constraint implement weakly supervised segmentation under elliptical boundary annotations.



## ✨Dataset

|      |      Organ      | Source  | Image |     Target      |                            Links                             |
| ---: | :-------------: | :-----: | :---: | :-------------: | :----------------------------------------------------------: |
|    1 |  Breast (BUSI)  |  Open   |  647  |  Breast tumor   | [BUSI](https://www.kaggle.com/datasets/subhajournal/busi-breast-ultrasound-images-dataset) |
|    2 | Achilles tendon | Private |  555  | Achilles tendon |                              -                               |
|    3 |  Median nerve   | Private |  875  |  Median nerve   |                              -                               |
|    4 |     Breast      | Breast  |  674  |  Breast tumor   |                              -                               |




## ✨Installation & Preliminary
1. Clone the repository.
    ```
    git clone https://github.com/CYWang-kayla/ESPC-MIL-Model.git
    cd ESPC-MIL
    ```
2. Create a virtual environment for ESPC-MIL and activate the environment.
    ```
    conda create -n ESPC-MIL python=3.9
    conda activate ESPC-MIL
    ```
3. Install Pytorch.
   (You can follow the instructions [here](https://pytorch.org/get-started/locally/))

5. Install other dependencies.
   ```
    pip install -r requirements.txt
   ```

## ✨Training the ESPC-MIL

1. Train the ESPC-MIL with your own datasets
   ```
    python train.py
   ```
2. Test the ESPC-MIL with your own datasets
   ```
    python test.py
   ```

