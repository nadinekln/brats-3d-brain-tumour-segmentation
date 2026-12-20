## Results

The 3D Attention U-Net achieved the following Dice scores across the three tumour sub-regions:

| Region | Dice |
|---|---:|
| Whole Tumour (WT) | 0.88 |
| Tumour Core (TC) | 0.83 |
| Enhancing Tumour (ET) | 0.79 |

**Model:** 3D Attention U-Net  
**Dataset:** BraTS  
**Training set:** 369 patients  
**Input modalities:** T1, T1ce, T2 and FLAIR

Predictive uncertainty was estimated using Monte Carlo Dropout, producing voxel-wise uncertainty maps to assess model confidence.
