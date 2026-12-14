# Cloud Identifier

> [!NOTE]
> At the moment this is just an experimental hobby project, so there are still work in progress and a lot of things to polish.

The purpose of this project is to train a **convolutional neural network (CNN)** with a custom dataset of 2367 cloud images mostly taken from the ground and classified in **11 categories** according *World Meteorological Organization's (WMO)* genera-based classification recommendation: altocumulus (Ac), altostratus (As), cumulonimbus (Cb), cirrocumulus (Cc), cirrus (Ci), cirrostratus (Cs), contrail (Ct), cumulus (Cu), nimbostratus (Ns), stratocumulus (Sc) and stratus (St) (the description of each category is included in **Table 1**). The resulting model should be able to identify the presence of **one or multiple cloud types** from any sky image provided by the user.

**Table 1**. Cloud category classification criteria (extracted from [WMO's page](https://cloudatlas.wmo.int/en/cloud-classification-summary.html))

| Scientific name | Abbreviation | Description |
| --- | --- | --- |
| Cirrus | Ci | Detached clouds in the form of white, delicate filaments or white or mostly white patches or narrow bands. These clouds have a fibrous (hair-like) appearance, or a silky sheen, or both. |
| Cirrocumulus | Cc | Thin, white patch, sheet or layer of cloud without shading, composed of very small elements in the form of grains, ripples, etc., merged or separate, and more or less regularly arranged; most of the elements have an apparent width of less than 1°. |
| Cirrostratus | Cs | Transparent, whitish cloud veil of fibrous (hair-like) or smooth appearance, totally or partly covering the sky, often producing halo phenomena. |
| Altocumulus | Ac | White or grey, or both white and grey, patch, sheet or layer of cloud, generally with shading, composed of laminae, rounded masses, rolls, etc., which are sometimes partly fibrous or diffuse and which may or may not be merged; most of the regularly arranged small elements usually have an apparent width between 1° and 5°. |
| Altostratus | As | Greyish or bluish cloud sheet or layer of striated, fibrous or uniform appearance, totally or partly covering the sky, and having parts thin enough to reveal the Sun at least vaguely, as through ground glass. Altostratus does not show halo phenomena. |
| Nimbostratus | Ns | Grey cloud layer, often dark, the appearance of which is rendered diffuse by more or less continuously falling rain or snow, which, in most cases, reaches the ground. It is thick enough throughout to blot out the Sun. |
| Stratocumulus | Sc | Grey or whitish, or both grey and whitish, patch, sheet or layer of cloud that almost always has dark parts, composed of tessellations, rounded masses, rolls, etc., which are non-fibrous (except for virga) and which may or may not be merged; most of the regularly arranged small elements have an apparent width of more than 5°. |
| Stratus | St | Generally grey cloud layer with a fairly uniform base, which may give drizzle, snow or snow grains. When the Sun is visible through the cloud, its outline is clearly discernible. Stratus does not produce halo phenomena except, possibly, at very low temperatures. |
| Cumulus | Cu | Detached clouds, generally dense and with sharp outlines, developing vertically in the form of rising mounds, domes or towers, of which the bulging upper part often resembles a cauliflower. The sunlit parts of these clouds are mostly brilliant white; their base is relatively dark and nearly horizontal. |
| Cumulonimbus | Cb | Heavy and dense cloud, with a considerable vertical extent, in the form of a mountain or huge towers. At least part of its upper portion is usually smooth, or fibrous or striated, and nearly always flattened; this part often spreads out in the shape of an anvil or vast plume. |
| Contrail | Ct | Long, thin and white artificial clouds formed from the condensation trails left behind an aircraft. |

## Dataset

The dataset with which the CNN is trained is based on the [Cirrus Cumulus Stratus Nimbus (CCSN) Database](https://github.com/upuil/CCSN-Database), created by [Zhang, J. L. et al. (2018) [1]](https://doi.org/10.1029/2018GL077787) and used in similar projects such as [Li, S. et al. (2023) [2]](https://doi.org/10.3390/s23187957). It has been manually relabelled in order to make it compatible with a **multi-label classification structure**, so that the simultaneous presence of multiple categories in a single image (which is very common in this field) is no longer a problem for the model. **Figure 1** shows an example of part of a batch in the training dataset.

**Figure 1**. Example of the dataset used to train the model

![](./images/figure1.png)

> [!WARNING]
> During the manual relabelling process, several labels were changed or added following the closest criteria to the descriptions shown in **Table 1**. However, since I do not consider myself an expert in this field, some images could be wrongly labelled. Such potential errors should clearly not be attributed to the authors of the original CCSN dataset.

## Model

The model provided is currently based on the **ResNet** CNN architecture introduced by *Microsoft Research* in 2015. Particularly, it uses the **ResNet-18** version, which is the overall simplest and fastest one, and gives pretty accurate results. However, more complex and modern architectures can be used in the future to further improve the performance of the model.

Provisionally, all the model construction and training is managed through [FastAi](https://github.com/fastai/fastai) python library, as its high level API makes quick experimentation very simple. However, the intention is to develop a much robust and clear code structure with [PyTorch](https://github.com/pytorch/pytorch).

Given the small size of the dataset, **transfer learning** has been used to properly train the model by fine-tuning a pretrained CNN (previously trained on *ImageNet*) for approximately 20 epochs in total (keeping the backbone initially frozen for 3 epochs) and with a base learning rate of the order of 1e-3. With a simple RTX 2060 GPU, a Ryzen 5 3600X 6-core CPU and 32 GB of DDR4 RAM, the training process has idled at approximately 10 s/epoch.

In order to improve the flexibility of the model, **data augmentation** (i.e. horizontal flips, random crops, color transformations, etc.) has been applied to the training images and the **loss function has been weighted** with the positive ratios of each category to compensate from any possible label imbalance. Also, **Test Time Augmentation (TTA)** can be applied at inference to potencially improve the accuracy of the model without retraining.

## TODO

- [x] Add a small partition of the original dataset to test the model (i.e. 80% training set, 15% validation set and 15% test set).

- [ ] Provide detailed model performance metrics (per category metrics, confusion matrices, hyperparameter analysis, etc.).

- [ ] Train more complex CNN architectures such as ResNet-34 or ResNet-50 (or even other families such as ConvNeXT).

- [ ] Refactor the code to mostly use PyTorch instead of the massive FastAI library.

- [ ] Develop a web/app interface to use the trained model to predict clouds from user images.

- [ ] Train the model with much bigger datasets:
    - [TJNU Ground based Cloud Dataset (GCD) [3]](https://github.com/shuangliutjnu/TJNU-Ground-based-Cloud-Dataset) --> 19000 images
    - [TJNU Large-scale Multimodal Ground-based Cloud Database (LMGCD)](https://github.com/shuangliutjnu/TJNU-Large-scale-Multimodal-Ground-based-cloud-Database) --> 10000 images
    - [HuaYun BJUT MIP Cloud Dataset (HBMCD) [4]](https://github.com/SadaharuZL/HuaYun-BJUT-MIP-Cloud-Dataset/tree/master) --> 25119 images

## References

1) Zhang, J. L., Liu, P., Zhang, F., & Song, Q. Q. (2018). CloudNet: Ground‐based cloud classification with deep convolutional neural network. *Geophysical Research Letters*, 45, 8665–8672. DOI: https://doi.org/10.1029/2018GL077787

2) Li, S., Wang, M., Sun, S., Wu, J. & Zhuang, Z. (2023). CloudDenseNet: Lightweight ground-based cloud classification method for large-scale datasets based on reconstructed DenseNet. *Sensors (Basel)*, 23(18), 7957. DOI: https://doi.org/10.3390/s23187957

3) Liu, S., Duan, L., Zhang, Z., Cao, X. & Durrani, T. S. (2022). Ground-based remote sensing cloud classification via context graph attention network.*IEEE Transactions on Geoscience and Remote Sensing*, 60, 1-11. DOI: https://doi.org/10.1109/TGRS.2021.3063255

4) Zhang, L., Jia, K., Liu, P. & Fang, C. (2020). Cloud recognition based on lightweight neural network. *Asia-Pacific Signal and Information Processing Association Annual Summit and Conference (APSIPA ASC)*, 1033-1042. LINK: https://ieeexplore.ieee.org/document/9306413