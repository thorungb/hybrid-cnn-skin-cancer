# Skin Cancer Classification with a Hybrid CNN Ensemble
This project develops a deep learning system for automatic skin lesion classification using the HAM10000 dataset, where dermoscopic skin images are classified into seven different skin cancer categories to support early and accurate medical diagnosis. The proposed approach combines three deep convolutional neural networks whose predictions are integrated through a performance-weighted soft-voting ensemble, enabling the model to achieve more robust and balanced classification performance across highly imbalanced skin lesion classes.

## Introduction & Motivation
Skin cancer is one of the most common cancers in the world. According to the World Health Organization (WHO), more than 1.5 million new cases of skin cancer are diagnosed every year. Among its subtypes, melanoma is particularly dangerous because delayed detection can become life-threatening. Although early-stage skin cancer has a very high survival rate, accurate visual diagnosis from dermatoscopic images remains genuinely difficult even for trained physicians. Lesions can appear highly similar across different classes, while variations in lighting and skin tone further affect appearance. In addition, rare lesion categories are seen so infrequently that even experienced dermatologists may not encounter enough examples to develop reliable intuition.

This combination of high clinical stakes, subtle visual differences, and severe class imbalance makes skin lesion classification a compelling machine learning problem. Despite years of research, it remains far from fully solved, and even small improvements in recall for malignant classes such as melanoma, actinic keratosis, and basal cell carcinoma can have a meaningful clinical impact. Beyond the medical motivation, the dataset itself presents several important practical deep learning challenges, including severe class imbalance, fine-grained visual discrimination, and limited labelled data for rare conditions.

This topic was chosen because it sits at the intersection of three important areas in modern deep learning: transfer learning from large-scale pretrained networks, learning under highly imbalanced data distributions, and ensemble methods for reducing prediction uncertainty. These techniques are not only valuable for skin cancer classification, but also broadly applicable to many real-world medical imaging problems.

## Problem Solving with Deep Learning
### The core difficulty of the problem 
A dermoscopic image contains spatial, textural, and colour patterns that carry diagnostic meaning, the arrangement of pigment networks, the irregularity of lesion borders, and the presence of specific structures like blue-white veils or regression areas. These patterns are not described by any fixed set of hand-designed rules, and they manifest differently at different image locations and scales.
### How other approaches work
1. **Traditional Machine Learning (e.g., SVM, Random Forest):** Traditional machine learning models cannot process raw images directly. You first need to manually extract features from the image, for example, color histograms, texture measurements, or shape descriptors. This step is called feature engineering, and it requires deep domain expertise. The quality of the model is completely limited by the quality of these hand-crafted features. If you miss an important visual pattern during feature extraction, the model will never learn it. For skin cancer, where the important signals are complex and subtle, this is a serious limitation.
2. **Rule-based Systems / Classical Image Processing:** Early computer-aided diagnosis tools used algorithms like thresholding, edge detection, and the ABCD rule (Asymmetry, Border, Color, Diameter). These work reasonably well for simple cases but fail badly when lesions are irregular, overlapping, or when image quality varies. They also cannot generalize across different patient skin tones or camera settings.
3. **Deep Learning with CNN:** A Convolutional Neural Network learns its own features directly from the raw pixel data. Instead of a human deciding "I will measure color contrast and border irregularity," the CNN discovers for itself which visual patterns are most useful for classification. This makes CNNs extremely powerful for image tasks because:
- They can detect spatial patterns at multiple scales (edges → textures → shapes → objects)
- They improve as more data is added, without needing manual re-engineering
- They can generalize across different image conditions
### Strengths and Weaknesses of the Deep Learning Approach

| Category | Aspect | Explanation |
|---|---|---|
| Strength | Automatic feature learning | The model learns important patterns directly from image pixels without requiring manual feature engineering. This reduces human effort and allows the network to discover complex visual features automatically. |
| Strength | High accuracy | CNN-based deep learning models often achieve higher accuracy than traditional machine learning methods in medical image classification tasks. |
| Strength | Scalability | After training, the model can process and classify a very large number of medical images quickly and at low operational cost. |
| Strength | Transfer learning | Pretrained models such as those trained on ImageNet can be fine-tuned for medical imaging tasks, improving performance even when the medical dataset is relatively small. |
| Weakness | Requires large datasets | Deep learning models generally need a large amount of labeled training data. In medical domains, collecting and annotating images is expensive and time-consuming. |
| Weakness | Black-box nature | The decision-making process of deep learning models is often difficult to interpret, which can reduce trust and transparency in clinical applications. |
| Weakness | Class imbalance | Some disease categories in datasets like HAM10000 contain significantly fewer samples than others, which may cause the model to become biased toward majority classes. |
| Weakness | Computational cost | Training deep learning models requires powerful hardware such as GPUs and may take a long time. Clinical deployment also requires sufficient computational infrastructure. |

## Deep Learning Architecture
The project uses three separate CNN backbones, each pretrained on ImageNet and then fine-tuned on skin cancer data. At inference time, their probability outputs are combined using a weighted soft-vote mechanism.

A CNN is specially designed to process grid-structured data like images. It works through three main operations:
- Convolution layers scan across the image with small filters (kernels) to detect local patterns such as edges, textures, and shapes. Each filter learns a different pattern.
- Pooling layers reduce the spatial size of the feature maps, keeping only the most important information. This also makes the model less sensitive to small shifts in position.
- Fully connected layers at the end take all the learned features and combine them to make a final class prediction.
### Architecture 1: DenseNet169
DenseNet169 (Dense Convolutional Network) is built around the idea of dense connections: every layer receives feature maps from all previous layers and passes its own feature maps to all subsequent layers. This is fundamentally different from ResNet's skip connections, which only skip a few layers.

The benefit of this design is two-fold. First, gradients flow much more easily back to early layers during training because every layer has a direct path to the loss. Second, features learned in shallow layers are directly reused by deep layers without being filtered through many transformations, which promotes feature reuse and keeps the network compact.

DenseNet169 has 169 layers organised into four dense blocks separated by transition layers. The final feature map is passed through global average pooling, producing a 1664-dimensional feature vector that feeds into our custom classification head.

<img width="626" height="416" alt="image" src="https://github.com/user-attachments/assets/723e2fc2-f34b-45cb-af5e-8dc111d1bfee" />

Total parameters (DenseNet169): approximately 14.3 million
### Architecture 2: ResNet50
ResNet uses residual connections (skip connections) that allow gradients to flow directly through the network, solving the vanishing gradient problem in deep networks. Each residual block computes output = F(x) + x, where F(x) is what the block learns, and x is the unchanged input. This makes it possible to train very deep networks reliably.
The backbone produces a 2,048-dimensional feature vector after global average pooling.

<img width="580" height="414" alt="image" src="https://github.com/user-attachments/assets/716e87a1-0071-45fc-a315-f5cb671e3e2c" />

Total parameters (ResNet50): approximately 25.6 million

### Architecture 3: VGG16 with Batch Normalization
VGG16 uses a simpler but deeper stack of small 3×3 convolutions. It lacks skip connections but compensates with batch normalization added after each convolutional layer. The feature extractor outputs a flattened 25,088-dimensional vector after the adaptive average pooling.

<img width="511" height="433" alt="image" src="https://github.com/user-attachments/assets/34ac8533-8dcb-4f1b-92b5-98118f10b482" />

VGG16-BN gets a larger first linear layer (25088 → 2048) than the others because its flattened feature vector is much larger than the global average-pooled outputs of DenseNet and ResNet. The two-stage reduction (25088 → 2048 → 512) allows the model to compress information gradually rather than in one large step.
### Activation Function: GELU
All classification heads use GELU (Gaussian Error Linear Unit) instead of the older ReLU. GELU smoothly gates the signal using a probability-weighted function:

<img width="283" height="61" alt="image" src="https://github.com/user-attachments/assets/05caf96f-e73f-424d-8baa-9c702d28c77d" />

where Φ(x) is the cumulative distribution function of the standard normal. In practice, it behaves like ReLU for large positive values but has a smoother curve near zero, which has been shown to improve training stability in modern architectures.
### Ensemble: Performance-Weighted Soft Vote
After individual training, the three models' probability outputs (after softmax) are combined with weights proportional to each model's validation macro-F1 score:

<img width="866" height="309" alt="image" src="https://github.com/user-attachments/assets/01008166-f108-4064-a225-d5d81cb72eb5" />

This ensures that a better-performing individual model has more influence over the final prediction. 
### Architecture Diagram

<img width="630" height="512" alt="image" src="https://github.com/user-attachments/assets/f8fddb82-4116-4461-8b11-eeb4c93e76e4" />

Each branch independently produces a 7-class probability distribution via softmax. The ensemble computes a weighted average of these distributions, where each model's weight is proportional to its validation macro-F1 score.
## Code Explanation 
The code is structured into six logical sections: configuration, data, loss function, model definitions, training, and evaluation. Each is explained below.
Code Access (GitHub Repository): https://github.com/thorungb/hybrid-cnn-skin-cancer

### Part 1: Configuration
This section imports all required libraries and defines all global hyperparameters and settings used throughout the project. Centralizing them here makes it easy to run experiments by modifying a single value without searching through the entire codebase.
```python
import os, warnings, copy, time, random, math
from pathlib import Path
from glob import glob
warnings.filterwarnings('ignore')
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
 
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
 
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve, f1_score
)
from sklearn.preprocessing import label_binarize
 
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False
 
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 
IMG_SIZE      = 224
BATCH_SIZE    = 32
PHASE1_EPOCHS = 10    # frozen backbone
PHASE2_EPOCHS = 40    # full fine-tune
LR_HEAD       = 3e-4
LR_BACKBONE   = 3e-5  # 10x smaller for pretrained layers
WEIGHT_DECAY  = 1e-4
NUM_WORKERS   = 2
PATIENCE      = 8
TTA_STEPS     = 5
FOCAL_GAMMA   = 2.0
 
CLASS_CODES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
CLASS_NAMES = [
    'Actinic keratosis', 'Basal cell carcinoma', 'Benign keratosis',
    'Dermatofibroma', 'Melanoma', 'Melanocytic nevi', 'Vascular lesions',
]
N_CLASSES = len(CLASS_CODES)
CODE2IDX  = {c: i for i, c in enumerate(CLASS_CODES)}
 
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
```

IMG_SIZE=224 matches the ImageNet pretraining resolution used by all three backbones. The two-phase learning rates (LR_HEAD=3e-4, LR_BACKBONE=3e-5) apply differential learning rates; the randomly initialised head needs larger updates, while the pretrained backbone weights should change slowly to avoid destroying useful learned features. SEED=42 ensures full reproducibility across runs.

### Part 2: Data Loading & Preparation
This section handles loading the HAM10000 CSV metadata, resolving image file paths, performing stratified train/validation/test splits, defining augmentation pipelines, and creating PyTorch DataLoaders with WeightedRandomSampler to address class imbalance.
```python
# -- Load metadata & image paths --
meta = pd.read_csv(os.path.join(DATASET_ROOT, 'HAM10000_metadata.csv'))
 
img_dirs = [
    os.path.join(DATASET_ROOT, 'HAM10000_images_part_1'),
    os.path.join(DATASET_ROOT, 'HAM10000_images_part_2'),
]
id2path = {}
for d in img_dirs:
    for p in glob(os.path.join(d, '*.jpg')):
        id2path[Path(p).stem] = p
 
meta['path']  = meta['image_id'].map(id2path)
meta = meta.dropna(subset=['path']).reset_index(drop=True)
meta['label'] = meta['dx'].map(CODE2IDX)
 
# -- Stratified split (64 / 16 / 20) --
train_val_df, test_df = train_test_split(
    meta, test_size=0.20, stratify=meta['label'], random_state=SEED
)
train_df, val_df = train_test_split(
    train_val_df, test_size=0.20, stratify=train_val_df['label'], random_state=SEED
)
 
# -- Augmentation pipelines --
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.RandomGrayscale(p=0.05),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
])
eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
tta_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 16, IMG_SIZE + 16)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
 
# -- Dataset class --
class SkinDataset(Dataset):
    def __init__(self, df, transform=None):
        self.paths     = df['path'].values
        self.labels    = df['label'].values
        self.transform = transform
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, int(self.labels[idx])
 
# -- WeightedRandomSampler --
def make_weighted_sampler(labels):
    class_counts   = np.bincount(labels)
    class_weights  = 1.0 / class_counts
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights), replacement=True
    )
 
sampler      = make_weighted_sampler(train_df['label'].values)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
                          num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)
```
The dataset exhibits significant class imbalance: nv (Melanocytic nevi) comprises over 66% of samples. WeightedRandomSampler assigns each training sample a weight inversely proportional to its class frequency, causing rare classes (e.g., df) to appear as frequently as nv in each batch. The training augmentation pipeline is deliberately aggressive, including random crop, perspective distortion, colour jitter, and random erasing, to maximise data diversity for rare classes. Test-Time Augmentation (TTA) uses a lighter stochastic transform to average predictions over 5 augmented views at inference time.

### Part 3: Loss Function
Standard cross-entropy treats all misclassified samples equally. Focal Loss down-weights easy examples (those that the model already classifies confidently) and concentrates learning on hard, misclassified cases. It also accepts per-class alpha weights derived from inverse class frequency to further counter imbalance.
```python
class FocalLoss(nn.Module):
    """
    Focal loss with per-class alpha weights derived from training class frequencies.
    Focuses learning on hard/minority examples by down-weighting easy predictions.
    """
    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer('alpha', alpha)
        self.gamma = gamma
 
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=1)
        p     = log_p.exp()
        pt    = p.gather(1, targets.unsqueeze(1)).squeeze(1)   # p of true class
        at    = self.alpha[targets]                             # per-class alpha
        focal_weight = at * (1 - pt) ** self.gamma
        loss  = -focal_weight * log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        return loss.mean()
 
def make_focal_loss(label_array: np.ndarray, gamma: float = FOCAL_GAMMA, device=DEVICE):
    counts = np.bincount(label_array, minlength=N_CLASSES).astype(np.float32)
    alpha  = torch.tensor(1.0 / counts, dtype=torch.float32)
    alpha  = alpha / alpha.sum() * N_CLASSES   # normalise
    return FocalLoss(alpha=alpha.to(device), gamma=gamma)
```

When a model predicts a sample correctly with high confidence (pt close to 1), the focal weight $(1 - p_t)^2$ becomes close to 0, effectively ignoring that sample. For hard examples where the model is uncertain (pt close to 0), the weight stays near 1, maximising the gradient signal. The alpha normalisation $w_i = \frac{\alpha_i}{\sum_{j=1}^{K} \alpha_j} K$ ensures the loss scale remains comparable to standard cross-entropy regardless of class frequencies.

### Part 4: Model Definitions
Each of the three CNN models is defined by replacing the original classification head with a custom two-layer MLP head using GELU activations, BatchNorm, and Dropout. Helper functions manage the freezing and unfreezing of backbone parameters and construct the differential optimiser for Phase 2.
```python
def build_densenet169(n_classes: int) -> nn.Module:
    model = models.densenet169(weights=models.DenseNet169_Weights.IMAGENET1K_V1)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Dropout(0.4),
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(512, n_classes),
    )
    return model
 
def build_resnet50(n_classes: int) -> nn.Module:
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Dropout(0.4),
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(512, n_classes),
    )
    return model
 
def build_vgg16(n_classes: int) -> nn.Module:
    model = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1)
    model.classifier = nn.Sequential(
        nn.Linear(25088, 2048),
        nn.BatchNorm1d(2048),
        nn.GELU(),
        nn.Dropout(0.4),
        nn.Linear(2048, 512),
        nn.BatchNorm1d(512),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(512, n_classes),
    )
    return model
 
# -- Backbone freeze / unfreeze utilities --
def freeze_backbone(model: nn.Module, model_type: str):
    if model_type == 'densenet':
        for name, param in model.named_parameters():
            if 'classifier' not in name: param.requires_grad = False
    elif model_type == 'resnet':
        for name, param in model.named_parameters():
            if 'fc' not in name: param.requires_grad = False
    elif model_type == 'vgg':
        for param in model.features.parameters(): param.requires_grad = False
 
def unfreeze_all(model: nn.Module):
    for param in model.parameters(): param.requires_grad = True
 
# -- Differential LR optimiser for Phase 2 --
def make_phase2_optimizer(model: nn.Module, model_type: str):
    if model_type == 'densenet':
        backbone_params = [p for n, p in model.named_parameters() if 'classifier' not in n]
        head_params     = list(model.classifier.parameters())
    elif model_type == 'resnet':
        backbone_params = [p for n, p in model.named_parameters() if 'fc' not in n]
        head_params     = list(model.fc.parameters())
    else:  # vgg
        backbone_params = list(model.features.parameters())
        head_params     = list(model.classifier.parameters())
    return optim.AdamW([
        {'params': backbone_params, 'lr': LR_BACKBONE},
        {'params': head_params,     'lr': LR_HEAD},
    ], weight_decay=WEIGHT_DECAY)
```
Note that DenseNet169 uses BatchNorm before the first Linear layer (instead of after), because DenseNet's output is already a normalized feature map from the dense blocks. The build_vgg16 classifier receives the larger (25088 -> 2048 -> 512) two-stage compression because VGG's fully-connected output is much larger than the global average-pooled outputs of DenseNet and ResNet.

### Part 5: Training Utilities & Two-Phase Training
The training utilities include a custom WarmupCosineScheduler and the two-phase training loop. A custom warmup scheduler linearly increases the learning rate from near zero to its base value during the warmup epochs, then follows a cosine decay schedule, which avoids early large gradient updates that could destabilise the pretrained weights.
```python
# -- Single epoch runner (train or eval) --
def run_epoch(model, loader, criterion, optimizer=None, scaler=None, train=True):
    model.train() if train else model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, lbls in loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            lbls = lbls.to(DEVICE, non_blocking=True)
            if train: optimizer.zero_grad(set_to_none=True)
            with autocast():
                logits = model(imgs)
                loss   = criterion(logits, lbls)
            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * imgs.size(0)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(lbls.cpu().numpy())
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    avg_loss   = total_loss / len(all_labels)
    accuracy   = (all_preds == all_labels).mean()
    macro_f1   = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return avg_loss, accuracy, macro_f1
 
# -- Custom warmup + cosine LR scheduler --
class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, eta_min=1e-7):
        self.optimizer     = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs  = total_epochs
        self.eta_min       = eta_min
        self.base_lrs      = [pg['lr'] for pg in optimizer.param_groups]
    def step(self, epoch):
        if epoch < self.warmup_epochs:
            scale = (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            scale    = self.eta_min + 0.5 * (1 - self.eta_min) * (1 + math.cos(math.pi * progress))
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = base_lr * scale
 
# -- Two-phase training loop --
def train_two_phase(model, model_type, model_name,
                    train_loader, val_loader,
                    phase1_epochs=PHASE1_EPOCHS,
                    phase2_epochs=PHASE2_EPOCHS,
                    patience=PATIENCE):
    model     = model.to(DEVICE)
    criterion = make_focal_loss(train_df['label'].values)
    scaler    = GradScaler()
    best_macro_f1 = 0.0
    best_weights  = None
 
    def run_phase(n_epochs, optimizer, scheduler, phase_label):
        nonlocal best_macro_f1, best_weights
        no_improve = 0
        for ep in range(1, n_epochs + 1):
            scheduler.step(ep - 1)
            tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, criterion,
                                               optimizer, scaler, train=True)
            vl_loss, vl_acc, vl_f1 = run_epoch(model, val_loader, criterion, train=False)
            if vl_f1 > best_macro_f1:
                best_macro_f1 = vl_f1
                best_weights  = copy.deepcopy(model.state_dict())
                no_improve    = 0
            else:
                no_improve += 1
                if no_improve >= patience: break   # early stopping
 
    # Phase 1: frozen backbone
    freeze_backbone(model, model_type)
    head_params = [p for p in model.parameters() if p.requires_grad]
    opt1 = optim.AdamW(head_params, lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    sch1 = WarmupCosineScheduler(opt1, warmup_epochs=2, total_epochs=phase1_epochs)
    run_phase(phase1_epochs, opt1, sch1, 'P1')
 
    # Phase 2: full fine-tune with differential LR
    unfreeze_all(model)
    opt2 = make_phase2_optimizer(model, model_type)
    sch2 = WarmupCosineScheduler(opt2, warmup_epochs=3, total_epochs=phase2_epochs)
    run_phase(phase2_epochs, opt2, sch2, 'P2')
 
    model.load_state_dict(best_weights)   # restore best checkpoint
    return model, history
 
# -- Train all three models --
densenet_model, densenet_history = train_two_phase(
    build_densenet169(N_CLASSES), 'densenet', 'DenseNet169', train_loader, val_loader)
resnet_model,   resnet_history   = train_two_phase(
    build_resnet50(N_CLASSES),   'resnet',   'ResNet50',    train_loader, val_loader)
vgg_model,      vgg_history      = train_two_phase(
    build_vgg16(N_CLASSES),      'vgg',      'VGG16-BN',    train_loader, val_loader)
```
Mixed-precision training (AMP) stores activations in float16, halving memory usage and allowing larger batch sizes, while keeping a float32 master copy of the weights for numerical stability. Gradient clipping at max_norm=1.0 prevents individual large gradients from destabilising training. The best model checkpoint is always restored based on validation macro-F1 (not accuracy), ensuring that the saved model generalises well across all seven classes.

### Part 6: Evaluation with TTA & Performance-Weighted Ensemble
After training, each model is evaluated on the test set using Test-Time Augmentation (TTA). Their softmax probability outputs are then combined via a performance-weighted soft-vote ensemble, where each model's weight is derived from its validation macro-F1 score.
```python
# -- Probability extraction (standard + TTA) --
def get_probs(model, loader):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            with autocast():
                logits = model(imgs)
            all_probs.append(F.softmax(logits, dim=1).cpu().numpy())
            all_labels.extend(lbls.numpy())
    return np.vstack(all_probs), np.array(all_labels)
 
def get_probs_tta(model, base_loader, tta_loader, tta_steps=TTA_STEPS):
    base_probs, labels = get_probs(model, base_loader)
    accumulated = base_probs.copy()
    for _ in range(tta_steps - 1):
        aug_probs, _ = get_probs(model, tta_loader)
        accumulated += aug_probs
    return accumulated / tta_steps, labels
 
# -- Evaluation helper --
def evaluate_from_probs(probs, labels, model_name='Model'):
    preds      = probs.argmax(axis=1)
    accuracy   = (preds == labels).mean()
    report     = classification_report(labels, preds,
                     target_names=CLASS_CODES, output_dict=True)
    labels_bin = label_binarize(labels, classes=list(range(N_CLASSES)))
    per_class_auc = [roc_auc_score(labels_bin[:, i], probs[:, i]) for i in range(N_CLASSES)]
    macro_auc = roc_auc_score(labels_bin, probs, average='macro', multi_class='ovr')
    return {'accuracy': accuracy, 'report': report,
            'per_class_auc': per_class_auc, 'macro_auc': macro_auc,
            'probs': probs, 'preds': preds, 'labels': labels}
 
# -- Evaluate individual models with TTA --
model_probs_tta = {}
for name, model in [('DenseNet169', densenet_model),
                     ('ResNet50',    resnet_model),
                     ('VGG16-BN',    vgg_model)]:
    probs, labels = get_probs_tta(model, test_loader, tta_loader)
    model_probs_tta[name] = probs
    results[name]  = evaluate_from_probs(probs, labels, name)
 
# -- Performance-weighted soft-vote ensemble --
model_val_f1 = {}
for name, model in [('DenseNet169', densenet_model),
                     ('ResNet50',    resnet_model),
                     ('VGG16-BN',    vgg_model)]:
    val_probs, val_labels = get_probs(model, val_loader)
    model_val_f1[name] = f1_score(val_labels, val_probs.argmax(1),
                                   average='macro', zero_division=0)
 
total_f1 = sum(model_val_f1.values())
weights  = {n: v / total_f1 for n, v in model_val_f1.items()}
 
ensemble_probs = sum(weights[n] * model_probs_tta[n] for n in weights)
ensemble_preds = ensemble_probs.argmax(axis=1)
ensemble_result = evaluate_from_probs(ensemble_probs, test_labels, 'Ensemble')
 
print(classification_report(test_labels, ensemble_preds, target_names=CLASS_CODES))
```
The ensemble weights are derived from validation macro-F1 rather than accuracy, because F1 better reflects performance across all seven classes under class imbalance. Using validation performance (not training performance) to determine weights ensures the weights reflect each model's true generalisation ability. TTA reduces variance in predictions by averaging over 5 stochastic augmented versions of each test image.

## Dataset & Training Method
The dataset used in this project is the HAM10000 ("Human Against Machine with 10000 training images") dataset, publicly available on Kaggle: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

It was originally published by Tschandl et al. (2018) and contains 10,015 dermoscopy images of skin lesions collected from different populations in Austria and Australia. Each image is labeled with one of 7 diagnostic categories:

| Code | Full Name | Description |
|---|---|---|
| akiec | Actinic Keratoses | Pre-cancerous rough skin patches caused by sun damage |
| bcc | Basal Cell Carcinoma | The most common type of skin cancer, slow-growing |
| bkl | Benign Keratosis | Non-cancerous skin growths |
| df | Dermatofibroma | Benign fibrous skin nodules |
| mel | Melanoma | The most dangerous skin cancer that can spread quickly |
| nv | Melanocytic Nevi | Common benign moles |
| vasc | Vascular Lesions | Lesions related to blood vessels |

### Data split
The dataset is split using stratified sampling (preserving class proportions in each split): 64% training, 16% validation, 20% test. With ~10,015 images, this gives approximately 6,410 training, 1,602 validation, and 2,003 test images.
### Training Procedure
Each of the three models is trained identically using train_two_phase:
- Phase 1: Frozen backbone (10 epochs): The backbone is frozen; only the new classification head is trained. AdamW optimiser with LR_HEAD = 3e-4 and weight_decay = 1e-4. Warmup cosine scheduler with 2-epoch linear warmup. The purpose is to bring the randomly initialised head to a stable initialisation before touching the pretrained features.
- Phase 2: Full fine-tune (up to 40 epochs): All parameters are unfrozen. AdamW with two parameter groups: backbone at LR_BACKBONE = 3e-5, head at LR_HEAD = 3e-4. Warmup cosine scheduler with 3-epoch warmup. Early stopping with patience = 8 based on validation macro-F1.
Throughout both phases: mixed-precision training (AMP), gradient clipping at max_norm = 1.0, Focal Loss with gamma = 2.0 and per-class alpha from inverse class frequency, and WeightedRandomSampler to balance batch composition.

## Model Evaluation
### Metrics Used
The evaluation reports the following metrics for each model and the final ensemble:
- Accuracy reports what fraction of all predictions are correct. In an imbalanced setting, this is a misleading metric because a model that always predicts nv achieves ~67% accuracy while being completely useless.
- Macro-averaged F1 computes F1 separately for each class and then takes the unweighted average. This treats all seven classes equally, regardless of how many examples each has, making it the most informative single metric for assessing whether the model works across the full diagnostic spectrum.
- Weighted-averaged F1 computes F1 per class and averages, weighted by class support. This is dominated by the majority class nv and provides a more realistic estimate of overall clinical usefulness.
- Macro-AUC (One-vs-Rest) measures how well the model ranks positive vs. negative examples for each class, then averages. AUC is threshold-independent and is useful for assessing model confidence and discrimination ability, particularly for rare classes.
- Per-class precision, recall, and F1 are reported individually because different classes have different clinical consequences for errors. Missing a melanoma (low recall for mel) is clinically worse than a false alarm.
### Results Analysis
This section presents the experimental results and visual outputs generated from the notebook implementation. The analysis includes training behaviour, evaluation metrics, confusion matrix interpretation, ROC curve analysis, and comparison between the CNN architectures and the ensemble model.
#### Per-Class Performance (Ensemble)

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| akiec | 0.63 | 0.86 | 0.73 | 65 |
| bcc | 0.63 | 0.93 | 0.75 | 103 |
| bkl | 0.61 | 0.73 | 0.66 | 220 |
| df | 0.44 | 0.96 | 0.60 | 23 |
| mel | 0.31 | 0.84 | 0.46 | 223 |
| nv | 0.99 | 0.60 | 0.75 | 1341 |
| vasc | 0.58 | 0.89 | 0.70 | 28 |

This table presents per-class precision, recall, F1-score, and AUC for the ensemble on the test set. From a clinical standpoint, recall for malignant classes (mel, akiec, bcc) is the most safety-critical metric: a missed melanoma is far more dangerous than a false positive that triggers an unnecessary biopsy.

<img width="889" height="690" alt="image" src="https://github.com/user-attachments/assets/a871dc13-6577-44b3-b68d-134e78313fa2" />

The ROC curves demonstrate strong discrimination capability across nearly all lesion classes. The ensemble achieved a Macro-AUC of 0.958, indicating excellent overall class separation ability. Classes such as dermatofibroma (df), basal cell carcinoma (bcc), and vascular lesions (vasc) achieved near-perfect AUC values above 0.98, showing that the model can reliably distinguish these lesions from other categories. Melanoma (mel) produced the lowest AUC among all classes, reflecting the difficulty of distinguishing melanoma from visually similar pigmented lesions such as melanocytic nevi (nv).

#### Confusion Matrix

<img width="1533" height="592" alt="image" src="https://github.com/user-attachments/assets/8a67e7ac-65ea-455a-a655-2af883ebc896" />

The confusion matrix analysis shows that the ensemble model achieved strong classification performance across most skin lesion categories on the HAM10000 test set. Classes such as dermatofibroma (df), basal cell carcinoma (bcc), and vascular lesions (vasc) achieved very high normalized recall values of approximately 0.96, 0.93, and 0.89, respectively, indicating that the model was able to correctly identify most samples from these classes. Melanoma (mel), which is the most clinically important class, achieved a recall of approximately 0.84, demonstrating good detection capability. However, some confusion remained between melanoma (mel), benign keratosis (bkl), and melanocytic nevi (nv), which is expected because these pigmented lesions often share visually similar dermoscopic features. The nv class showed the largest number of misclassifications, with some samples incorrectly predicted as melanoma, reflecting the difficulty of distinguishing benign moles from malignant lesions. From a clinical perspective, this trade-off is acceptable for a screening-oriented system because false positives generally lead only to additional examination, whereas missed melanoma cases may delay diagnosis and treatment. Overall, the confusion matrix demonstrates that the ensemble model learned meaningful diagnostic features while still facing challenges on visually overlapping lesion categories.

#### Overall Model Performance
| Model | Accuracy | Precision | Recall | F1-Score | Macro-AUC |
|---|---|---|---|---|---|
| DenseNet169 | 0.6485 | 0.5674 | 0.7766 | 0.6231 | 0.9499 |
| ResNet50 | 0.7259 | 0.6866 | 0.8490 | 0.7416 | 0.9633 |
| VGG16-BN | 0.4304 | 0.3614 | 0.5915 | 0.3641 | 0.8671 |
| Ensemble | 0.6740 | 0.5994 | 0.8303 | 0.6651 | 0.9583 |

The ResNet50 model achieved the highest overall performance in terms of Accuracy, F1-score, and Macro-AUC. This indicates that residual learning enabled the network to learn deeper, more discriminative image features. Although the ensemble model achieved lower overall Accuracy and F1-score than ResNet50, it produced more stable and balanced predictions across multiple lesion classes.

## Reference Articles and Related Work
[1] Tschandl, P., Rosendahl, C., & Kittler, H. (2018) The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data, 5, 180161. https://doi.org/10.1038/sdata.2018.161
[2] Esteva, A., Kuprel, B., Novoa, R. A., et al. (2017) Dermatologist-level classification of skin cancer with deep neural networks. Nature, 542(7639), 115–118. https://doi.org/10.1038/nature21056
[3] He, K., Zhang, X., Ren, S., & Sun, J. (2016) Deep residual learning for image recognition. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 770–778. https://doi.org/10.1109/CVPR.2016.90
[4] Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017) Densely connected convolutional networks. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 4700–4708. https://doi.org/10.1109/CVPR.2017.243
[5] Simonyan, K., & Zisserman, A. (2015) Very deep convolutional networks for large-scale image recognition. International Conference on Learning Representations (ICLR 2015).
[6] Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017) Focal loss for dense object detection. Proceedings of the IEEE International Conference on Computer Vision (ICCV), 2980–2988. https://doi.org/10.1109/ICCV.2017.324
[7] Codella, N. C. F., Gutman, D., Celebi, M. E., et al. (2018) Skin lesion analysis toward melanoma detection: A challenge hosted by the International Skin Imaging Collaboration (ISIC). arXiv preprint arXiv:1902.03368. https://arxiv.org/abs/1902.03368
[8] Loshchilov, I., & Hutter, F. (2019) Decoupled weight decay regularization. International Conference on Learning Representations (ICLR 2019). https://arxiv.org/abs/1711.05101
[9] An optimized deep learning framework for skin cancer classification using HAM10000. (n.d.). Journal of Information Systems Engineering and Management. https://jisem-journal.com/index.php/journal/article/view/12468

## Group Contributions
6510545411	Nicha	Ruangrit
- Responsibility:
  - Performed model evaluation and results analysis
  - Report Writing
- Percentage of the total work: 32%

6510545454	Thorung  Boonkaew
- Responsibility: 
  - Conducted literature review and related research on deep learning approaches for skin cancer classification
  - Trained and fine-tuned deep learning models
  - Report Writing
- Percentage of the total work: 36%

6510545675	Phavida  Rattanamongkolkul
- Responsibility: 
  - Report Writing
  - Code Explanation
- Percentage of the total work: 32%
