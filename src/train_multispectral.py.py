"""
Task 3: Multispectral Classification with Late Fusion

This script trains a late fusion model on EuroSAT multispectral data using:
- RGB bands (B04, B03, B02) - indices [3, 2, 1]
- SWIR bands (B10, B11, B12) - indices [10, 11, 12]

The late fusion architecture:
1. Processes RGB channels through a pretrained ConvNeXt backbone
2. Processes SWIR channels through a second pretrained ConvNeXt backbone
3. Concatenates features from both backbones
4. Applies a final linear classifier

Usage:
    python coding_task_ms.py
"""

import os
import json
from types import MethodType
from torch.utils.data import Dataset
from skimage.io import imread
from torchvision import transforms
import torch.optim as optim
import torch
import torch.nn as nn
from torchvision.models import convnext_base, ConvNeXt_Base_Weights
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
from torch.optim.lr_scheduler import CosineAnnealingLR

# ---- configuration ----
SEED = 3787750
n_train_per_class = 1300
n_val_per_class = 350
n_test_per_class = 350

# Band indices for RGB + SWIR (0-indexed)
# RGB: B04 (Red), B03 (Green), B02 (Blue) -> indices 3, 2, 1
# SWIR: B10, B11, B12 -> indices 10, 11, 12
RGB_INDICES = [3, 2, 1]
SWIR_INDICES = [10, 11, 12]
BAND_INDICES = RGB_INDICES + SWIR_INDICES  # [3, 2, 1, 10, 11, 12]

# Class names for EuroSAT (alphabetically sorted as loaded)
CLASS_NAMES = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
               'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']
NUM_CLASSES = 10
# -----------------------


def load_paths():
    """
    Load paths from PATHS.json configuration file.
    
    The supervisor only needs to edit PATHS.json to set:
    - project_root_path: Root directory of the project
    - RGB_dataset_path: Absolute path to EuroSAT_RGB dataset folder
    - MS_dataset_path: Absolute path to EuroSAT_MS dataset folder
    
    Returns:
        dict with keys: project_root, RGB_dataset, MS_dataset
    """
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PATHS.json")
    with open(config_path, 'r') as f:
        paths = json.load(f)
    
    # Use config paths if provided, otherwise fall back to script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = paths.get("project_root_path") or script_dir
    if not project_root:
        project_root = script_dir
    
    rgb_dataset = paths.get("RGB_dataset_path") or os.path.join(project_root, "EuroSAT_RGB")
    if not rgb_dataset:
        rgb_dataset = os.path.join(project_root, "EuroSAT_RGB")
        
    ms_dataset = paths.get("MS_dataset_path") or os.path.join(project_root, "EuroSAT_MS")
    if not ms_dataset:
        ms_dataset = os.path.join(project_root, "EuroSAT_MS")
    
    return {
        "project_root": project_root,
        "RGB_dataset": rgb_dataset,
        "MS_dataset": ms_dataset
    }

class EuroSATDatasetMS(Dataset):
    """
    Dataset for multispectral EuroSAT TIF files.

    Reads 13-band TIF files using skimage and selects specified bands.
    Normalizes from [0, 65535] to [0, 1].

    Each line in the split txt is:
        <relative_path_from_project_root> <int_label>

    Example:
        EuroSAT_MS/AnnualCrop/AnnualCrop_1.tif 0
    
    Args:
        split_txt_file: Path to the split file (train.txt, val.txt, or test.txt)
        band_indices: List of band indices to select (0-indexed)
        transform: Torchvision transforms to apply (operates on tensor)
        project_root: Project root directory (for relative paths in split file)
        dataset_root: Absolute path to dataset folder (e.g., /path/to/EuroSAT_MS)
    """

    def __init__(self, split_txt_file, band_indices=None, transform=None, 
                 project_root=None, dataset_root=None):
        self.band_indices = band_indices if band_indices is not None else BAND_INDICES
        self.transform = transform
        self.project_root = project_root or os.path.dirname(os.path.abspath(__file__))
        self.dataset_root = dataset_root

        self.samples = []
        with open(split_txt_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                rel_path, label_str = parts[0], parts[1]
                self.samples.append((rel_path, int(label_str)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rel_path, label = self.samples[idx]
        
        # If dataset_root is provided, use it to construct the image path
        if self.dataset_root:
            # rel_path is like "EuroSAT_MS/AnnualCrop/xxx.tif"
            # Extract just the class/filename part (skip the dataset folder name)
            parts = rel_path.replace("\\", "/").split("/")
            if len(parts) >= 2:
                # Skip first part (e.g., "EuroSAT_MS") and join the rest
                img_path = os.path.join(self.dataset_root, *parts[1:])
            else:
                img_path = os.path.join(self.dataset_root, rel_path)
        else:
            # Fall back to project_root + relative path
            img_path = os.path.join(self.project_root, rel_path)

        # Read TIF file using skimage (works with 13-band Sentinel-2 data)
        img = imread(img_path)  # Shape: (64, 64, 13) for EuroSAT
        
        # Select specified bands
        img = img[:, :, self.band_indices]  # Shape: (64, 64, 6)
        
        # Normalize from [0, 65535] to [0, 1]
        img = img.astype(np.float32) / 65535.0
        
        # Convert to PyTorch tensor with shape (C, H, W)
        img = torch.from_numpy(img).permute(2, 0, 1)  # Shape: (6, 64, 64)

        if self.transform:
            img = self.transform(img)

        return img, label

def _feature_forward(self, x):
    """
    Monkey-patched forward method for ConvNeXt backbone.
    Stops computing at the adaptive pooling layer (before classifier).
    
    This replaces the original forward() method of convnext_base.
    
    Args:
        x: Input tensor of shape (batch, 3, H, W)
        
    Returns:
        Features of shape (batch, feature_dim)
    """
    x = self.features(x)
    x = self.avgpool(x)
    return x.flatten(1)


class MultispectralNet(nn.Module):
    """
    Late Fusion Network for 6-channel multispectral images
    
    Uses monkey-patching to modify the forward() method of pretrained ConvNeXt
    backbones so that they stop computing at the adaptive pooling layer.
    
    Architecture:
    1. Split input into 2 groups of 3 channels (RGB and SWIR)
    2. Extract features from each group using pretrained ConvNeXt backbones
       (with monkey-patched forward that stops at adaptive pooling)
    3. Concatenate features
    4. Apply final linear classifier
    
    Args:
        num_classes: Number of output classes
        use_two_backbones: If True, use separate backbones for RGB and SWIR.
                          If False, share one backbone for both groups.
        pretrained: Whether to use pretrained ImageNet weights
    """
    
    def __init__(self, num_classes=10, use_two_backbones=True, pretrained=True):
        super().__init__()
        
        self.use_two_backbones = use_two_backbones
        
        # Load pretrained weights
        weights = ConvNeXt_Base_Weights.DEFAULT if pretrained else None
        
        # First backbone (for RGB channels)
        self.backbone_rgb = convnext_base(weights=weights)
        
        # Get feature dimension from ConvNeXt-Base (1024) before monkey-patching
        self.feature_dim = self.backbone_rgb.classifier[-1].in_features
        
        # Monkey-patch the forward method to stop at adaptive pooling
        # "ugly like mpox blisters, but works" - as mentioned in the task
        self.backbone_rgb.forward = MethodType(_feature_forward, self.backbone_rgb)
        
        if use_two_backbones:
            # Second backbone (for SWIR channels)
            self.backbone_swir = convnext_base(weights=weights)
            # Monkey-patch the second backbone too
            self.backbone_swir.forward = MethodType(_feature_forward, self.backbone_swir)
        else:
            self.backbone_swir = None  # Will reuse backbone_rgb
        
        # Final classifier after fusion
        # Concatenation: 2 * feature_dim
        fused_dim = 2 * self.feature_dim
        self.classifier = nn.Linear(fused_dim, num_classes)
    
    def forward(self, x):
        """
        Forward pass with late fusion.
        
        Args:
            x: Input tensor of shape (batch, 6, H, W)
               Channels 0-2: RGB (B04, B03, B02)
               Channels 3-5: SWIR (B10, B11, B12)
               
        Returns:
            Logits of shape (batch, num_classes)
        """
        # Split into two groups of 3 channels
        x_rgb = x[:, 0:3, :, :]   # RGB channels
        x_swir = x[:, 3:6, :, :]  # SWIR channels
        
        # Extract features using monkey-patched forward (stops at adaptive pooling)
        feat_rgb = self.backbone_rgb(x_rgb)
        
        # Extract features from SWIR
        if self.use_two_backbones:
            feat_swir = self.backbone_swir(x_swir)
        else:
            # Share backbone weights
            feat_swir = self.backbone_rgb(x_swir)
        
        # Late fusion: concatenate features
        fused = torch.cat([feat_rgb, feat_swir], dim=1)  # Shape: (batch, 2*feature_dim)
        
        # Final classification
        logits = self.classifier(fused)
        
        return logits

def split_data(dataset_path, task, n_train_per_class, n_val_per_class, n_test_per_class, project_root=None):
    """
    Create a stratified train/val/test split for the EuroSAT dataset.
    
    Same as RGB version but works with TIF files.
    """
    if project_root is None:
        project_root = os.path.dirname(os.path.abspath(__file__))

    dataset_root = dataset_path
    dataset_name = os.path.basename(dataset_root)

    splits_dir_name = f"splits_{task}"
    splits_dir = os.path.join(project_root, splits_dir_name)
    os.makedirs(splits_dir, exist_ok=True)

    class_names = sorted(
        d for d in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, d))
    )

    class_to_label = {cls_name: idx for idx, cls_name in enumerate(class_names)}

    train_entries = []
    val_entries = []
    test_entries = []

    for cls_name in class_names:
        class_dir = os.path.join(dataset_root, cls_name)

        all_files = sorted(
            f for f in os.listdir(class_dir)
            if f.lower().endswith((".tif", ".tiff")) and not f.startswith("._") and not f.startswith(".")
        )

        total_needed = n_train_per_class + n_val_per_class + n_test_per_class
        if len(all_files) < total_needed:
            raise ValueError(
                f"Class '{cls_name}' has only {len(all_files)} images, "
                f"but {total_needed} are required."
            )

        train_files, temp_files = train_test_split(
            all_files,
            train_size=n_train_per_class,
            random_state=SEED,
            shuffle=True,
        )

        val_files, test_files = train_test_split(
            temp_files,
            train_size=n_val_per_class,
            test_size=n_test_per_class,
            random_state=SEED,
            shuffle=True,
        )

        label = class_to_label[cls_name]

        for fname in train_files:
            rel_path = os.path.join(dataset_name, cls_name, fname)
            train_entries.append((rel_path, label))

        for fname in val_files:
            rel_path = os.path.join(dataset_name, cls_name, fname)
            val_entries.append((rel_path, label))

        for fname in test_files:
            rel_path = os.path.join(dataset_name, cls_name, fname)
            test_entries.append((rel_path, label))

    # Verify disjoint splits
    train_paths = {p for p, _ in train_entries}
    val_paths = {p for p, _ in val_entries}
    test_paths = {p for p, _ in test_entries}

    if not train_paths.isdisjoint(val_paths):
        raise AssertionError("Train and validation splits are not disjoint.")
    if not train_paths.isdisjoint(test_paths):
        raise AssertionError("Train and test splits are not disjoint.")
    if not val_paths.isdisjoint(test_paths):
        raise AssertionError("Validation and test splits are not disjoint.")

    train_file = os.path.join(splits_dir, "train.txt")
    val_file = os.path.join(splits_dir, "val.txt")
    test_file = os.path.join(splits_dir, "test.txt")

    def _write_split(path, entries):
        with open(path, "w") as f:
            for rel_path, label in entries:
                f.write(f"{rel_path} {label}\n")

    _write_split(train_file, train_entries)
    _write_split(val_file, val_entries)
    _write_split(test_file, test_entries)

    print(f"Train size: {len(train_entries)} images")
    print(f"Val size:   {len(val_entries)} images")
    print(f"Test size:  {len(test_entries)} images")
    print(f"Split files written to: {splits_dir}")

    return train_file, val_file, test_file

def plot_learning_curves(history, filename, setting_name=""):
    """Plot training curves including per-class accuracy"""
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    title_suffix = f" ({setting_name})" if setting_name else ""

    axes[0].plot(epochs, history['train_loss'], label='Train Loss')
    axes[0].plot(epochs, history['val_loss'], label='Val Loss')
    axes[0].set_title(f'Training and Validation Loss{title_suffix}')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history['val_acc'], label='Val Accuracy', color='green', linewidth=2)
    axes[1].set_title(f'Validation Accuracy{title_suffix}')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True)

    per_class_data = np.array(history['val_acc_per_class'])
    colors = plt.cm.tab10(np.linspace(0, 1, NUM_CLASSES))
    for i, cls_name in enumerate(CLASS_NAMES):
        axes[2].plot(epochs, per_class_data[:, i], label=cls_name, color=colors[i])
    axes[2].set_title(f'Per-Class Accuracy/TPR{title_suffix}')
    axes[2].set_xlabel('Epochs')
    axes[2].set_ylabel('Accuracy (TPR)')
    axes[2].legend(loc='lower right', fontsize='small')
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Learning curves saved to: {filename}")

def save_model_and_predictions(model, test_dataset, logits, labels, history, setting_name, output_dir):
    """Save the trained model, test logits, filenames, and history."""
    os.makedirs(output_dir, exist_ok=True)
    
    model_path = os.path.join(output_dir, f"best_model_{setting_name}.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to: {model_path}")
    
    filenames = [test_dataset.samples[i][0] for i in range(len(test_dataset))]
    
    logits_path = os.path.join(output_dir, f"test_logits_{setting_name}.pt")
    torch.save(logits, logits_path)
    print(f"Test logits saved to: {logits_path}")
    
    labels_path = os.path.join(output_dir, f"test_labels_{setting_name}.pt")
    torch.save(labels, labels_path)
    print(f"Test labels saved to: {labels_path}")
    
    filenames_path = os.path.join(output_dir, f"test_filenames_{setting_name}.json")
    with open(filenames_path, 'w') as f:
        json.dump(filenames, f, indent=2)
    print(f"Test filenames saved to: {filenames_path}")
    
    history_to_save = {
        'train_loss': history['train_loss'],
        'val_loss': history['val_loss'],
        'val_acc': history['val_acc'],
        'val_acc_per_class': [arr.tolist() for arr in history['val_acc_per_class']]
    }
    history_path = os.path.join(output_dir, f"training_history_{setting_name}.json")
    with open(history_path, 'w') as f:
        json.dump(history_to_save, f, indent=2)
    print(f"Training history saved to: {history_path}")
    
    return logits, labels, filenames

def train_epoch(model, trainloader, criterion, device, optimizer):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    datasize = 0
 
    for batch_idx, data in enumerate(trainloader):
        inputs = data[0].to(device)
        labels = data[1].to(device)
       
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Prevent gradient explosion
        optimizer.step()

        running_loss += loss.item() * inputs.shape[0]
        datasize += inputs.shape[0]

    return running_loss / datasize

def evaluate(model, dataloaders, criterion, device, return_per_class=False, return_logits=False):
    """Evaluate model on data"""
    model.eval()

    with torch.no_grad():
        datasize = 0
        correct_sum = 0
        loss_sum = 0.0
        
        class_correct = torch.zeros(NUM_CLASSES)
        class_total = torch.zeros(NUM_CLASSES)
        
        all_logits = [] if return_logits else None
        all_labels = [] if return_logits else None

        for _, data in enumerate(dataloaders):
            inputs = data[0].to(device)
            labels = data[1].to(device)
            outputs = model(inputs)

            b = inputs.shape[0]
            
            if return_logits:
                all_logits.append(outputs.cpu())
                all_labels.append(labels.cpu())

            if criterion is not None:
                curloss = criterion(outputs, labels)
                loss_sum += curloss.item() * b

            preds = outputs.argmax(dim=1)
            correct_sum += (preds == labels).sum().item()
            datasize += b
            
            for i in range(NUM_CLASSES):
                mask = (labels == i)
                class_total[i] += mask.sum().item()
                class_correct[i] += ((preds == labels) & mask).sum().item()

        accuracy = correct_sum / datasize if datasize > 0 else 0.0
        avgloss = None if criterion is None else (loss_sum / datasize if datasize > 0 else 0.0)
        
        per_class_acc = (class_correct / class_total.clamp(min=1)).numpy()
        
        if return_logits:
            all_logits = torch.cat(all_logits, dim=0)
            all_labels = torch.cat(all_labels, dim=0)

    if return_per_class and return_logits:
        return accuracy, avgloss, per_class_acc, all_logits, all_labels
    elif return_per_class:
        return accuracy, avgloss, per_class_acc
    elif return_logits:
        return accuracy, avgloss, all_logits, all_labels
    return accuracy, avgloss

def train_modelcv(dataloader_cvtrain, dataloader_cvtest, model, criterion, optimizer, scheduler, num_epochs, device):
    """Train model with cross-validation style monitoring"""
    best_measure = 0
    best_epoch = -1
    bestweights = None

    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': [],
        'val_acc_per_class': []
    }

    for epoch in range(num_epochs):
        print('Epoch {}/{}'.format(epoch, num_epochs - 1))
        print('-' * 10)

        train_loss = train_epoch(model, dataloader_cvtrain, criterion, device, optimizer)
        if scheduler is not None:
            scheduler.step()
        
        val_acc, val_loss, per_class_acc = evaluate(model, dataloader_cvtest, criterion, device, return_per_class=True)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_acc_per_class'].append(per_class_acc)

        print(f'Train Loss: {train_loss:.4f} Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f}')
        
        print('Per-class accuracy (TPR):')
        for i, cls_name in enumerate(CLASS_NAMES):
            print(f'  {cls_name}: {per_class_acc[i]:.4f}')

        if val_acc > best_measure:
            bestweights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_measure = val_acc
            best_epoch = epoch
            print('current best', val_acc, ' at epoch ', best_epoch)

    return best_epoch, best_measure, bestweights, history

def run_finetuning_ms(dataloaders, datasets, maxnumepochs, device, model, setting_name="default", output_dir="outputs_MS"):
    """
    Fine-tune the MultispectralNet model and save results
    """
    # Move model to device
    model = model.to(device)

    # Loss function
    loss = torch.nn.CrossEntropyLoss()

    lrate = 0.0001  # Lower LR for fine-tuning pretrained models

    print(f'\n\n\n################### NEW RUN (MS): {setting_name} ###################')
    print('############################################')
    print('############################################')

    # Optimizer - optimize all parameters
    optimizer = optim.SGD(model.parameters(), lr=lrate, momentum=0.9)

    # Learning rate scheduler
    scheduler = CosineAnnealingLR(optimizer, T_max=maxnumepochs)

    # Train
    best_epoch, best_perfmeasure, bestweights, history = train_modelcv(
        dataloader_cvtrain=dataloaders['train'],
        dataloader_cvtest=dataloaders['val'],
        model=model, criterion=loss,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=maxnumepochs,
        device=device
    )

    # Load best weights
    model.load_state_dict(bestweights)

    # Evaluate on test set
    test_acc, _, test_per_class_acc, logits, labels = evaluate(
        model=model, dataloaders=dataloaders['test'], 
        criterion=None, device=device, return_per_class=True, return_logits=True
    )

    print(f'\n========== FINAL RESULTS (MS - {setting_name}) ==========')
    print(f'Best epoch: {best_epoch}')
    print(f'Best validation accuracy: {best_perfmeasure:.4f}')
    print(f'Test accuracy: {test_acc:.4f}')
    print('\nPer-class Test Accuracy (TPR):')
    for i, cls_name in enumerate(CLASS_NAMES):
        print(f'  {cls_name}: {test_per_class_acc[i]:.4f}')

    # Save outputs
    logits, labels, filenames = save_model_and_predictions(
        model, datasets['test'], logits, labels, history, setting_name, output_dir
    )

    # Plot learning curves
    plot_filename = os.path.join(output_dir, f"learning_curves_{setting_name}.png")
    plot_learning_curves(history, plot_filename, setting_name)

    return model, history, logits, labels, filenames, test_per_class_acc

class MSTransform:
    """
    Transform for multispectral data
    
    Since we work with 6-channel tensors (not PIL images), we need custom transforms.
    Uses mild augmentation (horizontal/vertical flips) which is stable for fine-tuning.
    """
    def __init__(self, resize_size=224, is_training=False):
        self.resize_size = resize_size
        self.is_training = is_training
        
        # ImageNet stats for normalization (applied to each 3-channel group)
        self.mean_rgb = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std_rgb = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        # Use same stats for SWIR (pretrained model expects similar range)
        self.mean_swir = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std_swir = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        
    def __call__(self, img):
        """
        Args:
            img: Tensor of shape (6, H, W) with values in [0, 1]
        
        Returns:
            Transformed tensor of shape (6, resize_size, resize_size)
        """
        # Resize
        img = torch.nn.functional.interpolate(
            img.unsqueeze(0), 
            size=(self.resize_size, self.resize_size), 
            mode='bilinear', 
            align_corners=False
        ).squeeze(0)
        
        if self.is_training:
            # Random horizontal flip
            if torch.rand(1).item() > 0.5:
                img = torch.flip(img, dims=[2])
            
            # Random vertical flip (good for satellite imagery)
            if torch.rand(1).item() > 0.5:
                img = torch.flip(img, dims=[1])
            
        
        # Split and normalize each 3-channel group
        rgb = img[0:3]
        swir = img[3:6]
        
        rgb = (rgb - self.mean_rgb) / self.std_rgb
        swir = (swir - self.mean_swir) / self.std_swir
        
        # Recombine
        img = torch.cat([rgb, swir], dim=0)
        
        return img

def run(augmentation_setting="mild"):
    """
    Main training function for multispectral classification.
    
    Args:
        augmentation_setting: Name for output files (default: "mild")
    """
    # Set seeds for reproducibility
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Load paths
    paths = load_paths()
    project_root = paths["project_root"]
    ms_dataset_path = paths["MS_dataset"]
    
    print(f"Project root: {project_root}")
    print(f"MS dataset path: {ms_dataset_path}")
    print(f"Using bands: RGB={RGB_INDICES}, SWIR={SWIR_INDICES}")
    
    # Output directory
    output_dir = os.path.join(project_root, "outputs_MS")
    os.makedirs(output_dir, exist_ok=True)

    # Split data
    train_file_MS, val_file_MS, test_file_MS = split_data(
        ms_dataset_path, "ms", n_train_per_class, n_val_per_class, n_test_per_class,
        project_root=project_root
    )

    # Parameters
    batchsize = 12
    maxnumepochs = 13

    # Device
    device = torch.device("cuda")
    print(f"Using device: {device}")

    # Create MultispectralNet with late fusion
    print("\nCreating MultispectralNet with late fusion (2 backbones)...")
    model = MultispectralNet(num_classes=NUM_CLASSES, use_two_backbones=True, pretrained=True)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Create transforms (mild augmentation: horizontal/vertical flips)
    train_transform = MSTransform(resize_size=224, is_training=True)
    val_transform = MSTransform(resize_size=224, is_training=False)

    # Create datasets
    ds = {
        'train': EuroSATDatasetMS(train_file_MS, band_indices=BAND_INDICES, transform=train_transform,
                                   project_root=project_root, dataset_root=ms_dataset_path),
        'val': EuroSATDatasetMS(val_file_MS, band_indices=BAND_INDICES, transform=val_transform,
                                 project_root=project_root, dataset_root=ms_dataset_path),
        'test': EuroSATDatasetMS(test_file_MS, band_indices=BAND_INDICES, transform=val_transform,
                                  project_root=project_root, dataset_root=ms_dataset_path)
    }

    # Create dataloaders
    train_generator = torch.Generator().manual_seed(SEED)
    
    dataloaders = {
        'train': torch.utils.data.DataLoader(
            ds['train'], batch_size=batchsize, shuffle=False, 
            sampler=torch.utils.data.RandomSampler(ds['train'], generator=train_generator)
        ),
        'val': torch.utils.data.DataLoader(
            ds['val'], batch_size=batchsize, shuffle=False
        ),
        'test': torch.utils.data.DataLoader(
            ds['test'], batch_size=batchsize, shuffle=False
        )
    }

    # Run training
    model, history, logits, labels, filenames, test_per_class_acc = run_finetuning_ms(
        dataloaders=dataloaders,
        datasets=ds,
        maxnumepochs=maxnumepochs,
        device=device,
        model=model,
        setting_name=augmentation_setting,
        output_dir=output_dir
    )

    print(f"\n========== Training Complete (MS - {augmentation_setting}) ==========")
    print(f"Outputs saved to: {output_dir}")
    
    return model, history, logits, labels, filenames


if __name__ == '__main__':
    # Run with mild augmentation (stable for fine-tuning pretrained models)
    run(augmentation_setting="mild")