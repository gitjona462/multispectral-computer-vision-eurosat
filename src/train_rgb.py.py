import os
import json
from torch.utils import data
from torch.utils.data import Dataset, dataloader
from PIL import Image
from torchvision import transforms
import torch.optim as optim
import torch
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

class EuroSATDatasetRGB(Dataset):
    """
    Dataset for the train/val/test split files produced by `split_data()`.

    Each line in the split txt is:
        <relative_path_from_project_root> <int_label>

    Example:
        EuroSAT_RGB/AnnualCrop/AnnualCrop_1.jpg 0
    
    Args:
        split_txt_file: Path to the split file (train.txt, val.txt, or test.txt)
        transform: Torchvision transforms to apply
        project_root: Project root directory (for relative paths in split file)
        dataset_root: Absolute path to dataset folder (e.g., /path/to/EuroSAT_RGB)
                     If provided, images are loaded from this path
        convert_rgb: Whether to convert images to RGB
    """

    def __init__(self, split_txt_file, transform=None, project_root=None, dataset_root=None, convert_rgb: bool = True):
        self.transform = transform
        self.convert_rgb = convert_rgb
        self.project_root = project_root or os.path.dirname(os.path.abspath(__file__))
        self.dataset_root = dataset_root  # Absolute path to dataset folder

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
            # rel_path is like "EuroSAT_RGB/AnnualCrop/xxx.jpg"
            # Extract just the class/filename part (skip the dataset folder name)
            parts = rel_path.replace("\\", "/").split("/")
            if len(parts) >= 2:
                # Skip first part (e.g., "EuroSAT_RGB") and join the rest
                img_path = os.path.join(self.dataset_root, *parts[1:])
            else:
                img_path = os.path.join(self.dataset_root, rel_path)
        else:
            # Fall back to project_root + relative path
            img_path = os.path.join(self.project_root, rel_path)

        image = Image.open(img_path)
        if self.convert_rgb:
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label

def split_data(dataset_path, task, n_train_per_class, n_val_per_class, n_test_per_class, project_root=None):
    """
    Create a stratified train/val/test split for the EuroSAT dataset.

    The split
      - is reproducible via a manual seed
      - is done per class (stratified)
      - uses file lists
      - stores relative paths starting at the dataset root
      - writes all split files into a subdirectory of the project root

    Args:
        dataset_path: Absolute path to the dataset folder (e.g., /path/to/EuroSAT_RGB)
        task: Task name for naming the splits folder (e.g., "rgb" -> "splits_rgb")
        n_train_per_class: Number of training images per class
        n_val_per_class: Number of validation images per class
        n_test_per_class: Number of test images per class
        project_root: Project root directory for storing splits (default: script directory)
    """
    # Use provided project_root or fall back to script directory
    if project_root is None:
        project_root = os.path.dirname(os.path.abspath(__file__))

    # Dataset root is now an absolute path
    dataset_root = dataset_path
    
    # Get dataset folder name for relative paths in split files (e.g., "EuroSAT_RGB")
    dataset_name = os.path.basename(dataset_root)

    # Where to store the split text files (under the project root)
    splits_dir_name = f"splits_{task}"
    splits_dir = os.path.join(project_root, splits_dir_name)
    os.makedirs(splits_dir, exist_ok=True)

    # ---- collect files per class ----
    class_names = sorted(
        d for d in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, d))
    )

    # Map each class name to an integer label [0, ..., 9]
    class_to_label = {cls_name: idx for idx, cls_name in enumerate(class_names)}

    train_entries = []
    val_entries = []
    test_entries = []

    for cls_name in class_names:
        class_dir = os.path.join(dataset_root, cls_name)

        # All image files for this class
        all_files = sorted(
            f for f in os.listdir(class_dir)
            if f.lower().endswith((".tif", ".tiff", ".jpg", ".jpeg", ".png"))
        )

        total_needed = n_train_per_class + n_val_per_class + n_test_per_class
        if len(all_files) < total_needed:
            raise ValueError(
                f"Class '{cls_name}' has only {len(all_files)} images, "
                f"but {total_needed} are required."
            )

        # ---- stratified splitting for this class using sklearn ----
        # First: pick the training images
        train_files, temp_files = train_test_split(
            all_files,
            train_size=n_train_per_class,
            random_state=SEED,
            shuffle=True,
        )

        # Then: split remaining into validation and test
        val_files, test_files = train_test_split(
            temp_files,
            train_size=n_val_per_class,
            test_size=n_test_per_class,
            random_state=SEED,
            shuffle=True,
        )

        label = class_to_label[cls_name]

        # Build relative paths using dataset folder name
        # e.g. EuroSAT_RGB/AnnualCrop/xxx.jpg
        for fname in train_files:
            rel_path = os.path.join(dataset_name, cls_name, fname)
            train_entries.append((rel_path, label))

        for fname in val_files:
            rel_path = os.path.join(dataset_name, cls_name, fname)
            val_entries.append((rel_path, label))

        for fname in test_files:
            rel_path = os.path.join(dataset_name, cls_name, fname)
            test_entries.append((rel_path, label))

    # ---- verify that splits are disjoint ----
    train_paths = {p for p, _ in train_entries}
    val_paths = {p for p, _ in val_entries}
    test_paths = {p for p, _ in test_entries}

    if not train_paths.isdisjoint(val_paths):
        raise AssertionError("Train and validation splits are not disjoint.")
    if not train_paths.isdisjoint(test_paths):
        raise AssertionError("Train and test splits are not disjoint.")
    if not val_paths.isdisjoint(test_paths):
        raise AssertionError("Validation and test splits are not disjoint.")

    # ---- write split files ----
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

    # Basic sanity check on total sizes
    print(f"Train size: {len(train_entries)} images")
    print(f"Val size:   {len(val_entries)} images")
    print(f"Test size:  {len(test_entries)} images")
    print(f"Split files written to: {splits_dir}")

    return train_file, val_file, test_file

def plot_learning_curves(history, filename, setting_name=""):
    """Plot training curves including per-class accuracy."""
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    title_suffix = f" ({setting_name})" if setting_name else ""

    # Plot Losses
    axes[0].plot(epochs, history['train_loss'], label='Train Loss')
    axes[0].plot(epochs, history['val_loss'], label='Val Loss')
    axes[0].set_title(f'Training and Validation Loss{title_suffix}')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)

    # Plot Overall Accuracy
    axes[1].plot(epochs, history['val_acc'], label='Val Accuracy', color='green', linewidth=2)
    axes[1].set_title(f'Validation Accuracy{title_suffix}')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True)

    # Plot Per-Class Accuracy/TPR
    per_class_data = np.array(history['val_acc_per_class'])  # Shape: (epochs, num_classes)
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
    """
    Save the trained model, test logits, filenames, and history
    
    Args:
        model: Trained model with best weights loaded
        test_dataset: Test dataset (used to extract filenames)
        logits: Pre-computed logits tensor from evaluate()
        labels: Pre-computed labels tensor from evaluate()
        history: Training history
        setting_name: Name of the setting (e.g., "mild", "strong")
        output_dir: Directory to save outputs
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save model weights
    model_path = os.path.join(output_dir, f"best_model_{setting_name}.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to: {model_path}")
    
    # Get filenames from test dataset
    filenames = [test_dataset.samples[i][0] for i in range(len(test_dataset))]
    
    # Save logits
    logits_path = os.path.join(output_dir, f"test_logits_{setting_name}.pt")
    torch.save(logits, logits_path)
    print(f"Test logits saved to: {logits_path}")
    
    # Save labels
    labels_path = os.path.join(output_dir, f"test_labels_{setting_name}.pt")
    torch.save(labels, labels_path)
    print(f"Test labels saved to: {labels_path}")
    
    # Save filenames
    filenames_path = os.path.join(output_dir, f"test_filenames_{setting_name}.json")
    with open(filenames_path, 'w') as f:
        json.dump(filenames, f, indent=2)
    print(f"Test filenames saved to: {filenames_path}")
    
    # Save history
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

    model.train()
    running_loss = 0.0
    datasize = 0
 
    for batch_idx, data in enumerate(trainloader):

        inputs = data[0].to(device)
        labels = data[1].to(device)
       
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        optimizer.zero_grad() # reset accumulated gradients (forget old gradients)
        loss.backward() # compute new gradients
        optimizer.step() # apply new gradients to change model parameters

        running_loss += loss.item() * inputs.shape[0] # loss * batch size
        datasize += inputs.shape[0]

    return running_loss / datasize # dataset-average loss over the whole epoch, weighted by batch size

def evaluate(model, dataloaders, criterion, device, return_per_class=False, return_logits=False):
    """
    Evaluate model on data
    
    Args:
        model: PyTorch model
        dataloaders: DataLoader for evaluation
        criterion: Loss function (can be None)
        device: Device to run on
        return_per_class: If True, also return per-class accuracy/TPR
        return_logits: If True, also return logits and labels tensors
    
    Returns:
        accuracy: Overall accuracy
        avgloss: Average loss (None if criterion is None)
        per_class_acc: Per-class accuracy/TPR (only if return_per_class=True)
        logits: Tensor of logits (only if return_logits=True)
        labels: Tensor of labels (only if return_logits=True)
    """
    model.eval()

    with torch.no_grad():
        datasize = 0
        correct_sum = 0
        loss_sum = 0.0
        
        # For per-class metrics
        class_correct = torch.zeros(NUM_CLASSES)
        class_total = torch.zeros(NUM_CLASSES)
        
        # For collecting logits and labels
        all_logits = [] if return_logits else None
        all_labels = [] if return_logits else None

        for _, data in enumerate(dataloaders):
            inputs = data[0].to(device)
            labels = data[1].to(device)
            outputs = model(inputs)  # shape (batch_size, num_classes)

            b = inputs.shape[0]  # batch size
            
            # Collect logits and labels if requested
            if return_logits:
                all_logits.append(outputs.cpu())
                all_labels.append(labels.cpu())

            # loss
            if criterion is not None:
                curloss = criterion(outputs, labels)
                loss_sum += curloss.item() * b

            # accuracy
            preds = outputs.argmax(dim=1)
            correct_sum += (preds == labels).sum().item()
            datasize += b
            
            # Per-class accuracy
            for i in range(NUM_CLASSES):
                mask = (labels == i)
                class_total[i] += mask.sum().item()
                class_correct[i] += ((preds == labels) & mask).sum().item()

        accuracy = correct_sum / datasize if datasize > 0 else 0.0
        avgloss = None if criterion is None else (loss_sum / datasize if datasize > 0 else 0.0)
        
        # Per-class accuracy (TPR for each class)
        per_class_acc = (class_correct / class_total.clamp(min=1)).numpy()
        
        # Concatenate logits and labels if collected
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

    best_measure = 0
    best_epoch = -1
    bestweights = None

    # History dictionary to store curves (including per-class accuracy)
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': [],
        'val_acc_per_class': []  # List of arrays, one per epoch
    }

    for epoch in range(num_epochs):
        print('Epoch {}/{}'.format(epoch, num_epochs - 1))
        print('-' * 10)

        train_loss = train_epoch(model, dataloader_cvtrain, criterion, device, optimizer)
        if scheduler is not None:
            scheduler.step()  # Learning rate scheduling
        
        # Get per-class accuracy
        val_acc, val_loss, per_class_acc = evaluate(model, dataloader_cvtest, criterion, device, return_per_class=True)

        # Store history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_acc_per_class'].append(per_class_acc)

        print(f'Train Loss: {train_loss:.4f} Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f}')
        
        # Print per-class accuracy
        print('Per-class accuracy (TPR):')
        for i, cls_name in enumerate(CLASS_NAMES):
            print(f'  {cls_name}: {per_class_acc[i]:.4f}')

        if val_acc > best_measure:
            # Snapshot weights (state_dict() tensors would otherwise keep updating during training)
            bestweights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_measure = val_acc
            best_epoch = epoch
            print('current best', val_acc, ' at epoch ', best_epoch)

    return best_epoch, best_measure, bestweights, history

def run_finetuning(dataloaders, datasets, maxnumepochs, device, model, setting_name="default", output_dir="outputs"):
    """
    Fine-tune the model and save results.
    
    Args:
        dataloaders: Dictionary of dataloaders
        datasets: Dictionary of datasets (needed for sequential test access)
        maxnumepochs: Number of epochs
        device: Device to train on
        model: Pre-trained model
        setting_name: Name for this training setting (e.g., "mild", "strong")
        output_dir: Directory to save outputs
    """
    # Change the number of output classes
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, NUM_CLASSES)

    # Move model to device
    model = model.to(device)

    # Loss function
    loss = torch.nn.CrossEntropyLoss(weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean')

    lrate = 0.01
    best_hyperparameter = lrate
    weights_chosen = None
    bestmeasure = None

    print(f'\n\n\n################### NEW RUN: {setting_name} ###################')
    print('############################################')
    print('############################################')

    # Optimizer
    optimizer = optim.SGD(model.parameters(), lr=lrate, momentum=0.9)

    # Learning rate scheduler: gradually reduces lrate following cosine curve
    scheduler = CosineAnnealingLR(optimizer, T_max=maxnumepochs)

    # Train on train and eval on val data
    best_epoch, best_perfmeasure, bestweights, history = train_modelcv(
        dataloader_cvtrain=dataloaders['train'],
        dataloader_cvtest=dataloaders['val'],
        model=model, criterion=loss,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=maxnumepochs,
        device=device
    )

    weights_chosen = bestweights
    bestmeasure = best_perfmeasure

    # Load best weights
    model.load_state_dict(weights_chosen)

    # Evaluate on test set (overall and per-class) and get logits in one pass
    test_acc, _, test_per_class_acc, logits, labels = evaluate(
        model=model, dataloaders=dataloaders['test'], 
        criterion=None, device=device, return_per_class=True, return_logits=True
    )

    print(f'\n========== FINAL RESULTS ({setting_name}) ==========')
    print(f'Best epoch: {best_epoch}')
    print(f'Best validation accuracy: {bestmeasure:.4f}')
    print(f'Test accuracy: {test_acc:.4f}')
    print('\nPer-class Test Accuracy (TPR):')
    for i, cls_name in enumerate(CLASS_NAMES):
        print(f'  {cls_name}: {test_per_class_acc[i]:.4f}')

    # Save model, logits, filenames (using pre-computed logits from evaluate)
    logits, labels, filenames = save_model_and_predictions(
        model, datasets['test'], logits, labels, history, setting_name, output_dir
    )

    # Plot learning curves
    plot_filename = os.path.join(output_dir, f"learning_curves_{setting_name}.png")
    plot_learning_curves(history, plot_filename, setting_name)

    return model, history, logits, labels, filenames, test_per_class_acc

def run(augmentation_setting="strong"):
    """
    Main training function.
    
    Args:
        augmentation_setting: "mild" or "strong" data augmentation
    """
    ##### SEE CONFIGURATION AT THE START OF THIS FILE #####
    ##### PATHS ARE LOADED FROM PATHS.json #####

    # Set seeds for full reproducibility
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    
    # CUDA determinism settings
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Load paths from PATHS.json configuration
    paths = load_paths()
    project_root = paths["project_root"]
    rgb_dataset_path = paths["RGB_dataset"]
    
    print(f"Project root: {project_root}")
    print(f"RGB dataset path: {rgb_dataset_path}")
    
    # Output directory (relative to project root)
    output_dir = os.path.join(project_root, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    # Split data into train, test and val using absolute dataset path
    train_file_RGB, val_file_RGB, test_file_RGB = split_data(
        rgb_dataset_path, "rgb", n_train_per_class, n_val_per_class, n_test_per_class,
        project_root=project_root
    )

    # Parameters
    batchsize = 40
    maxnumepochs = 13

    # Device
    device = torch.device("cuda")
    print(f"Using device: {device}")

    # ConvNeXt preprocessing from the official torchvision weights
    convnext_weights = ConvNeXt_Base_Weights.DEFAULT
    convnext_val_transform = convnext_weights.transforms()
    convnext_mean = [0.485, 0.456, 0.406]
    convnext_std = [0.229, 0.224, 0.225]

    # Pre-trained model from pytorch
    model = convnext_base(weights=convnext_weights)

    # Data augmentation transforms
    train_transform_mild = transforms.Compose([
        transforms.RandomResizedCrop(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=convnext_mean, std=convnext_std),
    ])

    train_transform_strong = transforms.Compose([
        transforms.RandomResizedCrop(
            224,
            scale=(0.7, 1.0),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(mean=convnext_mean, std=convnext_std),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), ratio=(0.3, 3.3), value="random"),
    ])

    train_transform = train_transform_mild if augmentation_setting == "mild" else train_transform_strong

    # Define data transform + augmentation
    data_transforms = {
        'train': train_transform,
        'val': convnext_val_transform,
        'test': convnext_val_transform,
    }

    # Create datasets with project_root and dataset_root for proper path resolution
    ds = {
        'train': EuroSATDatasetRGB(train_file_RGB, transform=data_transforms["train"],
                                    project_root=project_root, dataset_root=rgb_dataset_path),
        'val': EuroSATDatasetRGB(val_file_RGB, data_transforms["val"],
                                  project_root=project_root, dataset_root=rgb_dataset_path),
        'test': EuroSATDatasetRGB(test_file_RGB, data_transforms["test"],
                                   project_root=project_root, dataset_root=rgb_dataset_path)
    }

    # Create a generator for reproducible shuffling
    train_generator = torch.Generator().manual_seed(SEED)
    
    # Create dataloaders
    # Note: val/test use shuffle=False for deterministic evaluation order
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
    model, history, logits, labels, filenames, test_per_class_acc = run_finetuning(
        dataloaders=dataloaders,
        datasets=ds,
        maxnumepochs=maxnumepochs,
        device=device,
        model=model,
        setting_name=augmentation_setting,
        output_dir=output_dir
    )

    print(f"\n========== Training Complete ({augmentation_setting}) ==========")
    print(f"Outputs saved to: {output_dir}")
    
    return model, history, logits, labels, filenames

def run_both_settings():
    """Run training with both mild and strong augmentation for comparison."""
    print("=" * 60)
    print("Running with MILD augmentation")
    print("=" * 60)
    run(augmentation_setting="mild")
    
    print("\n" + "=" * 60)
    print("Running with STRONG augmentation")
    print("=" * 60)
    run(augmentation_setting="strong")

if __name__ == '__main__':
    # Run with single setting (change to run_both_settings() to compare)
    # run(augmentation_setting="strong")
    run_both_settings()