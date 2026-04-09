"""
Reproduction routine for EuroSAT Multispectral (Task 3) classification.

This script:
1. Loads the saved best MultispectralNet model
2. Computes logits on test data
3. Compares against saved logits to verify reproducibility
4. Reports per-class accuracy/TPR on the test set
5. Finds top-5 and bottom-5 scoring images for 3 selected classes

Usage:
    python reproduce_ms.py [--model_path PATH]
"""

import os
import json
import argparse
import torch
import numpy as np

# Import from multispectral training script
from coding_task_ms import (
    EuroSATDatasetMS, MultispectralNet, MSTransform,
    CLASS_NAMES, NUM_CLASSES, SEED, BAND_INDICES, load_paths
)


def load_model(model_path, device, num_classes=NUM_CLASSES):
    """Load the trained MultispectralNet model from checkpoint."""
    # Initialize model architecture
    model = MultispectralNet(num_classes=num_classes, use_two_backbones=True, pretrained=False)
    
    # Load weights
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from: {model_path}")
    return model


def compute_test_logits(model, test_dataset, device, batch_size=32):
    """Compute logits for all test samples."""
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )
    
    all_logits = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            all_logits.append(outputs.cpu())
            all_labels.append(labels)
    
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    
    return logits, labels


def compare_logits(new_logits, saved_logits, tolerance=1e-4):
    """Compare newly computed logits against saved logits."""
    if new_logits.shape != saved_logits.shape:
        print(f"ERROR: Shape mismatch! New: {new_logits.shape}, Saved: {saved_logits.shape}")
        return False
    
    diff = torch.abs(new_logits - saved_logits)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    
    print(f"\n========== Logits Comparison ==========")
    print(f"Max difference: {max_diff:.6f}")
    print(f"Mean difference: {mean_diff:.6f}")
    print(f"Tolerance: {tolerance}")
    
    if max_diff < tolerance:
        print("PASSED: Logits are reproducible within tolerance!")
        return True
    else:
        print("FAILED: Logits differ beyond tolerance.")
        return False


def compute_per_class_accuracy(logits, labels):
    """Compute per-class accuracy/TPR."""
    preds = logits.argmax(dim=1)
    
    class_correct = torch.zeros(NUM_CLASSES)
    class_total = torch.zeros(NUM_CLASSES)
    
    for i in range(NUM_CLASSES):
        mask = (labels == i)
        class_total[i] = mask.sum().item()
        class_correct[i] = ((preds == labels) & mask).sum().item()
    
    per_class_acc = (class_correct / class_total.clamp(min=1)).numpy()
    overall_acc = (preds == labels).float().mean().item()
    
    return overall_acc, per_class_acc


def find_top_bottom_images(logits, labels, filenames, target_class, k=5):
    """
    Find top-k and bottom-k scoring images for a specific class.
    
    Args:
        logits: Tensor of shape (N, num_classes)
        labels: Tensor of shape (N,)
        filenames: List of filenames
        target_class: Class index to analyze
        k: Number of top/bottom images
    
    Returns:
        top_k: List of (filename, score, true_label) for top-k
        bottom_k: List of (filename, score, true_label) for bottom-k
    """
    # Get scores for target class
    class_scores = logits[:, target_class]
    
    # Sort by score
    sorted_indices = torch.argsort(class_scores, descending=True)
    
    # Top-k (highest scores for this class)
    top_indices = sorted_indices[:k]
    top_k = [
        (filenames[idx], class_scores[idx].item(), labels[idx].item())
        for idx in top_indices
    ]
    
    # Bottom-k (lowest scores for this class)
    bottom_indices = sorted_indices[-k:]
    bottom_k = [
        (filenames[idx], class_scores[idx].item(), labels[idx].item())
        for idx in bottom_indices
    ]
    
    return top_k, bottom_k


def save_ranking_results(ranking_results, output_path):
    """Save ranking results to a JSON file."""
    with open(output_path, 'w') as f:
        json.dump(ranking_results, f, indent=2)
    print(f"Ranking results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Reproduce multispectral test results")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to model checkpoint (optional)")
    parser.add_argument("--output_dir", type=str, default="outputs_MS",
                        help="Output directory (relative to project root)")
    args = parser.parse_args()
    
    # Use mild augmentation setting (only setting used)
    setting = "mild"
    
    # Set seed for reproducibility
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    
    # Load paths from PATHS.json configuration
    paths = load_paths()
    project_root = paths["project_root"]
    ms_dataset_path = paths["MS_dataset"]
    
    print(f"Project root: {project_root}")
    print(f"MS dataset path: {ms_dataset_path}")
    print(f"Using bands: {BAND_INDICES}")
    
    # Output directory (relative to project root)
    output_dir = os.path.join(project_root, args.output_dir)
    
    if args.model_path:
        model_path = args.model_path
    else:
        model_path = os.path.join(output_dir, f"best_model_{setting}.pth")
    
    saved_logits_path = os.path.join(output_dir, f"test_logits_{setting}.pt")
    saved_labels_path = os.path.join(output_dir, f"test_labels_{setting}.pt")
    saved_filenames_path = os.path.join(output_dir, f"test_filenames_{setting}.json")
    
    # Check if files exist
    for path in [model_path, saved_logits_path, saved_filenames_path]:
        if not os.path.exists(path):
            print(f"ERROR: Required file not found: {path}")
            print("Please run coding_task_ms.py first to train the model and save outputs.")
            return
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load saved data
    print("\n========== Loading Saved Data ==========")
    saved_logits = torch.load(saved_logits_path)
    saved_labels = torch.load(saved_labels_path)
    with open(saved_filenames_path, 'r') as f:
        filenames = json.load(f)
    
    print(f"Loaded {len(filenames)} test samples")
    print(f"Saved logits shape: {saved_logits.shape}")
    
    # Load model
    print("\n========== Loading MultispectralNet Model ==========")
    model = load_model(model_path, device)
    
    # Create test dataset
    print("\n========== Creating Test Dataset ==========")
    test_transform = MSTransform(resize_size=224, is_training=False)
    
    test_split_path = os.path.join(project_root, "splits_ms", "test.txt")
    test_dataset = EuroSATDatasetMS(
        test_split_path,
        band_indices=BAND_INDICES,
        transform=test_transform,
        project_root=project_root,
        dataset_root=ms_dataset_path
    )
    print(f"Test dataset size: {len(test_dataset)}")
    
    # Compute new logits
    print("\n========== Computing New Logits ==========")
    new_logits, new_labels = compute_test_logits(model, test_dataset, device)
    print(f"New logits shape: {new_logits.shape}")
    
    # Compare logits
    compare_logits(new_logits, saved_logits)
    
    # Compute per-class accuracy
    print("\n========== Per-Class Test Accuracy (TPR) ==========")
    overall_acc, per_class_acc = compute_per_class_accuracy(new_logits, new_labels)
    
    print(f"\nOverall Test Accuracy: {overall_acc:.4f}")
    print("\nPer-Class Accuracy (TPR):")
    for i, cls_name in enumerate(CLASS_NAMES):
        print(f"  {cls_name}: {per_class_acc[i]:.4f}")
    
    # Top-5 and Bottom-5 ranking for 3 classes
    print("\n========== Top-5 / Bottom-5 Ranking ==========")
    
    # Select 3 diverse classes for analysis
    selected_classes = [0, 4, 7]  # AnnualCrop, Industrial, Residential
    ranking_results = {}
    
    for class_idx in selected_classes:
        class_name = CLASS_NAMES[class_idx]
        print(f"\n--- {class_name} (class {class_idx}) ---")
        
        top_k, bottom_k = find_top_bottom_images(
            new_logits, new_labels, filenames, class_idx, k=5
        )
        
        print(f"\nTop-5 highest scoring images for {class_name}:")
        for i, (fname, score, true_label) in enumerate(top_k, 1):
            true_class = CLASS_NAMES[true_label]
            match = "✓" if true_label == class_idx else "✗"
            print(f"  {i}. {fname}")
            print(f"     Score: {score:.4f}, True label: {true_class} {match}")
        
        print(f"\nBottom-5 lowest scoring images for {class_name}:")
        for i, (fname, score, true_label) in enumerate(bottom_k, 1):
            true_class = CLASS_NAMES[true_label]
            match = "✓" if true_label == class_idx else "✗"
            print(f"  {i}. {fname}")
            print(f"     Score: {score:.4f}, True label: {true_class} {match}")
        
        ranking_results[class_name] = {
            "class_index": class_idx,
            "top_5": [
                {"filename": fname, "score": score, "true_label": CLASS_NAMES[lbl]}
                for fname, score, lbl in top_k
            ],
            "bottom_5": [
                {"filename": fname, "score": score, "true_label": CLASS_NAMES[lbl]}
                for fname, score, lbl in bottom_k
            ]
        }
    
    # Save ranking results
    ranking_output_path = os.path.join(output_dir, f"ranking_results_{setting}.json")
    save_ranking_results(ranking_results, ranking_output_path)
    
    # Save reproduction summary
    summary = {
        "setting": setting,
        "model_path": model_path,
        "overall_test_accuracy": overall_acc,
        "per_class_accuracy": {
            CLASS_NAMES[i]: float(per_class_acc[i]) for i in range(NUM_CLASSES)
        },
        "num_test_samples": len(filenames),
        "device": str(device),
        "band_indices": BAND_INDICES,
        "bands_used": {
            "RGB": ["B04 (Red)", "B03 (Green)", "B02 (Blue)"],
            "SWIR": ["B10 (SWIR 1)", "B11 (SWIR 2)", "B12 (SWIR 3)"]
        }
    }
    summary_path = os.path.join(output_dir, f"reproduction_summary_{setting}.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nReproduction summary saved to: {summary_path}")
    
    print("\n========== Reproduction Complete (Multispectral) ==========")


if __name__ == "__main__":
    main()

