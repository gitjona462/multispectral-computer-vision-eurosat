## Project Overview

This project investigates multispectral satellite image classification on the EuroSAT dataset using transfer learning, systematic fine-tuning, and late-fusion deep learning architectures based on ConvNeXt backbones.

The objective was to improve land-use classification performance by leveraging pretrained visual feature extractors and incorporating additional multispectral Sentinel-2 bands, including SWIR channels, through a dual-branch fusion pipeline.

Developed as part of a graduate-level deep learning project in a team of three students.

My main contributions included:
- Designing and implementing the multispectral late-fusion architecture using dual ConvNeXt-based feature extractors
- Fine-tuning pretrained ConvNeXt backbones for satellite imagery domain adaptation
- Integrating RGB and SWIR spectral bands into a unified classification pipeline
- Developing reproducible training, validation, and evaluation workflows for comparative benchmarking
- Conducting performance and reproducibility analysis across multiple fine-tuning and augmentation configurations


## Architecture

The classification pipeline is based on transfer learning and fine-tuning of pretrained ConvNeXt models.

1. **RGB Fine-Tuned Baseline**
   - Pretrained ConvNeXt backbone fine-tuned on RGB EuroSAT imagery
   - Serves as baseline for transfer learning performance

2. **Multispectral Late-Fusion Model**
   - Two ConvNeXt-based feature extractors process RGB and multispectral/SWIR inputs separately
   - Both branches are fine-tuned for the downstream classification task

3. **Fusion Head**
   - Concatenates learned feature embeddings
   - Applies classification head for final land-use prediction

This architecture enables the model to combine transfer-learned visual priors with multispectral domain-specific information.


## Results

### Validation Performance

| Model | Validation Accuracy |
|--------|---------------------|
| Fine-Tuned RGB ConvNeXt Baseline | ~98.0% |
| Fine-Tuned Multispectral Late Fusion Model | ~98.4–98.6% |

### Key Findings

- Fine-tuning pretrained ConvNeXt backbones substantially improved performance over feature extraction alone
- Incorporating multispectral/SWIR information further improved classification performance over RGB-only baseline
- Stronger augmentation strategies improved generalization and validation stability
- The combination of transfer learning and multispectral fusion yielded the strongest overall performance
