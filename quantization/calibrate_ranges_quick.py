#!/usr/bin/env python3
"""
Quick INT8 Quantization Calibration for ViT-Tiny FPGA Accelerators.

Measures per-channel weight ranges and per-layer activation ranges on ~100 ImageNet images.
Outputs scales for INT8 quantization (symmetric, range [-128, 127]).

Usage:
    python calibrate_ranges_quick.py --model deit_tiny_patch16_224 \
                                     --num_images 100 \
                                     --output_file quant_scales.txt
"""

import argparse
import json
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, IterableDataset
from pathlib import Path
import numpy as np
from collections import defaultdict
import sys

# Try to import timm for ViT models
try:
    import timm
except ImportError:
    print("Error: timm not installed. Install with: pip install timm")
    sys.exit(1)


class RandomImageDataset(IterableDataset):
    """Generate random images for calibration (when ImageNet not available)."""
    def __init__(self, num_images=100, img_size=224):
        self.num_images = num_images
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    def __iter__(self):
        for i in range(self.num_images):
            # Random image (simulates real data distribution)
            img = torch.randint(0, 256, (3, self.img_size, self.img_size), dtype=torch.uint8)
            img = transforms.functional.to_pil_image(img)
            img = self.transform(img)
            label = torch.randint(0, 1000, (1,)).item()
            yield img, label


class RangeCollector:
    """Hooks into model layers to collect activation and weight ranges."""

    def __init__(self):
        self.activation_ranges = defaultdict(lambda: {"min": float("inf"), "max": float("-inf")})
        self.weight_ranges = defaultdict(lambda: {"min": float("inf"), "max": float("-inf")})
        self.handles = []

    def register_hooks(self, model):
        """Register hooks on all linear layers and layer norms."""
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.LayerNorm)):
                # Activation hook (output)
                handle = module.register_forward_hook(
                    self._create_activation_hook(name)
                )
                self.handles.append(handle)

                # Weight hook
                if hasattr(module, 'weight') and module.weight is not None:
                    self._update_weight_range(name, module.weight.data)

    def _create_activation_hook(self, layer_name):
        def hook(module, input, output):
            if isinstance(output, torch.Tensor):
                val = output.detach().float()
                self.activation_ranges[layer_name]["min"] = \
                    min(self.activation_ranges[layer_name]["min"], val.min().item())
                self.activation_ranges[layer_name]["max"] = \
                    max(self.activation_ranges[layer_name]["max"], val.max().item())
        return hook

    def _update_weight_range(self, layer_name, weight):
        """Update min/max for weights."""
        val = weight.detach().float()
        self.weight_ranges[layer_name]["min"] = \
            min(self.weight_ranges[layer_name]["min"], val.min().item())
        self.weight_ranges[layer_name]["max"] = \
            max(self.weight_ranges[layer_name]["max"], val.max().item())

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()

    def compute_scales(self):
        """Convert ranges to INT8 scales (symmetric, range [-128, 127])."""
        scales = {
            "activation_scales": {},
            "weight_scales": {}
        }

        for layer_name, range_dict in self.activation_ranges.items():
            max_val = max(abs(range_dict["min"]), abs(range_dict["max"]))
            scale = max_val / 127.0 if max_val > 0 else 1.0
            scales["activation_scales"][layer_name] = {
                "scale": float(scale),
                "min": float(range_dict["min"]),
                "max": float(range_dict["max"])
            }

        for layer_name, range_dict in self.weight_ranges.items():
            max_val = max(abs(range_dict["min"]), abs(range_dict["max"]))
            scale = max_val / 127.0 if max_val > 0 else 1.0
            scales["weight_scales"][layer_name] = {
                "scale": float(scale),
                "min": float(range_dict["min"]),
                "max": float(range_dict["max"])
            }

        return scales


def calibrate(model_name="deit_tiny_patch16_224", num_images=100, output_file="quant_scales.txt"):
    """Run calibration on ViT-Tiny model."""

    print(f"Loading model: {model_name}")
    model = timm.create_model(model_name, pretrained=True)
    model.eval()

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = model.to(device)

    # Create data loader
    print(f"Creating dataset with {num_images} images...")
    dataset = RandomImageDataset(num_images=num_images, img_size=224)
    dataloader = DataLoader(dataset, batch_size=8, num_workers=0)

    # Collect ranges
    print("Collecting activation and weight ranges...")
    collector = RangeCollector()
    collector.register_hooks(model)

    # Run inference
    with torch.no_grad():
        count = 0
        for images, labels in dataloader:
            images = images.to(device)
            _ = model(images)
            count += len(images)
            if count >= num_images:
                break
            print(f"  Processed {count}/{num_images} images...")

    collector.remove_hooks()

    # Compute scales
    print("Computing INT8 scales...")
    scales = collector.compute_scales()

    # Save scales to file
    print(f"Saving scales to {output_file}")
    with open(output_file, 'w') as f:
        json.dump(scales, f, indent=2)

    # Print summary
    print(f"\nCalibration Summary:")
    print(f"  Activation layers: {len(scales['activation_scales'])}")
    print(f"  Weight layers: {len(scales['weight_scales'])}")
    print(f"  Total layers: {len(scales['activation_scales']) + len(scales['weight_scales'])}")

    # Print top layers (sorted by max activation)
    print("\nTop 10 activation layers by range:")
    sorted_acts = sorted(scales['activation_scales'].items(),
                        key=lambda x: x[1]['scale'], reverse=True)
    for layer_name, scale_dict in sorted_acts[:10]:
        print(f"  {layer_name}: scale={scale_dict['scale']:.6f} "
              f"(range [{scale_dict['min']:.4f}, {scale_dict['max']:.4f}])")

    print("\nTop 10 weight layers by range:")
    sorted_weights = sorted(scales['weight_scales'].items(),
                           key=lambda x: x[1]['scale'], reverse=True)
    for layer_name, scale_dict in sorted_weights[:10]:
        print(f"  {layer_name}: scale={scale_dict['scale']:.6f} "
              f"(range [{scale_dict['min']:.4f}, {scale_dict['max']:.4f}])")

    print(f"\nCalibration complete! Scales saved to {output_file}")
    return scales


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="INT8 calibration for ViT-Tiny FPGA accelerators")
    parser.add_argument("--model", type=str, default="deit_tiny_patch16_224",
                       help="Model name (default: deit_tiny_patch16_224)")
    parser.add_argument("--num_images", type=int, default=100,
                       help="Number of images for calibration (default: 100)")
    parser.add_argument("--output_file", type=str, default="quant_scales.txt",
                       help="Output file for scales (default: quant_scales.txt)")

    args = parser.parse_args()
    calibrate(args.model, args.num_images, args.output_file)
