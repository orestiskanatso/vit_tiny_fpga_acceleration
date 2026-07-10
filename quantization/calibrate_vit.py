import argparse
import json
import os
import traceback
from collections import OrderedDict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm
from transformers import ViTForImageClassification, ViTImageProcessor
from datasets import load_dataset

class ActivationRangeCollector:
    def __init__(self):
        self.ranges = {}
        self.hooks = []

    def hook_fn(self, name):
        def hook(module, input, output):
            if isinstance(output, tuple):
                output = output[0]
            current_min = float(output.min())
            current_max = float(output.max())
            if name not in self.ranges:
                self.ranges[name] = {"min": current_min, "max": current_max}
            else:
                self.ranges[name]["min"] = min(self.ranges[name]["min"], current_min)
                self.ranges[name]["max"] = max(self.ranges[name]["max"], current_max)
        return hook

    def register_hooks(self, model):
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.LayerNorm, nn.GELU)):
                handle = module.register_forward_hook(self.hook_fn(name))
                self.hooks.append(handle)

    def remove_hooks(self):
        for handle in self.hooks:
            handle.remove()
        self.hooks = []

def get_weight_ranges(model):
    weight_ranges = {}
    for name, param in model.named_parameters():
        if "weight" in name:
            weight_ranges[name] = {"min": float(param.min()), "max": float(param.max())}
    return weight_ranges

def main():
    parser = argparse.ArgumentParser(description="Collect ViT weight and activation ranges for calibration.")
    parser.add_argument("--imagenet_dir", type=str, default=None)
    parser.add_argument("--model_name", type=str, default="WinKawaks/vit-tiny-patch16-224")
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--output", type=str, default="calibration_ranges.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Loading model: {args.model_name}")
    model = ViTForImageClassification.from_pretrained(args.model_name)
    model.to(device)
    model.eval()

    processor = ViTImageProcessor.from_pretrained(args.model_name)
    size = processor.size["height"] if "height" in processor.size else 224
    transform = transforms.Compose([
        transforms.Resize(size + 32),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])

    if args.imagenet_dir and os.path.exists(args.imagenet_dir) and os.listdir(args.imagenet_dir):
        print(f"Loading local data from: {args.imagenet_dir}")
        full_dataset = datasets.ImageFolder(args.imagenet_dir, transform=transform)
        indices = list(range(min(args.num_samples, len(full_dataset))))
        subset_dataset = Subset(full_dataset, indices)
        dataloader = DataLoader(subset_dataset, batch_size=args.batch_size, shuffle=False)
    else:
        print("Streaming from HF 'maysee/tiny-imagenet'...")
        ds = load_dataset("maysee/tiny-imagenet", "default", split="valid", streaming=True)
        data_list = []
        for i, item in enumerate(ds):
            if i >= args.num_samples: break
            image = item["image"].convert("RGB")
            data_list.append((transform(image), 0))
        dataloader = DataLoader(data_list, batch_size=args.batch_size)

    print("Collecting weight ranges...")
    weight_ranges = get_weight_ranges(model)

    collector = ActivationRangeCollector()
    collector.register_hooks(model)

    print(f"Running calibration on {len(dataloader.dataset)} samples...")
    with torch.no_grad():
        for images, _ in tqdm(dataloader):
            images = images.to(device)
            model(images)

    collector.remove_hooks()
    results = {"weights": weight_ranges, "activations": collector.ranges}
    with open(args.output, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
