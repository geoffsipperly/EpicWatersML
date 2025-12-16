# train_vit_species.py
#
# Fine-tune google/vit-base-patch16-224 for Epic Waters fish species.
# Expects data in:
#   data/fish_species/train/<label>/*.jpg
#
# Folder names under .../train/ become the class names automatically.

import os
from typing import Dict

import torch
from datasets import load_dataset
from transformers import (
    ViTForImageClassification,
    ViTImageProcessor,
    TrainingArguments,
    Trainer,
)

# 1. Load dataset from disk (only "train" split is required)
data_dir = os.path.join("data", "fish_species")

print("Loading dataset from:", data_dir)
dataset = load_dataset(
    "imagefolder",
    data_dir=data_dir,
)

# We expect only a "train" split for now
train_ds = dataset["train"]
print(train_ds)

# The label feature is a ClassLabel; grab the class names from there.
# These should match your folder names: steelhead_traveler, steelhead_holding, etc.
class_names = train_ds.features["label"].names
num_labels = len(class_names)

print("Detected class names:", class_names)

# Build id2label / label2id mappings for the model config
id2label: Dict[int, str] = {i: name for i, name in enumerate(class_names)}
label2id: Dict[str, int] = {name: i for i, name in enumerate(class_names)}

# 2. Load base ViT model + image processor
model_name = "google/vit-base-patch16-224"
print("Loading processor & model:", model_name)

image_processor = ViTImageProcessor.from_pretrained(model_name)

model = ViTForImageClassification.from_pretrained(
    model_name,
    num_labels=num_labels,
    label2id=label2id,
    id2label=id2label,
    ignore_mismatched_sizes=True,  # lets us resize classifier head
)

# 3. Preprocessing function for the dataset
def transform_examples(batch):
    # batch["image"] is a list of PIL Images
    images = [img.convert("RGB") for img in batch["image"]]
    inputs = image_processor(images=images, return_tensors="pt")
    # batch["label"] is already a list of integer class IDs, so just wrap it.
    inputs["labels"] = torch.tensor(batch["label"])
    return inputs

# Apply transform lazily so we don't materialize all tensors at once
train_prepared = train_ds.with_transform(transform_examples)

# 4. Training configuration (minimal, compatible with older transformers)
output_dir = "vit_species_finetuned"
os.makedirs(output_dir, exist_ok=True)

training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=8,
    num_train_epochs=3,
    learning_rate=5e-5,
    logging_steps=10,
    remove_unused_columns=False,
)

# 5. Trainer without eval/metrics (simple fine-tune on train only)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_prepared,
)

if __name__ == "__main__":
    print("Starting training...")
    trainer.train()
    print("Saving model to:", output_dir)
    trainer.save_model(output_dir)
    image_processor.save_pretrained(output_dir)
    print("Done.")
