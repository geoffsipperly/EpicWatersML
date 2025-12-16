import os
import torch
import coremltools as ct
from transformers import ViTImageProcessor, ViTForImageClassification

# Folder where we saved the fine-tuned model
model_dir = "vit_species_finetuned"

print(f"Loading fine-tuned model from: {model_dir}")
image_processor = ViTImageProcessor.from_pretrained(model_dir)
hf_model = ViTForImageClassification.from_pretrained(model_dir)
hf_model.eval()

# Wrapper returning ONLY logits tensor
class ViTLogitsWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        outputs = self.model(x)
        return outputs.logits

wrapped_model = ViTLogitsWrapper(hf_model).eval()

# Dummy input (1 x 3 x 224 x 224)
dummy_input = torch.randn(1, 3, 224, 224)

print("Tracing wrapped model (logits only)...")
traced_model = torch.jit.trace(wrapped_model, dummy_input, strict=False)

print("Converting to Core ML (ML Program)...")
mlmodel = ct.convert(
    traced_model,
    inputs=[
        ct.TensorType(name="image", shape=dummy_input.shape),
    ],
    convert_to="mlprogram",
)

# Save as .mlpackage
output_file = "ViTFishSpecies.mlpackage"
mlmodel.save(output_file)
print(f"✅ Saved Core ML model to {output_file}")
