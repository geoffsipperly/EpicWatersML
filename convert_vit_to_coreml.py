import torch
import coremltools as ct
from transformers import ViTImageProcessor, ViTForImageClassification

print("Loading HuggingFace ViT model...")
model_name = "google/vit-base-patch16-224"

# 1. Load processor + model
processor = ViTImageProcessor.from_pretrained(model_name)
hf_model = ViTForImageClassification.from_pretrained(model_name)
hf_model.eval()

# 2. Wrap the HF model so it returns ONLY logits (tensor), not a dict
class ViTLogitsWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        outputs = self.model(x)
        # HF returns a dict-like object; we just want the logits tensor
        return outputs.logits

wrapped_model = ViTLogitsWrapper(hf_model).eval()

# 3. Dummy input for tracing (batch_size=1, 3×224×224)
dummy_input = torch.randn(1, 3, 224, 224)

print("Tracing wrapped model (logits only) with strict=False...")
traced_model = torch.jit.trace(wrapped_model, dummy_input, strict=False)

# 4. Convert to Core ML
print("Converting to Core ML (this may take a minute)...")
mlmodel = ct.convert(
    traced_model,
    inputs=[
        ct.TensorType(
            name="image",
            shape=dummy_input.shape,
        )
    ],
    convert_to="mlprogram",  # recommended for PyTorch 2.x
)

# 5. Save model
output_file = "ViTBasePatch16_224.mlpackage"
mlmodel.save(output_file)

print(f"✅ Saved Core ML model to {output_file}")
