import torch
import timm
import coremltools as ct

# IMPORTANT: set this to match the printed classes from training
# Example: if train script printed ['steelhead_holding', 'steelhead_traveler'],
# then put exactly that here:
#CLASSES = ["steelhead_holding", "steelhead_traveler"]

CLASSES = [
    "articchar_holding",
    "articchar_traveler",
    "brook_holding",
    "grayling",
    "rainbow_holding",
    "rainbow_lake",
    "rainbow_traveler",
    "steelhead_holding",
    "steelhead_traveler",
]

NUM_CLASSES = len(CLASSES)
IMG_SIZE = 224
ARCH = "vit_tiny_patch16_224"


def load_trained_model(weights_path: str):
    print(f"Creating model {ARCH} with num_classes={NUM_CLASSES}")
    model = timm.create_model(
        ARCH,
        pretrained=False,
        num_classes=NUM_CLASSES,
    )
    print("Loading weights from:", weights_path)
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def export_coreml(
    weights_path: str = "vit_fish_species_tiny_best.pt",
    out_path: str = "ViTFishSpecies.mlpackage",
):
    model = load_trained_model(weights_path)

    example_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    print("Tracing model...")
    traced = torch.jit.trace(model, example_input)
    traced.eval()

    print("Converting to CoreML...")
    # We won't use CoreML's classifier head (we already do argmax in Swift),
    # so we don't pass classifier_config here.
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(
                name="image",          # IMPORTANT: must match Swift FeatureProvider name
                shape=example_input.shape,
            )
        ],
        minimum_deployment_target=ct.target.iOS16,
    )

    print("Saving CoreML model to", out_path)
    mlmodel.save(out_path)
    print("✅ Done. Saved:", out_path)


if __name__ == "__main__":
    export_coreml()
