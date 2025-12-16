import torch
import timm
import coremltools as ct

# IMPORTANT: must match ImageFolder order!
CLASSES = ["female", "male"]
NUM_CLASSES = len(CLASSES)
IMG_SIZE = 224  # must match train_vit_sex.py

ARCH = "vit_tiny_patch16_224"  # must match train_vit_sex.py


def load_trained_model(weights_path: str):
    # Recreate the exact same model definition used in training
    model = timm.create_model(
        ARCH,
        pretrained=False,          # we are going to load our own weights
        num_classes=NUM_CLASSES,
    )
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def export_coreml(
    weights_path: str = "vit_fish_sex_best.pt",
    out_path: str = "ViTFishSex.mlpackage",
):
    print("Loading trained PyTorch model from", weights_path)
    model = load_trained_model(weights_path)

    example_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    print("Tracing model...")
    traced = torch.jit.trace(model, example_input)
    traced.eval()

    # Set classifier labels in the same order as training / ImageFolder
    classifier_config = ct.ClassifierConfig(class_labels=CLASSES)

    print("Converting to CoreML...")
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(
                name="input",
                shape=example_input.shape,
            )
        ],
        classifier_config=classifier_config,
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=ct.precision.FLOAT16,
    )

    print("Saving CoreML model to", out_path)
    mlmodel.save(out_path)
    print("✅ Done. Saved:", out_path)


if __name__ == "__main__":
    export_coreml()