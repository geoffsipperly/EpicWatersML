from ultralytics import YOLO

def main():
    # Path to the best weights from training
    model = YOLO("runs/fish_det/steelhead_fish_v3/weights/best.pt")

    # Export to CoreML .mlpackage
    model.export(
        format="coreml",
        imgsz=640,
        int8=False,   # keep fp precision for now
    )

if __name__ == "__main__":
    main()
