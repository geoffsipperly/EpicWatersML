from ultralytics import YOLO

def main():
    # Small YOLOv8 model as a starting point
    model = YOLO("yolov8n.pt")

    # Path to your Roboflow YAML
    model.train(
        data="data/length/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        project="runs/fish_det",
        name="steelhead_fish_v3",
        verbose=True,
    )

if __name__ == "__main__":
    main()
