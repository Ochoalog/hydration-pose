from hydration_core import main


if __name__ == "__main__":
    main(
        model_label="yolo_base",
        object_model_path="models/yolov8n.pt",
        log_path="logs/baseline.csv",
    )
