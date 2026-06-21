from hydration_core import main


if __name__ == "__main__":
    main(
        model_label="yolo_finetuned",
        object_model_path="models/best_fine_tuning_bottle_train4_17_05.pt",
        log_path="logs/finetuned.csv",
    )
