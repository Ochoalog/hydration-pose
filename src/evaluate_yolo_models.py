import argparse
from pathlib import Path

from ultralytics import YOLO as ObjectYOLO


def f1_score(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def evaluate(model_path: str, data_yaml: str, imgsz: int, conf: float, iou: float) -> dict:
    model = ObjectYOLO(model_path)
    metrics = model.val(data=data_yaml, imgsz=imgsz, conf=conf, iou=iou, verbose=False)
    box = metrics.box
    precision = float(box.mp)
    recall = float(box.mr)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1_score(precision, recall),
        "map50": float(box.map50),
        "map50_95": float(box.map),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO object models on an annotated YOLO dataset.")
    parser.add_argument("--data", required=True, help="YOLO dataset YAML with validation split.")
    parser.add_argument("--baseline-model", default="models/yolov8n.pt")
    parser.add_argument("--finetuned-model", default="models/best_fine_tuning_bottle_train4_17_05.pt")
    parser.add_argument("--output", default="reports/detection_metrics.txt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "YOLO Base": evaluate(args.baseline_model, args.data, args.imgsz, args.conf, args.iou),
        "YOLO Fine-Tuned": evaluate(args.finetuned_model, args.data, args.imgsz, args.conf, args.iou),
    }

    lines = ["Detection Metrics", f"dataset: {args.data}", ""]
    for label, metrics in results.items():
        lines.extend(
            [
                label,
                f"Precision: {metrics['precision']:.4f}",
                f"Recall: {metrics['recall']:.4f}",
                f"F1 Score: {metrics['f1']:.4f}",
                f"mAP50: {metrics['map50']:.4f}",
                f"mAP50-95: {metrics['map50_95']:.4f}",
                "",
            ]
        )
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved metrics to {output}")


if __name__ == "__main__":
    main()
