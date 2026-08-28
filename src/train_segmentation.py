import os
import torch
from pathlib import Path
from ultralytics import YOLO


def train_yolo_segmentation(
    data_yaml_path: str,
    epochs: int = 30,
    imgsz: int = 640,
    batch_size: int = 16,
    model_variant: str = "yolo11s-seg.pt",
    project_dir: str = "runs/segmentation"
):
    """
    Trains YOLO11 Instance Segmentation model for multi-bone foot radiograph analysis.
    """
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[TRAINING] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"[TRAINING] Model: {model_variant}, Epochs: {epochs}, Batch size: {batch_size}, Image size: {imgsz}")

    model = YOLO(model_variant)

    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        project=project_dir,
        name="pesplanus_bones_seg",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        save=True,
        val=True,
        plots=True,
        workers=4
    )

    print("\n[TRAINING COMPLETE]")
    best_weights = Path(project_dir) / "pesplanus_bones_seg" / "weights" / "best.pt"
    print(f"Best model weights saved to: {best_weights.resolve()}")
    return results, best_weights


if __name__ == "__main__":
    yaml_path = r"f:\Amit\Foot-Dectection\dataset_yolo_seg\data.yaml"
    train_yolo_segmentation(
        data_yaml_path=yaml_path,
        epochs=25,
        imgsz=640,
        batch_size=16,
        model_variant="yolo11s-seg.pt"
    )
