import os
import json
import shutil
from pathlib import Path
from PIL import Image

STANDARDIZED_CLASSES = [
    "Calcaneus",
    "Cuboid",
    "Fibula",
    "Lateral Cuneiform",
    "Medial Cuneiform",
    "Metatarsal 1",
    "Metatarsal 5",
    "Navicular",
    "Phalanges",
    "Talus",
    "Tibia"
]

NAME_TO_CLASS_ID = {
    "calcaneus": 0,
    "calceneus": 0,
    "cuboid": 1,
    "fibula": 2,
    "lateral cuneiform": 3,
    "medial cuneiform": 4,
    "metatarsal 1": 5,
    "metatarsal 5": 6,
    "navicular": 7,
    "phalanges": 8,
    "talus": 9,
    "tibia": 10
}


def convert_coco_to_yolo_seg(coco_base_dir: str, output_dir: str):
    """
    Converts COCO format segmentation annotations to YOLOv8/YOLO11 polygon segmentation format.
    Standardizes bone class categories.
    """
    coco_base = Path(coco_base_dir)
    out_base = Path(output_dir)
    out_base.mkdir(parents=True, exist_ok=True)

    splits = ["train", "valid", "test"]
    stats = {}

    for split in splits:
        split_dir = coco_base / split
        anno_file = split_dir / "_annotations.coco.json"
        if not anno_file.exists():
            print(f"Warning: {anno_file} not found, skipping.")
            continue

        with open(anno_file, "r", encoding="utf-8") as f:
            coco_data = json.load(f)

        # Map COCO category_id -> standard class index
        coco_cat_to_std_id = {}
        for cat in coco_data["categories"]:
            c_name = cat["name"].strip().lower()
            if c_name in NAME_TO_CLASS_ID:
                coco_cat_to_std_id[cat["id"]] = NAME_TO_CLASS_ID[c_name]
            else:
                print(f"Warning: Unknown category '{cat['name']}' with ID {cat['id']}")

        # Map image_id -> image info
        images_map = {img["id"]: img for img in coco_data["images"]}

        # Group annotations by image_id
        img_annos = {img_id: [] for img_id in images_map}
        for ann in coco_data["annotations"]:
            img_id = ann["image_id"]
            if img_id in img_annos:
                img_annos[img_id].append(ann)

        # Prepare YOLO destination directories
        img_out_dir = out_base / "images" / split
        lbl_out_dir = out_base / "labels" / split
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        copied_images = 0
        written_annotations = 0

        for img_id, img_info in images_map.items():
            file_name = img_info["file_name"]
            width = float(img_info["width"])
            height = float(img_info["height"])

            src_img_path = split_dir / file_name
            if not src_img_path.exists():
                print(f"Warning: Image file {src_img_path} not found.")
                continue

            # Copy image
            dst_img_path = img_out_dir / file_name
            if not dst_img_path.exists():
                shutil.copy2(src_img_path, dst_img_path)
            copied_images += 1

            # Prepare YOLO label file
            txt_name = Path(file_name).stem + ".txt"
            dst_lbl_path = lbl_out_dir / txt_name

            lines = []
            for ann in img_annos.get(img_id, []):
                cat_id = ann["category_id"]
                if cat_id not in coco_cat_to_std_id:
                    continue
                std_class_id = coco_cat_to_std_id[cat_id]

                seg = ann.get("segmentation", [])
                if not seg:
                    continue

                # Each polygon is a list of [x1, y1, x2, y2, ...]
                for poly in seg:
                    if len(poly) < 6:  # Need at least 3 points (x, y)
                        continue
                    # Normalize points [0.0, 1.0]
                    norm_coords = []
                    for i in range(0, len(poly), 2):
                        x = min(max(poly[i] / width, 0.0), 1.0)
                        y = min(max(poly[i+1] / height, 0.0), 1.0)
                        norm_coords.extend([f"{x:.6f}", f"{y:.6f}"])
                    
                    line = f"{std_class_id} " + " ".join(norm_coords)
                    lines.append(line)
                    written_annotations += 1

            with open(dst_lbl_path, "w", encoding="utf-8") as lf:
                lf.write("\n".join(lines) + ("\n" if lines else ""))

        stats[split] = {
            "images": copied_images,
            "annotations": written_annotations
        }
        print(f"[{split.upper()}] Converted {copied_images} images with {written_annotations} polygon masks.")

    # Write data.yaml for YOLO training
    yaml_content = f"""# Foot Bone Segmentation Dataset (Pes Planus)
path: {out_base.resolve().as_posix()}
train: images/train
val: images/valid
test: images/test

names:
"""
    for idx, name in enumerate(STANDARDIZED_CLASSES):
        yaml_content += f"  {idx}: {name}\n"

    yaml_path = out_base / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as yf:
        yf.write(yaml_content)

    print(f"\nCreated dataset config: {yaml_path}")
    return stats, yaml_path


if __name__ == "__main__":
    base = r"f:\Amit\Foot-Dectection\pesplanus.v7i.coco-segmentation"
    out = r"f:\Amit\Foot-Dectection\dataset_yolo_seg"
    print("Converting COCO dataset to YOLO segmentation format...")
    convert_coco_to_yolo_seg(base, out)
