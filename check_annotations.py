import json, os

base = r"f:\Amit\Foot-Dectection\pesplanus.v7i.coco-segmentation"

for split in ["train", "valid", "test"]:
    path = os.path.join(base, split, "_annotations.coco.json")
    with open(path, "r") as f:
        data = json.load(f)
    
    print(f"\n=== {split.upper()} ===")
    print(f"  Images in JSON: {len(data['images'])}")
    print(f"  Annotations: {len(data['annotations'])}")
    print(f"  Categories: {len(data['categories'])}")
    for cat in data["categories"]:
        print(f"    - id={cat['id']}, name='{cat['name']}', supercategory='{cat['supercategory']}'")
    
    if data["images"]:
        img = data["images"][0]
        print(f"  Sample image: {img['file_name']} ({img['width']}x{img['height']})")
    
    if data["annotations"]:
        ann = data["annotations"][0]
        print(f"  Sample annotation: category_id={ann['category_id']}, bbox={ann.get('bbox')}, has_segmentation={bool(ann.get('segmentation'))}")
        seg = ann.get("segmentation", [])
        if seg:
            print(f"    Segmentation type: {'polygon' if isinstance(seg, list) else type(seg).__name__}, polygon_count={len(seg)}")
