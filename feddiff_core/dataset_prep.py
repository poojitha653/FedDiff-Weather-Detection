"""
FedDiff - Dataset Preprocessing & Federated Client Partitioning
1. Parses Pascal VOC XML annotations to YOLO format (normalized coordinates).
2. Uses standard COCO class mapping so YOLO detector heads operate with high initial representation.
3. Performs 4:1 stratified Train/Test split (80% train, 20% test) across classes.
4. Duplicates & transforms datasets into 4 isolated Federated Clients:
   - Client 1: Clear
   - Client 2: Fog
   - Client 3: Rainy
   - Client 4: Low-Light
5. Creates dedicated test benchmarks for each weather condition and unified test benchmark.
6. Generates YOLO dataset configuration files (*.yaml) and manifest metadata.
"""

import os
import glob
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
import cv2
import numpy as np

from feddiff_core.weather_transform import transform_image_by_weather

VOC_CLASSES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]
VOC_CLASS_TO_IDX = {c: i for i, c in enumerate(VOC_CLASSES)}

# Mapping from VOC class index to standard COCO detector class index
VOC_TO_COCO = {
    0: 4,   # aeroplane -> airplane
    1: 1,   # bicycle -> bicycle
    2: 14,  # bird -> bird
    3: 8,   # boat -> boat
    4: 39,  # bottle -> bottle
    5: 5,   # bus -> bus
    6: 2,   # car -> car
    7: 15,  # cat -> cat
    8: 56,  # chair -> chair
    9: 19,  # cow -> cow
    10: 60, # diningtable -> dining table
    11: 16, # dog -> dog
    12: 17, # horse -> horse
    13: 3,  # motorbike -> motorcycle
    14: 0,  # person -> person
    15: 58, # pottedplant -> potted plant
    16: 18, # sheep -> sheep
    17: 57, # sofa -> couch
    18: 6,  # train -> train
    19: 62  # tvmonitor -> tv
}

COCO_NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
    'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
    'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]


def parse_voc_xml(xml_path: str):
    """Parses a VOC XML annotation file and returns image dimensions and normalized YOLO bboxes."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)

    boxes = []
    classes_in_img = []

    for obj in root.findall("object"):
        cls_name = obj.find("name").text.strip().lower()
        if cls_name not in VOC_CLASS_TO_IDX:
            continue

        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        xmin = max(0.0, min(xmin, width))
        xmax = max(0.0, min(xmax, width))
        ymin = max(0.0, min(ymin, height))
        ymax = max(0.0, min(ymax, height))

        if xmax <= xmin or ymax <= ymin:
            continue

        x_center = ((xmin + xmax) / 2.0) / width
        y_center = ((ymin + ymax) / 2.0) / height
        box_w = (xmax - xmin) / width
        box_h = (ymax - ymin) / height

        voc_id = VOC_CLASS_TO_IDX[cls_name]
        coco_id = VOC_TO_COCO[voc_id]
        boxes.append((coco_id, voc_id, cls_name, x_center, y_center, box_w, box_h))
        classes_in_img.append(voc_id)

    return width, height, boxes, classes_in_img


def stratified_split_voc(voc_dir: str, train_ratio: float = 0.8, sample_limit: int = None):
    """
    Splits VOC images into train and test sets with 4:1 ratio (80% train, 20% test).
    Uses stratified distribution over classes.
    """
    ann_dir = os.path.join(voc_dir, "VOCdevkit", "VOC2007", "Annotations")
    img_dir = os.path.join(voc_dir, "VOCdevkit", "VOC2007", "JPEGImages")

    xml_files = sorted(glob.glob(os.path.join(ann_dir, "*.xml")))
    if sample_limit and len(xml_files) > sample_limit:
        indices = np.linspace(0, len(xml_files) - 1, sample_limit, dtype=int)
        xml_files = [xml_files[i] for i in indices]

    class_to_images = defaultdict(list)
    valid_images = []

    for xml_path in xml_files:
        base_name = os.path.splitext(os.path.basename(xml_path))[0]
        img_path = os.path.join(img_dir, base_name + ".jpg")
        if not os.path.exists(img_path):
            continue

        _, _, boxes, classes_in_img = parse_voc_xml(xml_path)
        if not boxes:
            continue

        unique_classes = sorted(list(set(classes_in_img)))
        for c in unique_classes:
            class_to_images[c].append(base_name)
        valid_images.append(base_name)

    np.random.seed(42)
    train_set = set()
    test_set = set()

    sorted_classes = sorted(class_to_images.keys(), key=lambda c: len(class_to_images[c]))

    for c in sorted_classes:
        imgs = class_to_images[c]
        np.random.shuffle(imgs)
        assigned_train = [img for img in imgs if img in train_set]
        unassigned = [img for img in imgs if img not in train_set and img not in test_set]

        target_train_count = int(round(len(imgs) * train_ratio))
        needed_train = max(0, target_train_count - len(assigned_train))

        train_picks = unassigned[:needed_train]
        test_picks = unassigned[needed_train:]

        train_set.update(train_picks)
        test_set.update(test_picks)

    remaining = [img for img in valid_images if img not in train_set and img not in test_set]
    np.random.shuffle(remaining)
    n_rem_train = int(round(len(remaining) * train_ratio))
    train_set.update(remaining[:n_rem_train])
    test_set.update(remaining[n_rem_train:])

    return sorted(list(train_set)), sorted(list(test_set)), valid_images


def build_federated_datasets(
    voc_dir: str = "data/voc2007",
    output_dir: str = "data/federated",
    train_ratio: float = 0.8,
    max_images_per_client: int = 120,
    max_test_images: int = 30
):
    """
    Creates the federated partitioned datasets:
    - 4 Clients: Clear, Fog, Rain, Low-light
    - 5 Test benchmarks: Clear, Fog, Rain, Low-light, All-Weather
    """
    os.makedirs(output_dir, exist_ok=True)
    ann_dir = os.path.join(voc_dir, "VOCdevkit", "VOC2007", "Annotations")
    img_dir = os.path.join(voc_dir, "VOCdevkit", "VOC2007", "JPEGImages")

    total_needed = (max_images_per_client + max_test_images) * 3
    print(f"Splitting dataset with stratified 4:1 ratio (train: {train_ratio*100:.0f}%, test: {(1-train_ratio)*100:.0f}%)...")
    train_names, test_names, _ = stratified_split_voc(voc_dir, train_ratio=train_ratio, sample_limit=total_needed)

    train_names = train_names[:max_images_per_client]
    test_names = test_names[:max_test_images]

    print(f"Selected {len(train_names)} training images and {len(test_names)} testing images.")

    clients = [
        {"id": "client_1", "name": "Client 1 (Clear)", "weather": "clear", "dir": "client_clear"},
        {"id": "client_2", "name": "Client 2 (Fog)", "weather": "fog", "dir": "client_fog"},
        {"id": "client_3", "name": "Client 3 (Rainy)", "weather": "rain", "dir": "client_rain"},
        {"id": "client_4", "name": "Client 4 (Low-Light)", "weather": "lowlight", "dir": "client_lowlight"},
    ]

    labels_cache = {}
    for name in train_names + test_names:
        xml_path = os.path.join(ann_dir, f"{name}.xml")
        w, h, boxes, _ = parse_voc_xml(xml_path)
        labels_cache[name] = boxes

    manifest = {
        "classes": VOC_CLASSES,
        "num_classes": len(VOC_CLASSES),
        "split_ratio": "4:1 (80% Train : 20% Test)",
        "train_image_count": len(train_names),
        "test_image_count": len(test_names),
        "clients": [],
        "test_benchmarks": []
    }

    # 1. Generate Client Datasets (Training Data)
    for client in clients:
        c_dir = os.path.join(output_dir, client["dir"])
        c_images_dir = os.path.join(c_dir, "images")
        c_labels_dir = os.path.join(c_dir, "labels")
        os.makedirs(c_images_dir, exist_ok=True)
        os.makedirs(c_labels_dir, exist_ok=True)

        for name in train_names:
            src_img_path = os.path.join(img_dir, f"{name}.jpg")
            if not os.path.exists(src_img_path):
                continue
            raw_bgr = cv2.imread(src_img_path)
            if raw_bgr is None:
                continue

            weather_bgr = transform_image_by_weather(raw_bgr, client["weather"])
            dst_img_path = os.path.join(c_images_dir, f"{name}.jpg")
            cv2.imwrite(dst_img_path, weather_bgr)

            label_path = os.path.join(c_labels_dir, f"{name}.txt")
            with open(label_path, "w") as f:
                for coco_id, voc_id, cls_name, xc, yc, bw, bh in labels_cache[name]:
                    f.write(f"{coco_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

        yaml_content = f"""path: {os.path.abspath(c_dir).replace(os.sep, '/')}
train: images
val: images
nc: 80
names: {COCO_NAMES}
"""
        yaml_path = os.path.join(c_dir, "dataset.yaml")
        with open(yaml_path, "w") as f:
            f.write(yaml_content)

        manifest["clients"].append({
            "id": client["id"],
            "name": client["name"],
            "weather": client["weather"],
            "directory": client["dir"],
            "yaml_path": yaml_path.replace(os.sep, "/"),
            "image_count": len(train_names)
        })

    # 2. Generate Test Benchmarks (Clear, Fog, Rain, Low-light, All-Weather)
    test_weathers = ["clear", "fog", "rain", "lowlight", "all_weather"]
    for tw in test_weathers:
        t_dir = os.path.join(output_dir, f"test_{tw}")
        t_images_dir = os.path.join(t_dir, "images")
        t_labels_dir = os.path.join(t_dir, "labels")
        os.makedirs(t_images_dir, exist_ok=True)
        os.makedirs(t_labels_dir, exist_ok=True)

        for i, name in enumerate(test_names):
            src_img_path = os.path.join(img_dir, f"{name}.jpg")
            if not os.path.exists(src_img_path):
                continue
            raw_bgr = cv2.imread(src_img_path)
            if raw_bgr is None:
                continue

            curr_weather = tw
            if tw == "all_weather":
                weather_cycle = ["clear", "fog", "rain", "lowlight"]
                curr_weather = weather_cycle[i % len(weather_cycle)]

            transformed_bgr = transform_image_by_weather(raw_bgr, curr_weather)
            dst_img_path = os.path.join(t_images_dir, f"{name}.jpg")
            cv2.imwrite(dst_img_path, transformed_bgr)

            label_path = os.path.join(t_labels_dir, f"{name}.txt")
            with open(label_path, "w") as f:
                for coco_id, voc_id, cls_name, xc, yc, bw, bh in labels_cache[name]:
                    f.write(f"{coco_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

        test_yaml = f"""path: {os.path.abspath(t_dir).replace(os.sep, '/')}
train: images
val: images
nc: 80
names: {COCO_NAMES}
"""
        yaml_path = os.path.join(t_dir, "dataset.yaml")
        with open(yaml_path, "w") as f:
            f.write(test_yaml)

        manifest["test_benchmarks"].append({
            "name": f"Test {tw.capitalize()}",
            "weather": tw,
            "directory": f"test_{tw}",
            "yaml_path": yaml_path.replace(os.sep, "/"),
            "image_count": len(test_names)
        })

    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest
