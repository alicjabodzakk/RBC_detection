import os
import shutil
import xml.etree.ElementTree as ET
import random
import glob
from git import Repo
from ultralytics import YOLO

# Konfiguracja ścieżek i klas
REPO_URL = "https://github.com/Shenggan/BCCD_Dataset"
DATASET_DIR = "BCCD_Dataset"
YOLO_DATA_DIR = "datasets/rbc_only"
CLASSES = ['RBC']
class_to_id = {cls: i for i, cls in enumerate(CLASSES)}

def download_dataset():
    """
    Klonuje repozytorium BCCD z GitHub, jeśli folder danych jeszcze nie istnieje.
    
    Sprawdza obecność folderu DATASET_DIR i pobiera brakujące pliki za pomocą GitPython.
    """
    if not os.path.exists(DATASET_DIR):
        print(f"Cloning dataset from {REPO_URL}...")
        Repo.clone_from(REPO_URL, DATASET_DIR)
    else:
        print("Dataset already exists.")

def convert_to_yolo_format():
    """
    Konwertuje adnotacje XML (Pascal VOC) na format tekstowy YOLO (.txt).
    
    Proces obejmuje:
    1. Tworzenie struktury folderów train/val dla obrazów i etykiet.
    2. Losowy podział danych (80% trening, 20% walidacja).
    3. Ekstrakcję współrzędnych bndbox dla klasy 'RBC'.
    4. Normalizację współrzędnych do formatu YOLO (środek_x, środek_y, szerokość, wysokość).
    """
    print("Converting annotations to YOLO format (RBC only)...")

    for split in ['train', 'val']:
        os.makedirs(f"{YOLO_DATA_DIR}/images/{split}", exist_ok=True)
        os.makedirs(f"{YOLO_DATA_DIR}/labels/{split}", exist_ok=True)

    xml_files = glob.glob(os.path.join(DATASET_DIR, "BCCD", "Annotations", "*.xml"))
    random.shuffle(xml_files)

    split_idx = int(len(xml_files) * 0.8)
    splits = {'train': xml_files[:split_idx], 'val': xml_files[split_idx:]}

    for split, files in splits.items():
        for xml_file in files:
            tree = ET.parse(xml_file)
            root = tree.getroot()

            filename = root.find('filename').text
            filename = os.path.splitext(filename)[0] + ".jpg"

            img_src = os.path.join(DATASET_DIR, "BCCD", "JPEGImages", filename)
            if not os.path.exists(img_src):
                continue

            size = root.find('size')
            w = int(size.find('width').text)
            h = int(size.find('height').text)
            yolo_lines = []
            has_rbc = False

            for obj in root.findall('object'):
                cls_name = obj.find('name').text

                if cls_name not in class_to_id:
                    continue

                has_rbc = True
                cls_id = class_to_id[cls_name]
                xmlbox = obj.find('bndbox')
                
                # Pobranie krawędzi boxa
                b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text),
                     float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))

                # Konwersja na format YOLO (0.0 - 1.0)
                bw = (b[1] - b[0]) / w
                bh = (b[3] - b[2]) / h
                x_center = (b[0] + b[1]) / 2.0 / w
                y_center = (b[2] + b[3]) / 2.0 / h

                yolo_lines.append(f"{cls_id} {x_center} {y_center} {bw} {bh}")

            if has_rbc:
                shutil.copy(img_src, f"{YOLO_DATA_DIR}/images/{split}/{filename}")
                with open(f"{YOLO_DATA_DIR}/labels/{split}/{os.path.splitext(filename)[0]}.txt", "w") as f:
                    f.write("\n".join(yolo_lines))

def create_yaml_config():
    """
    Generuje plik rbc_config.yaml wymagany przez YOLOv8 do szkolenia modelu.
    
    Zapisuje absolutną ścieżkę do danych, ścieżki względne do podfolderów 
    treningowych/walidacyjnych oraz mapowanie ID na nazwy klas.
    """
    yaml_content = f"""
path: {os.path.abspath(YOLO_DATA_DIR)}
train: images/train
val: images/val
names:
  0: RBC
"""
    with open("rbc_config.yaml", "w") as f:
        f.write(yaml_content)

def main():
    """
    Główny potok wykonawczy (Pipeline):
    1. Pobiera dane.
    2. Przygotowuje dataset.
    3. Tworzy plik konfiguracyjny.
    4. Uruchamia trening YOLOv8n.
    5. Eksportuje najlepszy model do głównego folderu.
    """
    download_dataset()
    convert_to_yolo_format()
    create_yaml_config()

    print("Starting training for RBC detection...")
    model = YOLO("yolov8n.pt")
    
    # Rozpoczęcie szkolenia
    results = model.train(data="rbc_config.yaml", epochs=10, imgsz=640)

    # Kopiowanie wag po zakończeniu
    best_weight_path = results.save_dir / "weights" / "best.pt"
    if os.path.exists(best_weight_path):
        shutil.copy(best_weight_path, "rbc_model.pt")
        print(f"\nSUCCESS: Model saved as 'rbc_model.pt'. You can now run the GUI.")
    else:
        print("Warning: Could not find best.pt to copy.")

if __name__ == "__main__":
    main()