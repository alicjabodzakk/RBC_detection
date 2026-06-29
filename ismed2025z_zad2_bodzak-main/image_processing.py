import cv2
import os
from ultralytics import YOLO

# Globalna zmienna przechowująca instancję modelu w pamięci (Lazy Loading)
model = None

def load_model():
    """
    Inicjalizuje i wczytuje model YOLOv8 z pliku rbc_model.pt.
    
    Funkcja implementuje wzorzec Singleton, model jest ładowany 
    tylko raz przy pierwszym wywołaniu, a następnie przechowywany w zmiennej globalnej, 
    co znacznie przyspiesza wielokrotną detekcję.

    Returns:
        ultralytics.YOLO | None: Obiekt modelu YOLO, jeśli plik istnieje; 
        w przeciwnym razie None.
    """
    global model
    model_path = "rbc_model.pt"

    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Please run train_rbc.py first.")
        return None

    if model is None:
        print(f"Loading model from {model_path}...")
        model = YOLO(model_path)
    return model

def detect_erythrocytes(image):
    """
    Przeprowadza detekcję krwinek czerwonych (RBC) na podanym obrazie.

    Proces obejmuje:
    1. Sprawdzenie dostępności modelu.
    2. Predykcję obiektów przy progu ufności (confidence) 0.25.
    3. Zliczenie wykrytych ramek otaczających (bounding boxes).
    4. Nałożenie wizualizacji detekcji na obraz wejściowy.

    Args:
        Obraz wejściowy w formacie OpenCV (BGR).

    Returns:
            - count (int): Liczba wykrytych erytrocytów.
            - result_img: Obraz z naniesionymi ramkami i etykietami.
    """
    current_model = load_model()
    
    if current_model is None:
        return 0, image

    # Wykonanie predykcji
    results = current_model.predict(image, conf=0.25)
    
    # Wyciągnięcie wyników dla pierwszego obrazu (batch size = 1)
    result = results[0]
    
    # Zliczenie wystąpień i wygenerowanie obrazu wynikowego
    count = len(result.boxes)
    result_img = result.plot()

    return count, result_img