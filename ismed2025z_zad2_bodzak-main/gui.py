import cv2
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog
from image_processing import detect_erythrocytes

class MainWindow:
    """
    Główna klasa aplikacji GUI obsługująca interfejs użytkownika.
    
    Odpowiada za renderowanie okna, obsługę zdarzeń przycisków oraz 
    wyświetlanie wyników analizy obrazu mikroskopowego.
    """

    def __init__(self):
        """
        Inicjalizuje główne okno aplikacji, konfiguruje widgety i układa je w siatce.
        """
        self.window = tk.Tk()
        self.window.title('Aplikacja do zliczania erytrocytów')
        self.window.geometry('600x250')

        # Nagłówek aplikacji
        self.title_label = ttk.Label(
            master=self.window, 
            text='Zliczanie erytrocytów w mikroskopowych obrazach krwi', 
            font='Arial 18 bold'
        )
        self.title_label.pack(pady=10)

        # Kontener na przyciski sterujące
        self.button_frame = ttk.Frame(self.window)
        self.button_frame.pack(pady=10)

        self.load_btn = ttk.Button(self.button_frame, text="Wczytaj obraz", command=self.load_image)
        self.load_btn.pack(side="left", padx=5)

        self.process_btn = ttk.Button(self.button_frame, text="Zlicz erytrocyty", command=self.process_image)
        self.process_btn.pack(side="left", padx=5)

        self.contour_btn = ttk.Button(
            self.button_frame,
            text="Wyświetl obraz",
            command=self.show_picture
        )
        self.contour_btn.pack(side="left", padx=5)

        # Informacja o stanie pliku
        self.image_label = ttk.Label(self.window, text="Nie wczytano żadnego obrazu")
        self.image_label.pack(expand=True)

        # Wyświetlanie wyniku liczbowego
        self.result_label = ttk.Label(self.window, text="Wynik: -", font="Arial 14")
        self.result_label.pack(pady=20)

        self.image = None

    def load_image(self):
        """
        Otwiera systemowe okno wyboru pliku i wczytuje obraz do pamięci.
        
        Ustawia domyślną ścieżkę na folder zbioru danych BCCD. Obraz jest 
        wczytywany za pomocą OpenCV i przechowywany w atrybucie self.image.
        """
        path = filedialog.askopenfilename(
            title="Wybierz obraz z bazy danych",
            initialdir="BCCD_Dataset/BCCD/JPEGImages",
            filetypes=[("Pliki graficzne", "*.png *.jpg *.jpeg")]
        )
        if path:
            print(f"Wybrano plik: {path}")
            self.image = cv2.imread(path)
            if self.image is not None:
                self.image_label.config(text=f"Wczytano obraz: {path.split('/')[-1]}")
            else:
                self.image_label.config(text="Błąd: nie udało się wczytać obrazu.")

    def show_picture(self):
        """
        Uruchamia detekcję i wyświetla wynik wizualny w nowym oknie.
        
        Metoda konwertuje obraz z formatu BGR (OpenCV) na RGB (PIL/Tkinter) 
        oraz zapobiega usunięciu obrazu z pamięci przez przypisanie referencji 
        do obiektu label.image.
        """
        if self.image is None:
            print("Najpierw wybierz obraz")
            return

        count, contour_img = detect_erythrocytes(self.image)

        # Konwersja kolorów dla potrzeb wyświetlania w GUI (Tkinter nie wspiera BGR)
        contour_img = cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB)
        im_pil = Image.fromarray(contour_img)
        im_tk = ImageTk.PhotoImage(im_pil)

        # Tworzenie wyskakującego okna (TopLevel)
        win = tk.Toplevel(self.window)
        win.title("Kontury erytrocytów")
        label = tk.Label(win, image=im_tk)
        label.image = im_tk  # Ważne: utrzymanie referencji
        label.pack()

    def process_image(self):
        """
        Wywołuje model detekcji i aktualizuje etykietę tekstową wynikiem zliczenia.
        
        Nie wyświetla obrazu, aktualizuje jedynie główny interfejs o liczbę 
        wykrytych obiektów.
        """
        if self.image is None:
            self.result_label.config(text="Wynik: brak obrazu")
            return

        count, _ = detect_erythrocytes(self.image)
        self.result_label.config(text=f"Wynik: {count} erytrocytów")

    def run(self):
        """
        Uruchamia główną pętlę zdarzeń Tkinter (event loop).
        """
        self.window.mainloop()