
class DataProcessor:
    def __init__(self, data_name):
        self.data_name = data_name

    def show_info(self):
        print(f"Procesing data named {self.data_name}")

    def process(self):
        print("Inizializing data processing...")

class ImageProcessor(DataProcessor):
    def __init__(self, data_name, resolution):
        super().__init__(data_name)
        self.resolution = resolution

    def process(self):
        print(f"Redimentioning image to {self.resolution} and transforing to tensor...")

class TextProcessor(DataProcessor):
    def __init__(self, data_name, lenguage):
        super().__init__(data_name)
        self.lenguage = lenguage

    def process(self):
        print(f"Tokenizando text in {self.lenguage} for AI model") 


# --- PRUEBA DE POLIMORFISMO ---
# Creamos una lista con tus procesadores
procesadores = [
    ImageProcessor("Satellite_Img_01", "1080p"),
    TextProcessor("Chatbot_Logs", "Spanish")
]

for p in procesadores:
    p.show_info() # Llama al método del padre
    p.process()   # Llama al método específico de la hija (Polimorfismo)

