import os
import numpy as np
import requests
from PIL import Image
from io import BytesIO

# python3 progetto_modelswapping.py

# 1. Modifica delle importazioni e funzioni di preprocessamento di MobileNet per passare a VGG16
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image

# 3. Cambio dell'Immagine
IMMAGINE_URL = "https://www.africarivista.it/wp-content/uploads/2019/04/elefante_africano_in_arrivo_HD.jpg"

def scarica_immagine(url):
    print("Scaricamento dell'immagine in corso...")
    response = requests.get(url)
    img = Image.open(BytesIO(response.content)).convert('RGB')
    return img

def main():
    img = scarica_immagine(IMMAGINE_URL)
    # Ridimensionamento a 224x224
    img = img.resize((224, 224))
    # Conversione dell'immagine in array NumPy
    x = image.img_to_array(img)
    # Aggiunta di una dimensione per creare il "batch" (da 224,224,3 a 1,224,224,3)
    x = np.expand_dims(x, axis=0)
    # Preprocessing specifico per VGG16
    x = preprocess_input(x)
    # 2. Sostituzione del Modello
    print("Caricamento del modello VGG16...")
    model = VGG16(weights='imagenet', include_top=True)
    
    # Esecuzione della predizione
    print("Esecuzione della predizione...")
    preds = model.predict(x)
    
    # 4. Espansione dei Risultati
    print("\nRisultati della Classificazione (Top-5):")
    risultati = decode_predictions(preds, top=5)[0]
    
    for i, (id_classe, nome_classe, probabilita) in enumerate(risultati):
        print(f"{i + 1}. {nome_classe}: {probabilita * 100:.2f}%")

if __name__ == "__main__":
    main()