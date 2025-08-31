# Clasificador_de_objetos_cifar10


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Cargar dataset CIFAR-10
(imagenes_entrenamiento, etiquetas_entrenamiento), (imagenes_verificacion, etiquetas_verificacion) = keras.datasets.cifar10.load_data()

# Normalización de imágenes
imagenes_entrenamiento = imagenes_entrenamiento / 255.0
imagenes_verificacion = imagenes_verificacion / 255.0

# Nombres de las clases
nombres_clases = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                 'dog', 'frog', 'horse', 'ship', 'truck']

# Función para mostrar imágenes de ejemplo

def mostrar():
  plt.figure(figsize=(5,5))
  for i in range(10):
    plt.subplot(4,4,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(imagenes_entrenamiento[i], cmap=plt.cm.binary)
    plt.xlabel(nombres_clases[etiquetas_entrenamiento[i][0]])
  plt.show()
mostrar()

# Configuración de aumento de datos
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1
)
datagen.fit(imagenes_entrenamiento)

# Creación del modelo convolucional

capa = keras.layers
modelo = keras.models.Sequential()

# Bloque 1
modelo.add(capa.Conv2D(64, (3,3), padding='same', activation='relu', input_shape=(32,32,3),
                         kernel_regularizer=regularizers.l2(1e-4)))
modelo.add(capa.BatchNormalization())
modelo.add(capa.Conv2D(64, (3,3), padding='same', activation='relu',
                         kernel_regularizer=regularizers.l2(1e-4)))
modelo.add(capa.BatchNormalization())
modelo.add(capa.MaxPool2D(2,2))
modelo.add(capa.Dropout(0.3))

# Bloque 2
modelo.add(capa.Conv2D(128, (3,3), padding='same', activation='relu',
                         kernel_regularizer=regularizers.l2(1e-4)))
modelo.add(capa.BatchNormalization())
modelo.add(capa.Conv2D(128, (3,3), padding='same', activation='relu',
                         kernel_regularizer=regularizers.l2(1e-4)))
modelo.add(capa.BatchNormalization())
modelo.add(capa.MaxPool2D(2,2))
modelo.add(capa.Dropout(0.4))

# Bloque 3
modelo.add(capa.Conv2D(256, (3,3), padding='same', activation='relu',
                         kernel_regularizer=regularizers.l2(1e-4)))
modelo.add(capa.BatchNormalization())
modelo.add(capa.Conv2D(256, (3,3), padding='same', activation='relu',
                         kernel_regularizer=regularizers.l2(1e-4)))
modelo.add(capa.BatchNormalization())
modelo.add(capa.MaxPool2D(2,2))
modelo.add(capa.Dropout(0.5))

# Clasificador
modelo.add(capa.Flatten())
modelo.add(capa.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(1e-4)))
modelo.add(capa.BatchNormalization())
modelo.add(capa.Dropout(0.5))
modelo.add(capa.Dense(10))

modelo.summary()

# Optimizador con programación de tasa de aprendizaje
initial_learning_rate = 0.001
lr_schedule = keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate,
    decay_steps=100000,
    decay_rate=0.96,
    staircase=True)

optimizer = keras.optimizers.Adam(learning_rate=lr_schedule)

# Compilación del modelo
modelo.compile(optimizer=optimizer,
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])


# Entrenamiento con aumento de datos
history = modelo.fit(datagen.flow(imagenes_entrenamiento, etiquetas_entrenamiento, batch_size=128),
                    epochs=50,
                    validation_data=(imagenes_verificacion, etiquetas_verificacion)
                    )
modelo.evaluate(imagenes_verificacion, etiquetas_verificacion,
                batch_size=64)

modelo.save('modelo_entrenado_cifar10.h5')

# Descargar el archivo a tu computadora
from google.colab import files
files.download('modelo_entrenado_cifar10.h5')

from google.colab import files
from tensorflow.keras.models import load_model

# CIFAR-10 clases
nombres_clases = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                  'dog', 'frog', 'horse', 'ship', 'truck']

# 1. Subir modelo .h5
print("Subí tu modelo .h5")
uploaded_model = files.upload()

for nombre_archivo in uploaded_model.keys():
    modelo = load_model(nombre_archivo)
    print(f"✅ Modelo cargado: {nombre_archivo}")

print("\nSubí una imagen para clasificar (32x32 ideal)")
uploaded_img = files.upload()

for nombre_imagen in uploaded_img.keys():
    # Procesar la imagen
    img = Image.open(nombre_imagen).resize((32, 32))
    img_array = np.array(img) / 255.0  # Normalizar

    # Convertir a RGB si es necesario
    if len(img_array.shape) == 2:
        img_array = np.stack((img_array,) * 3, axis=-1)

    if img_array.shape != (32, 32, 3):
        img_array = img_array[:, :, :3]

    # Preparar para predecir
    img_array = np.expand_dims(img_array, axis=0)

    # Predicción
    predicciones = modelo.predict(img_array)
    clase_predicha = np.argmax(predicciones)
    confianza = np.max(tf.nn.softmax(predicciones)) * 100

    # Mostrar resultado con condición de confianza
    plt.imshow(img)
    plt.axis('off')
    if confianza >= 80:
        plt.title(f'Predicción: {nombres_clases[clase_predicha]} ({confianza:.2f}%)')
    else:
        plt.title("No poseemos certezas sobre la clase del elemento introducido")
    plt.show()
