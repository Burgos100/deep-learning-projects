import numpy as np

#numpy para el manejo de arrays
from keras.models import Sequential
from tensorflow.keras.layers import Dense
from keras.models import model_from_json
#Keras importamos el tipo de modelo Sequential y el tipo de capa Dense que es la “normal”.

# cargamos las 4 combinaciones de las compuertas XOR
#arreglo de entrada
training_data = np.array([[0,0],[0,1],[1,0],[1,1]], "float32")
#arreglo de salida
# y estos son los resultados que se obtienen, en el mismo orden
target_data = np.array([[0],[1],[1],[0]], "float32")

modelo = Sequential()
modelo.add(Dense(16, input_dim=2, activation='relu'))
modelo.add(Dense(1, activation='sigmoid'))

modelo.compile(loss='mean_squared_error',
              optimizer='adam',
              metrics=['binary_accuracy'])

modelo.fit(training_data, target_data, epochs=1000)

# evaluamos el modelo
scores = modelo.evaluate(training_data, target_data)

print("\n%s: %.2f%%" % (modelo.metrics_names[1], scores[1]*100))
#print (modelo.predict(training_data).round())


# serializar el modelo a JSON
modelo_json = modelo.to_json()
with open("modelo.json", "w") as json_file:
    json_file.write(modelo_json)
# serializar los pesos a HDF5
modelo.save_weights("modelo.h5")
print("Modelo Guardado!")
 
# mas tarde...
 
# cargar json y crear el modelo
json_file = open('modelo.json', 'r')
loaded_modelo_json = json_file.read()
json_file.close()
loaded_model = model_from_json(loaded_modelo_json)
# cargar pesos al nuevo modelo
loaded_model.load_weights("modelo.h5")
print("Cargado modelo desde disco.")
 
# Compilar modelo cargado y listo para usar.
loaded_model.compile(loss='mean_squared_error', optimizer='adam', metrics=['binary_accuracy'])
loaded_model.predict()
loaded_model.fit(training_data, target_data, epochs=1000)

# evaluamos el modelo
scores = loaded_model.evaluate(training_data, target_data)
print("\n%s: %.2f%%" % (loaded_model.metrics_names[1], scores[1]*100))
print (loaded_model.predict(training_data).round())