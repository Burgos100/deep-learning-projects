# Deep learning: ejercicios

Ejercicios en Python de autómatas celulares, aprendizaje automático, redes neuronales y visión por computador.

| Ejercicio | Qué hace | Necesita |
|---|---|---|
| [Peces y tiburones](automatas_celulares/predador_presa/peces_tiburones.py) | Simula una generación de un océano con presas y depredadores | `numpy` |
| [Propagación de rumores](automatas_celulares/propagacion_rumores/rumores.py) | Simulador con ventana: ignorantes, propagadores, conocedores, escépticos y defensores | `numpy` |
| [Neurona de McCulloch-Pitts](machine_learning/neurona_mcculloch_pitts/mp_neuron_diabetes.py) | Clasifica casos de diabetes con el conjunto Pima Indians, que descarga de OpenML | `numpy pandas scikit-learn` |
| [Guardar un modelo](redes_neuronales/serializacion_modelo/serializarModelo.py) | Entrena una red para XOR y guarda su estructura y sus pesos | `numpy tensorflow` |
| [Detección de rostros](vision_computacional/deteccion_rostros/vision-rostros.py) | Marca las caras de una imagen con un clasificador Haar | `opencv-python` |

## Cómo ejecutarlos

Instala lo que pide el ejercicio y ejecútalo desde su carpeta, porque algunos leen archivos que están al lado:

```powershell
pip install opencv-python
cd vision_computacional/deteccion_rostros
python vision-rostros.py
```
