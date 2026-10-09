import cv2

imagen = cv2.imread('rostros2.jpg')
clasificador_cara = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
imagen_gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
caras = clasificador_cara.detectMultiScale(imagen_gris, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
for (x, y, w, h) in caras:
    cv2.rectangle(imagen, (x, y), (x + w, y + h), (0, 255, 0), 2)
cv2.imshow('Detección de Caras', imagen)
cv2.waitKey(0)
cv2.destroyAllWindows()