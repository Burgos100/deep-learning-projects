import numpy as np
import random

def inicializar_oceano(filas, columnas):
    """
    Crea la matriz inicial.
    Los valores absolutos indicarán la edad.
    1 = Pez (edad 1), -1 = Tiburón (edad 1), 0 = Vacío.
    """
    estados = [1, -1, 0]
    probabilidades = [0.50, 0.25, 0.25]
    matriz = np.random.choice(estados, size=(filas, columnas), p=probabilidades)
    return matriz

def contar_vecinos(matriz, fila, col):
    """
    Cuenta los vecinos en las 8 direcciones alrededor de una celda.
    Utiliza bordes que se conectan (módulo %).
    """
    filas, columnas = matriz.shape
    peces = 0
    tiburones = 0
    peces_reproductores = 0
    tiburones_reproductores = 0

    direcciones = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
    
    for df, dc in direcciones:
        f_vecino = (fila + df) % filas
        c_vecino = (col + dc) % columnas
        valor_vecino = matriz[f_vecino, c_vecino]
        
        if valor_vecino > 0: # Es un pez
            peces += 1
            if valor_vecino >= 2: # Edad de reproducción pez >= 2
                peces_reproductores += 1
        elif valor_vecino < 0: # Es un tiburón
            tiburones += 1
            if abs(valor_vecino) >= 3: # Edad de reproducción tiburón >= 3
                tiburones_reproductores += 1
                
    return peces, tiburones, peces_reproductores, tiburones_reproductores

def siguiente_generacion(matriz):
    """
    Aplica TODAS las reglas (12 reglas del PDF) a cada celda 
    para calcular la siguiente generación.
    """
    filas, columnas = matriz.shape
    nueva_matriz = np.copy(matriz)
    
    for f in range(filas):
        for c in range(columnas):
            estado_actual = matriz[f, c]
            peces, tiburones, peces_rep, tiburones_rep = contar_vecinos(matriz, f, c)
            
            # ==========================================
            # REGLAS PARA LA CELDA VACÍA (REPRODUCCIÓN)
            # ==========================================
            if estado_actual == 0:
                # Regla de reproducción de peces
                if peces >= 4 and peces_rep >= 3 and tiburones < 4:
                    nueva_matriz[f, c] = 1 # Nace un pez bebé
                
                # Regla de reproducción de tiburones
                elif tiburones >= 4 and tiburones_rep >= 3 and peces < 4:
                    nueva_matriz[f, c] = -1 # Nace un tiburón bebé
            
            # ==========================================
            # REGLAS PARA LOS PECES
            # ==========================================
            elif estado_actual > 0:
                edad = estado_actual
                
                # Muerte por vejez (vive 10 generaciones)
                if edad >= 10:
                    nueva_matriz[f, c] = 0
                # Muerte por depredador (comida del tiburón)
                elif tiburones >= 5:
                    nueva_matriz[f, c] = 0
                # Muerte por sobrepoblación
                elif peces == 8:
                    nueva_matriz[f, c] = 0
                # Si sobrevive, envejece
                else:
                    nueva_matriz[f, c] = edad + 1
                    
            # ==========================================
            # REGLAS PARA LOS TIBURONES
            # ==========================================
            elif estado_actual < 0:
                edad = abs(estado_actual)
                
                # Muerte por vejez (vive 20 generaciones)
                if edad >= 20:
                    nueva_matriz[f, c] = 0
                # Muerte por inanición (hambre)
                elif tiburones >= 6 and peces == 0:
                    nueva_matriz[f, c] = 0
                # Muerte aleatoria (probabilidad de 1/32)
                elif random.random() < (1.0/32.0):
                    nueva_matriz[f, c] = 0
                # Si sobrevive, envejece (restamos 1 porque son negativos)
                else:
                    nueva_matriz[f, c] = estado_actual - 1

    return nueva_matriz

if __name__ == "__main__":
    filas = 2000
    columnas = 2000
    oceano = inicializar_oceano(filas, columnas)

    print("--- GENERACIÓN 0 (INICIAL) ---")
    print("Iniciando con 50% peces (1), 25% tiburones (-1) y 25% vacías (0)")
    print(oceano)
    
    # Procesamos 1 generación
    oceano_gen1 = siguiente_generacion(oceano)
    
    print("\n--- GENERACIÓN 1 (CON TODAS LAS REGLAS) ---")
    print(oceano_gen1)
