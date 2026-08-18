import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import random


# ============================================================
# ESTADOS DEL AUTÓMATA CELULAR
# ============================================================

IGNORANTE = 0
PROPAGADOR = 1
CONOCEDOR = 2
ESCEPTICO = 3
DEFENSOR = 4


NOMBRES = {
    IGNORANTE: "Ignorante",
    PROPAGADOR: "Propagador",
    CONOCEDOR: "Conocedor",
    ESCEPTICO: "Escéptico",
    DEFENSOR: "Defensor"
}


COLORES = {
    IGNORANTE: "#E5E7EB",
    PROPAGADOR: "#EF4444",
    CONOCEDOR: "#3B82F6",
    ESCEPTICO: "#FACC15",
    DEFENSOR: "#22C55E"
}


class RumoresApp:

    # ========================================================
    # CONFIGURACIÓN GENERAL DEL MODELO
    # ========================================================

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Propagación de Rumores / Desinformación"
        )

        # ----------------------------------------------------
        # IMPORTANTE:
        # Permitimos maximizar y redimensionar la ventana.
        # ----------------------------------------------------

        self.root.resizable(
            True,
            True
        )

        # Tamaño mínimo para evitar que los controles
        # se deformen demasiado.
        self.root.minsize(
            1000,
            700
        )

        # ----------------------------------------------------
        # MATRIZ
        # ----------------------------------------------------

        self.filas = 40
        self.columnas = 40

        self.total_personas = (
            self.filas
            * self.columnas
        )

        self.tamano_celda = 14


        # ----------------------------------------------------
        # PARÁMETROS DE LAS REGLAS
        # ----------------------------------------------------

        # Regla 1
        self.prob_creer_rumor = 0.50

        # Regla 2
        self.prob_volverse_esceptico = 0.40

        # Regla 3
        self.tiempo_max_propagacion = 8


        # ----------------------------------------------------
        # CONTROL DE LA SIMULACIÓN
        # ----------------------------------------------------

        self.generacion = 0
        self.ejecutando = False


        # ----------------------------------------------------
        # MATRIZ PRINCIPAL
        # ----------------------------------------------------

        self.matriz = np.zeros(
            (
                self.filas,
                self.columnas
            ),
            dtype=int
        )


        # ----------------------------------------------------
        # MATRIZ AUXILIAR
        #
        # Guarda cuántas generaciones lleva una persona
        # propagando el rumor.
        # ----------------------------------------------------

        self.tiempo_estado = np.zeros(
            (
                self.filas,
                self.columnas
            ),
            dtype=int
        )


        # ----------------------------------------------------
        # La interfaz se define AL FINAL DEL ARCHIVO.
        # ----------------------------------------------------

        self.configurar_estilos()
        self.crear_interfaz()

        self.crear_poblacion()


    # ========================================================
    # ========================================================
    #
    #          PARTE 1: LÓGICA Y ALGORITMOS
    #
    # ========================================================
    # ========================================================


    # ========================================================
    # ALGORITMO 1:
    # CREAR MATRIZ A PARTIR DE CANTIDADES
    # ========================================================

    def generar_matriz(
        self,
        cantidades
    ):

        poblacion = []

        # Por cada estado agregamos la cantidad
        # correspondiente a la lista.
        for estado, cantidad in cantidades.items():

            poblacion.extend(
                [estado] * cantidad
            )


        # Mezclamos todas las personas.
        random.shuffle(
            poblacion
        )


        # Convertimos la lista a matriz 40 x 40.
        matriz = np.array(
            poblacion,
            dtype=int
        ).reshape(
            self.filas,
            self.columnas
        )

        return matriz


    # ========================================================
    # ALGORITMO 2:
    # VECINDAD DE MOORE
    # ========================================================

    def obtener_vecinos(
        self,
        fila,
        columna
    ):

        vecinos = []

        # ----------------------------------------------------
        # Vecindad de Moore:
        #
        # X X X
        # X C X
        # X X X
        #
        # Se revisan las 8 celdas que rodean a C.
        # ----------------------------------------------------

        for df in [-1, 0, 1]:

            for dc in [-1, 0, 1]:

                # Evitar incluir la propia celda.
                if (
                    df == 0
                    and dc == 0
                ):
                    continue


                nueva_fila = (
                    fila + df
                )

                nueva_columna = (
                    columna + dc
                )


                # Comprobar límites de la matriz.
                if (
                    0 <= nueva_fila < self.filas
                    and
                    0 <= nueva_columna < self.columnas
                ):

                    vecinos.append(
                        self.matriz[
                            nueva_fila,
                            nueva_columna
                        ]
                    )


        return vecinos


    # ========================================================
    # ALGORITMO 3:
    # REGLAS LOCALES DEL AUTÓMATA
    # ========================================================

    def actualizar_modelo(self):

        # ----------------------------------------------------
        # ACTUALIZACIÓN SIMULTÁNEA
        #
        # Nunca modificamos directamente self.matriz
        # mientras estamos calculando la generación.
        # ----------------------------------------------------

        nueva_matriz = (
            self.matriz.copy()
        )

        nuevo_tiempo = (
            self.tiempo_estado.copy()
        )


        # ====================================================
        # RECORRER TODA LA MATRIZ
        # ====================================================

        for fila in range(
            self.filas
        ):

            for columna in range(
                self.columnas
            ):

                estado = self.matriz[
                    fila,
                    columna
                ]


                vecinos = self.obtener_vecinos(
                    fila,
                    columna
                )


                # Solo necesitamos conocer la cantidad
                # de propagadores y defensores vecinos.

                propagadores = vecinos.count(
                    PROPAGADOR
                )

                defensores = vecinos.count(
                    DEFENSOR
                )


                # =================================================
                # ESTADO: IGNORANTE
                # =================================================

                if estado == IGNORANTE:

                    nuevo_tiempo[
                        fila,
                        columna
                    ] = 0


                    # =============================================
                    # REGLA LOCAL 1
                    #
                    # IGNORANTE -> PROPAGADOR
                    # =============================================
                    #
                    # Debe tener por lo menos 2 propagadores
                    # entre sus vecinos.
                    #
                    # Mientras más propagadores existan,
                    # mayor es la probabilidad de creer
                    # el rumor.
                    # =============================================

                    if propagadores >= 2:

                        probabilidad = (
                            self.prob_creer_rumor
                            + propagadores * 0.05
                        )


                        probabilidad = min(
                            probabilidad,
                            0.90
                        )


                        if (
                            random.random()
                            < probabilidad
                        ):

                            nueva_matriz[
                                fila,
                                columna
                            ] = PROPAGADOR


                            nuevo_tiempo[
                                fila,
                                columna
                            ] = 0


                    # =============================================
                    # REGLA LOCAL 2
                    #
                    # IGNORANTE -> ESCÉPTICO
                    # =============================================
                    #
                    # Si existen por lo menos 2 defensores,
                    # puede comenzar a desconfiar del rumor.
                    # =============================================

                    elif defensores >= 2:

                        if (
                            random.random()
                            < self.prob_volverse_esceptico
                        ):

                            nueva_matriz[
                                fila,
                                columna
                            ] = ESCEPTICO


                # =================================================
                # ESTADO: PROPAGADOR
                # =================================================

                elif estado == PROPAGADOR:

                    # Registrar cuánto tiempo lleva
                    # propagando.
                    nuevo_tiempo[
                        fila,
                        columna
                    ] += 1


                    # =============================================
                    # REGLA LOCAL 4
                    #
                    # PROPAGADOR -> ESCÉPTICO
                    # =============================================
                    #
                    # La influencia de por lo menos
                    # 3 defensores puede hacer que
                    # cuestione el rumor.
                    # =============================================

                    if defensores >= 3:

                        probabilidad = (
                            0.30
                            + defensores * 0.08
                        )


                        probabilidad = min(
                            probabilidad,
                            0.95
                        )


                        if (
                            random.random()
                            < probabilidad
                        ):

                            nueva_matriz[
                                fila,
                                columna
                            ] = ESCEPTICO


                            nuevo_tiempo[
                                fila,
                                columna
                            ] = 0


                    # =============================================
                    # REGLA LOCAL 3
                    #
                    # PROPAGADOR -> CONOCEDOR
                    # =============================================
                    #
                    # Después de 8 generaciones,
                    # deja de propagar el rumor.
                    # =============================================

                    elif (
                        nuevo_tiempo[
                            fila,
                            columna
                        ]
                        >= self.tiempo_max_propagacion
                    ):

                        nueva_matriz[
                            fila,
                            columna
                        ] = CONOCEDOR


                        nuevo_tiempo[
                            fila,
                            columna
                        ] = 0


                # =================================================
                # ESTADO: ESCÉPTICO
                # =================================================

                elif estado == ESCEPTICO:

                    nuevo_tiempo[
                        fila,
                        columna
                    ] = 0


                    # =============================================
                    # REGLA LOCAL 6
                    #
                    # ESCÉPTICO -> PROPAGADOR
                    # =============================================
                    #
                    # Una presión social muy fuerte,
                    # representada por 5 o más propagadores,
                    # puede hacer que el escéptico crea
                    # finalmente el rumor.
                    # =============================================

                    if propagadores >= 5:

                        if (
                            random.random()
                            < 0.30
                        ):

                            nueva_matriz[
                                fila,
                                columna
                            ] = PROPAGADOR


                            nuevo_tiempo[
                                fila,
                                columna
                            ] = 0


                    # =============================================
                    # REGLA LOCAL 5
                    #
                    # ESCÉPTICO -> DEFENSOR
                    # =============================================
                    #
                    # Si tiene 3 o más defensores cerca,
                    # puede convertirse también en defensor.
                    # =============================================

                    elif defensores >= 3:

                        if (
                            random.random()
                            < 0.45
                        ):

                            nueva_matriz[
                                fila,
                                columna
                            ] = DEFENSOR


                # =================================================
                # ESTADO: CONOCEDOR
                # =================================================

                elif estado == CONOCEDOR:

                    # Estado estable.
                    nuevo_tiempo[
                        fila,
                        columna
                    ] = 0


                # =================================================
                # ESTADO: DEFENSOR
                # =================================================

                elif estado == DEFENSOR:

                    # Estado estable.
                    nuevo_tiempo[
                        fila,
                        columna
                    ] = 0


        # ====================================================
        # FINAL DE LA GENERACIÓN
        #
        # Aquí recién reemplazamos la matriz anterior.
        # ====================================================

        self.matriz = nueva_matriz

        self.tiempo_estado = (
            nuevo_tiempo
        )

        self.generacion += 1


    # ========================================================
    # ALGORITMO 4:
    # CONTAR ESTADOS
    # ========================================================

    def obtener_estadisticas(self):

        estadisticas = {}

        for estado in [
            IGNORANTE,
            PROPAGADOR,
            CONOCEDOR,
            ESCEPTICO,
            DEFENSOR
        ]:

            cantidad = int(
                np.sum(
                    self.matriz == estado
                )
            )


            porcentaje = (
                cantidad
                / self.total_personas
                * 100
            )


            estadisticas[
                estado
            ] = (
                cantidad,
                porcentaje
            )


        return estadisticas


    # ========================================================
    # ========================================================
    #
    #           PARTE 2: CONTROL DEL PROGRAMA
    #
    # ========================================================
    # ========================================================


    # ========================================================
    # CREAR POBLACIÓN DESDE LOS CAMPOS
    # ========================================================

    def crear_poblacion(self):

        try:

            cantidades = {

                IGNORANTE:
                    self.var_ignorantes.get(),

                PROPAGADOR:
                    self.var_propagadores.get(),

                CONOCEDOR:
                    self.var_conocedores.get(),

                ESCEPTICO:
                    self.var_escepticos.get(),

                DEFENSOR:
                    self.var_defensores.get()
            }

        except tk.TclError:

            messagebox.showerror(
                "Error",
                "Todas las cantidades deben ser números enteros."
            )

            return


        # ----------------------------------------------------
        # VALIDACIÓN
        # ----------------------------------------------------

        if any(
            cantidad < 0
            for cantidad in cantidades.values()
        ):

            messagebox.showerror(
                "Configuración inválida",
                "Las cantidades no pueden ser negativas."
            )

            return


        total = sum(
            cantidades.values()
        )


        if total != self.total_personas:

            messagebox.showwarning(
                "Población incorrecta",
                (
                    f"La matriz contiene "
                    f"{self.total_personas} personas.\n\n"
                    f"Actualmente ingresaste "
                    f"{total}."
                )
            )

            return


        # Detener simulación actual.
        self.ejecutando = False
        self.generacion = 0


        # Utilizamos el algoritmo definido anteriormente.
        self.matriz = self.generar_matriz(
            cantidades
        )


        self.tiempo_estado.fill(
            0
        )


        self.actualizar_indicador_estado(
            False
        )

        self.dibujar()


    # ========================================================
    # DISTRIBUCIÓN ALEATORIA
    # ========================================================

    def distribucion_aleatoria(self):

        propagadores = random.randint(
            40,
            120
        )

        defensores = random.randint(
            40,
            150
        )

        escepticos = random.randint(
            100,
            250
        )

        conocedores = random.randint(
            0,
            80
        )


        ignorantes = (
            self.total_personas
            - propagadores
            - defensores
            - escepticos
            - conocedores
        )


        self.var_ignorantes.set(
            ignorantes
        )

        self.var_propagadores.set(
            propagadores
        )

        self.var_conocedores.set(
            conocedores
        )

        self.var_escepticos.set(
            escepticos
        )

        self.var_defensores.set(
            defensores
        )


        self.crear_poblacion()


    # ========================================================
    # AVANZAR UNA GENERACIÓN
    # ========================================================

    def paso(self):

        self.actualizar_modelo()

        self.dibujar()


    # ========================================================
    # INICIAR SIMULACIÓN
    # ========================================================

    def iniciar(self):

        if not self.ejecutando:

            self.ejecutando = True

            self.actualizar_indicador_estado(
                True
            )

            self.ciclo_automatico()


    # ========================================================
    # CICLO AUTOMÁTICO
    # ========================================================

    def ciclo_automatico(self):

        if self.ejecutando:

            self.paso()


            self.root.after(
                self.velocidad.get(),
                self.ciclo_automatico
            )


    # ========================================================
    # PAUSAR
    # ========================================================

    def pausar(self):

        self.ejecutando = False

        self.actualizar_indicador_estado(
            False
        )


    # ========================================================
    # REINICIAR
    # ========================================================

    def reiniciar(self):

        self.ejecutando = False

        self.generacion = 0

        self.actualizar_indicador_estado(
            False
        )

        self.crear_poblacion()


    # ========================================================
    # CAMBIAR ESTADO MEDIANTE CLIC
    # ========================================================

    def modificar_celda(
        self,
        evento
    ):

        columna = (
            evento.x
            // self.tamano_celda
        )

        fila = (
            evento.y
            // self.tamano_celda
        )


        if (
            0 <= fila < self.filas
            and
            0 <= columna < self.columnas
        ):

            estado_actual = (
                self.matriz[
                    fila,
                    columna
                ]
            )


            nuevo_estado = (
                estado_actual + 1
            ) % 5


            self.matriz[
                fila,
                columna
            ] = nuevo_estado


            self.tiempo_estado[
                fila,
                columna
            ] = 0


            self.dibujar()


    # ========================================================
    # ========================================================
    #
    #          PARTE 3: INTERFAZ Y CÓDIGO VISUAL
    #
    #   Desde este punto hacia abajo no se encuentran
    #   las reglas del autómata celular.
    #
    #   Estas funciones solamente muestran gráficamente
    #   la información calculada anteriormente.
    #
    # ========================================================
    # ========================================================


    # ========================================================
    # ESTILOS
    # ========================================================

    def configurar_estilos(self):

        self.root.configure(
            bg="#F3F4F6"
        )


        estilo = ttk.Style()

        try:
            estilo.theme_use(
                "clam"
            )
        except tk.TclError:
            pass


        estilo.configure(
            "TFrame",
            background="#F3F4F6"
        )


        estilo.configure(
            "Card.TFrame",
            background="white"
        )


        estilo.configure(
            "Titulo.TLabel",
            font=(
                "Segoe UI",
                19,
                "bold"
            ),
            background="#F3F4F6",
            foreground="#111827"
        )


        estilo.configure(
            "Subtitulo.TLabel",
            font=(
                "Segoe UI",
                10
            ),
            background="#F3F4F6",
            foreground="#6B7280"
        )


        estilo.configure(
            "CardTitulo.TLabel",
            font=(
                "Segoe UI",
                11,
                "bold"
            ),
            background="white",
            foreground="#111827"
        )


        estilo.configure(
            "CardTexto.TLabel",
            font=(
                "Segoe UI",
                9
            ),
            background="white",
            foreground="#4B5563"
        )


        estilo.configure(
            "Accion.TButton",
            font=(
                "Segoe UI",
                10,
                "bold"
            ),
            padding=7
        )


        estilo.configure(
            "Secundario.TButton",
            font=(
                "Segoe UI",
                9
            ),
            padding=6
        )


    # ========================================================
    # CREAR INTERFAZ
    # ========================================================

    def crear_interfaz(self):

        # ----------------------------------------------------
        # CONTENEDOR PRINCIPAL
        # ----------------------------------------------------

        self.principal = ttk.Frame(
            self.root
        )

        self.principal.pack(
            fill="both",
            expand=True,
            padx=18,
            pady=15
        )


        # ----------------------------------------------------
        # ENCABEZADO
        # ----------------------------------------------------

        encabezado = ttk.Frame(
            self.principal
        )

        encabezado.pack(
            fill="x",
            pady=(
                0,
                12
            )
        )


        ttk.Label(
            encabezado,
            text=(
                "Propagación de Rumores "
                "y Desinformación"
            ),
            style="Titulo.TLabel"
        ).pack(
            anchor="w"
        )


        ttk.Label(
            encabezado,
            text=(
                "Autómata celular · "
                "Vecindad de Moore · "
                "Modelo de interacción social"
            ),
            style="Subtitulo.TLabel"
        ).pack(
            anchor="w"
        )


        # ----------------------------------------------------
        # CONTENIDO CENTRAL
        # ----------------------------------------------------

        contenido = ttk.Frame(
            self.principal
        )

        contenido.pack(
            fill="both",
            expand=True
        )


        contenido.columnconfigure(
            0,
            weight=1
        )

        contenido.columnconfigure(
            1,
            weight=0
        )

        contenido.rowconfigure(
            0,
            weight=1
        )


        # ====================================================
        # COLUMNA IZQUIERDA
        # ====================================================

        zona_simulacion = ttk.Frame(
            contenido,
            style="Card.TFrame"
        )

        zona_simulacion.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(
                0,
                15
            )
        )


        # ----------------------------------------------------
        # INFORMACIÓN SUPERIOR
        # ----------------------------------------------------

        barra_superior = tk.Frame(
            zona_simulacion,
            bg="white"
        )

        barra_superior.pack(
            fill="x",
            padx=12,
            pady=(
                10,
                8
            )
        )


        self.label_generacion = tk.Label(
            barra_superior,
            text="Generación 0",
            font=(
                "Segoe UI",
                13,
                "bold"
            ),
            bg="white",
            fg="#111827"
        )

        self.label_generacion.pack(
            side="left"
        )


        self.label_estado_simulacion = tk.Label(
            barra_superior,
            text="● Pausada",
            font=(
                "Segoe UI",
                10,
                "bold"
            ),
            bg="white",
            fg="#6B7280"
        )

        self.label_estado_simulacion.pack(
            side="right"
        )


        # ----------------------------------------------------
        # CANVAS
        # ----------------------------------------------------

        ancho = (
            self.columnas
            * self.tamano_celda
        )

        alto = (
            self.filas
            * self.tamano_celda
        )


        contenedor_canvas = tk.Frame(
            zona_simulacion,
            bg="white"
        )

        contenedor_canvas.pack(
            fill="both",
            expand=True,
            padx=12,
            pady=(
                0,
                12
            )
        )


        self.canvas = tk.Canvas(
            contenedor_canvas,
            width=ancho,
            height=alto,
            bg="#FFFFFF",
            highlightthickness=1,
            highlightbackground="#D1D5DB"
        )


        self.canvas.pack(
            anchor="center",
            expand=True
        )


        self.canvas.bind(
            "<Button-1>",
            self.modificar_celda
        )


        # ====================================================
        # COLUMNA DERECHA CON SCROLL
        # ====================================================

        panel_exterior = ttk.Frame(
            contenido
        )

        panel_exterior.grid(
            row=0,
            column=1,
            sticky="ns"
        )


        canvas_panel = tk.Canvas(
            panel_exterior,
            width=335,
            bg="#F3F4F6",
            highlightthickness=0
        )

        scrollbar = ttk.Scrollbar(
            panel_exterior,
            orient="vertical",
            command=canvas_panel.yview
        )


        panel_derecho = ttk.Frame(
            canvas_panel
        )


        panel_derecho.bind(
            "<Configure>",
            lambda evento:
            canvas_panel.configure(
                scrollregion=(
                    canvas_panel.bbox(
                        "all"
                    )
                )
            )
        )


        canvas_panel.create_window(
            (
                0,
                0
            ),
            window=panel_derecho,
            anchor="nw",
            width=315
        )


        canvas_panel.configure(
            yscrollcommand=(
                scrollbar.set
            )
        )


        canvas_panel.pack(
            side="left",
            fill="y"
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )


        # ====================================================
        # POBLACIÓN INICIAL
        # ====================================================

        tarjeta_poblacion = ttk.Frame(
            panel_derecho,
            style="Card.TFrame"
        )

        tarjeta_poblacion.pack(
            fill="x",
            pady=(
                0,
                10
            )
        )


        ttk.Label(
            tarjeta_poblacion,
            text="Población inicial",
            style="CardTitulo.TLabel"
        ).pack(
            anchor="w",
            padx=12,
            pady=(
                10,
                2
            )
        )


        ttk.Label(
            tarjeta_poblacion,
            text=(
                f"Define las "
                f"{self.total_personas} personas "
                f"de la matriz "
                f"{self.filas}×{self.columnas}."
            ),
            style="CardTexto.TLabel"
        ).pack(
            anchor="w",
            padx=12,
            pady=(
                0,
                8
            )
        )


        # ----------------------------------------------------
        # VARIABLES DE CONFIGURACIÓN
        # ----------------------------------------------------

        self.var_ignorantes = tk.IntVar(
            value=1280
        )

        self.var_propagadores = tk.IntVar(
            value=80
        )

        self.var_conocedores = tk.IntVar(
            value=0
        )

        self.var_escepticos = tk.IntVar(
            value=160
        )

        self.var_defensores = tk.IntVar(
            value=80
        )


        self.crear_entrada_estado(
            tarjeta_poblacion,
            "Ignorantes",
            self.var_ignorantes,
            COLORES[IGNORANTE]
        )


        self.crear_entrada_estado(
            tarjeta_poblacion,
            "Propagadores",
            self.var_propagadores,
            COLORES[PROPAGADOR]
        )


        self.crear_entrada_estado(
            tarjeta_poblacion,
            "Conocedores",
            self.var_conocedores,
            COLORES[CONOCEDOR]
        )


        self.crear_entrada_estado(
            tarjeta_poblacion,
            "Escépticos",
            self.var_escepticos,
            COLORES[ESCEPTICO]
        )


        self.crear_entrada_estado(
            tarjeta_poblacion,
            "Defensores",
            self.var_defensores,
            COLORES[DEFENSOR]
        )


        self.label_total_inicial = tk.Label(
            tarjeta_poblacion,
            text="Total: 1600 / 1600",
            font=(
                "Segoe UI",
                9,
                "bold"
            ),
            bg="white",
            fg="#16A34A"
        )

        self.label_total_inicial.pack(
            pady=(
                5,
                8
            )
        )


        variables = [
            self.var_ignorantes,
            self.var_propagadores,
            self.var_conocedores,
            self.var_escepticos,
            self.var_defensores
        ]


        for variable in variables:

            variable.trace_add(
                "write",
                self.actualizar_total_configuracion
            )


        botones_config = ttk.Frame(
            tarjeta_poblacion,
            style="Card.TFrame"
        )

        botones_config.pack(
            padx=10,
            pady=(
                0,
                10
            ),
            fill="x"
        )


        ttk.Button(
            botones_config,
            text="Crear población",
            style="Accion.TButton",
            command=self.crear_poblacion
        ).pack(
            fill="x",
            pady=2
        )


        ttk.Button(
            botones_config,
            text="Distribución aleatoria",
            style="Secundario.TButton",
            command=self.distribucion_aleatoria
        ).pack(
            fill="x",
            pady=2
        )


        # ====================================================
        # CONTROL
        # ====================================================

        tarjeta_control = ttk.Frame(
            panel_derecho,
            style="Card.TFrame"
        )

        tarjeta_control.pack(
            fill="x",
            pady=(
                0,
                10
            )
        )


        ttk.Label(
            tarjeta_control,
            text="Control de simulación",
            style="CardTitulo.TLabel"
        ).pack(
            anchor="w",
            padx=12,
            pady=(
                10,
                8
            )
        )


        fila_botones = ttk.Frame(
            tarjeta_control,
            style="Card.TFrame"
        )

        fila_botones.pack(
            padx=10,
            fill="x"
        )


        ttk.Button(
            fila_botones,
            text="▶ Iniciar",
            style="Accion.TButton",
            command=self.iniciar
        ).grid(
            row=0,
            column=0,
            padx=2,
            pady=2,
            sticky="ew"
        )


        ttk.Button(
            fila_botones,
            text="⏸ Pausar",
            style="Accion.TButton",
            command=self.pausar
        ).grid(
            row=0,
            column=1,
            padx=2,
            pady=2,
            sticky="ew"
        )


        ttk.Button(
            fila_botones,
            text="⏭ Paso",
            style="Accion.TButton",
            command=self.paso
        ).grid(
            row=1,
            column=0,
            padx=2,
            pady=2,
            sticky="ew"
        )


        ttk.Button(
            fila_botones,
            text="↻ Reiniciar",
            style="Accion.TButton",
            command=self.reiniciar
        ).grid(
            row=1,
            column=1,
            padx=2,
            pady=2,
            sticky="ew"
        )


        fila_botones.columnconfigure(
            0,
            weight=1
        )

        fila_botones.columnconfigure(
            1,
            weight=1
        )


        tk.Label(
            tarjeta_control,
            text="Velocidad de simulación",
            bg="white",
            fg="#374151",
            font=(
                "Segoe UI",
                9
            )
        ).pack(
            pady=(
                10,
                0
            )
        )


        self.velocidad = tk.Scale(
            tarjeta_control,
            from_=1000,
            to=50,
            orient="horizontal",
            bg="white",
            highlightthickness=0,
            showvalue=True,
            length=245
        )


        self.velocidad.set(
            300
        )


        self.velocidad.pack(
            pady=(
                0,
                10
            )
        )


        # ====================================================
        # ESTADÍSTICAS
        # ====================================================

        tarjeta_estadisticas = ttk.Frame(
            panel_derecho,
            style="Card.TFrame"
        )

        tarjeta_estadisticas.pack(
            fill="x"
        )


        ttk.Label(
            tarjeta_estadisticas,
            text="Estado de la población",
            style="CardTitulo.TLabel"
        ).pack(
            anchor="w",
            padx=12,
            pady=(
                10,
                8
            )
        )


        self.labels_estadisticas = {}
        self.barras_estadisticas = {}


        for estado in [
            IGNORANTE,
            PROPAGADOR,
            CONOCEDOR,
            ESCEPTICO,
            DEFENSOR
        ]:

            self.crear_fila_estadistica(
                tarjeta_estadisticas,
                estado
            )


        tk.Label(
            tarjeta_estadisticas,
            text=(
                "Haz clic sobre una celda para\n"
                "cambiar manualmente su estado."
            ),
            bg="white",
            fg="#6B7280",
            font=(
                "Segoe UI",
                9
            ),
            justify="left"
        ).pack(
            anchor="w",
            padx=12,
            pady=(
                10,
                12
            )
        )


    # ========================================================
    # CAMPO DE CONFIGURACIÓN
    # ========================================================

    def crear_entrada_estado(
        self,
        padre,
        nombre,
        variable,
        color
    ):

        fila = tk.Frame(
            padre,
            bg="white"
        )

        fila.pack(
            fill="x",
            padx=12,
            pady=2
        )


        indicador = tk.Canvas(
            fila,
            width=13,
            height=13,
            bg="white",
            highlightthickness=0
        )

        indicador.create_rectangle(
            1,
            1,
            12,
            12,
            fill=color,
            outline=color
        )

        indicador.pack(
            side="left"
        )


        tk.Label(
            fila,
            text=nombre,
            bg="white",
            fg="#374151",
            font=(
                "Segoe UI",
                9
            ),
            width=14,
            anchor="w"
        ).pack(
            side="left",
            padx=5
        )


        ttk.Spinbox(
            fila,
            from_=0,
            to=self.total_personas,
            textvariable=variable,
            width=8
        ).pack(
            side="right"
        )


    # ========================================================
    # ESTADÍSTICA VISUAL
    # ========================================================

    def crear_fila_estadistica(
        self,
        padre,
        estado
    ):

        contenedor = tk.Frame(
            padre,
            bg="white"
        )

        contenedor.pack(
            fill="x",
            padx=12,
            pady=3
        )


        linea = tk.Frame(
            contenedor,
            bg="white"
        )

        linea.pack(
            fill="x"
        )


        indicador = tk.Canvas(
            linea,
            width=12,
            height=12,
            bg="white",
            highlightthickness=0
        )

        indicador.create_rectangle(
            1,
            1,
            11,
            11,
            fill=COLORES[estado],
            outline=COLORES[estado]
        )

        indicador.pack(
            side="left"
        )


        tk.Label(
            linea,
            text=NOMBRES[estado],
            bg="white",
            fg="#374151",
            font=(
                "Segoe UI",
                9
            )
        ).pack(
            side="left",
            padx=5
        )


        label = tk.Label(
            linea,
            text="0 (0.0%)",
            bg="white",
            fg="#111827",
            font=(
                "Segoe UI",
                9,
                "bold"
            )
        )

        label.pack(
            side="right"
        )


        self.labels_estadisticas[
            estado
        ] = label


        barra = ttk.Progressbar(
            contenedor,
            orient="horizontal",
            length=250,
            mode="determinate",
            maximum=100
        )

        barra.pack(
            fill="x",
            pady=(
                2,
                0
            )
        )


        self.barras_estadisticas[
            estado
        ] = barra


    # ========================================================
    # ACTUALIZAR TOTAL VISUAL
    # ========================================================

    def actualizar_total_configuracion(
        self,
        *args
    ):

        try:

            total = (
                self.var_ignorantes.get()
                + self.var_propagadores.get()
                + self.var_conocedores.get()
                + self.var_escepticos.get()
                + self.var_defensores.get()
            )

        except tk.TclError:

            return


        self.label_total_inicial.config(
            text=(
                f"Total: {total} / "
                f"{self.total_personas}"
            )
        )


        if total == self.total_personas:

            self.label_total_inicial.config(
                fg="#16A34A"
            )

        else:

            self.label_total_inicial.config(
                fg="#DC2626"
            )


    # ========================================================
    # INDICADOR EJECUTANDO / PAUSADO
    # ========================================================

    def actualizar_indicador_estado(
        self,
        ejecutando
    ):

        if ejecutando:

            self.label_estado_simulacion.config(
                text="● Ejecutándose",
                fg="#16A34A"
            )

        else:

            self.label_estado_simulacion.config(
                text="● Pausada",
                fg="#6B7280"
            )


    # ========================================================
    # DIBUJAR MATRIZ
    # ========================================================

    def dibujar(self):

        self.canvas.delete(
            "all"
        )


        for fila in range(
            self.filas
        ):

            for columna in range(
                self.columnas
            ):

                estado = self.matriz[
                    fila,
                    columna
                ]


                color = COLORES[
                    estado
                ]


                x1 = (
                    columna
                    * self.tamano_celda
                )

                y1 = (
                    fila
                    * self.tamano_celda
                )

                x2 = (
                    x1
                    + self.tamano_celda
                )

                y2 = (
                    y1
                    + self.tamano_celda
                )


                self.canvas.create_rectangle(
                    x1,
                    y1,
                    x2,
                    y2,
                    fill=color,
                    outline="#CBD5E1",
                    width=1
                )


        self.actualizar_estadisticas_visuales()


    # ========================================================
    # ACTUALIZAR ESTADÍSTICAS VISUALES
    # ========================================================

    def actualizar_estadisticas_visuales(
        self
    ):

        self.label_generacion.config(
            text=(
                f"Generación "
                f"{self.generacion}"
            )
        )


        estadisticas = (
            self.obtener_estadisticas()
        )


        for estado, datos in (
            estadisticas.items()
        ):

            cantidad = datos[0]
            porcentaje = datos[1]


            self.labels_estadisticas[
                estado
            ].config(
                text=(
                    f"{cantidad} "
                    f"({porcentaje:.1f}%)"
                )
            )


            self.barras_estadisticas[
                estado
            ]["value"] = porcentaje


# ============================================================
# INICIO DEL PROGRAMA
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = RumoresApp(
        root
    )

    root.mainloop()