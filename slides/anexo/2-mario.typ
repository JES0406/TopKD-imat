#import "../lib.typ": *

#let quien = "Mario"

= Anexo · preguntas sobre datos y modelos

#pregunta(
  id: "q-mario-01-cifar10",
  owner: quien,
  title: "¿Por qué CIFAR-10 y no CIFAR-100 como el artículo?",
  fuente: [Informe §Selección de base de datos y de modelos; §TopKD, "Árbol de expansión mínima".],
)[
  - Diez clases son mucho más manejables para diseñar visualizaciones de la estructura por clases.
  - Con 10 clases bien separadas esperamos 9 aristas largas en el MST: una firma clara de $H_0$ que podemos medir.
  - Profesor público y ligero para CIFAR-10: ResNet-56 con 94,37 %.
]

#pregunta(
  id: "q-mario-02-poda",
  owner: quien,
  title: "¿Por qué una ResNet-8 podada y no una ResNet-20?",
  fuente: [Informe §Selección de base de datos y de modelos.],
)[
  - La ResNet-20 en CIFAR-10 llega al 92,6 %: demasiado cerca del profesor para que la destilación tenga margen.
  - Otras opciones (ViTs, redes con otras dimensiones de imagen o más pesadas) se descartaron por lo mismo o
    por incompatibilidad.
  - La ResNet-8 tiene 78.042 parámetros, unas 11 veces menos que el profesor, y queda lejos del 94,37 %.
]

#pregunta(
  id: "q-mario-03-pesos-podados",
  owner: quien,
  title: "¿Conservaban información los pesos tras una poda tan agresiva?",
  fuente: [Informe §Selección de base de datos y de modelos, experimentos 1–7.],
)[
  - Tras podar, el modelo daba 1,29 % en CIFAR-100: nivel de azar.
  - Solo la nueva cabeza: 52,79 % con los pesos podados congelados frente a 38,53 % con pesos reiniciados.
  - Reentrenada 30 épocas en CIFAR-100 (57,45 %) y ajustada en CIFAR-10: 85,63 %, más de dos puntos por encima
    de los ajustes 1 y 2.
]

#pregunta(
  id: "q-mario-04-scratch",
  owner: quien,
  title: "¿Por qué los resultados finales usan solo el estudiante desde cero?",
  fuente: [Informe §Metodología experimental.],
)[
  - La metodología fija el estudiante inicializado con pesos aleatorios para todas las configuraciones.
  #a-preparar[La memoria no explica por qué se dejó fuera la inicialización preentrenada. Decidir en el grupo cómo
    contarlo (p. ej. aislar el efecto de la destilación sin conocimiento previo del estudiante).]
]

#pregunta(
  id: "q-mario-05-capas",
  owner: quien,
  title: "¿Qué condición deben cumplir profesor y estudiante para emparejar capas?",
  fuente: [Informe §TopKD, tabla profesor/estudiante.],
)[
  - Mismo número de etapas (3) y misma dimensión de salida por etapa (16, 32 y 64 canales).
  - Así, tras cada etapa, ambas redes dan nubes en el mismo $RR^d$ para las mismas 64 imágenes: los *pares de capas*.
  - La diferencia está en la profundidad: 9 bloques por etapa en el profesor, 1 en el estudiante.
]
