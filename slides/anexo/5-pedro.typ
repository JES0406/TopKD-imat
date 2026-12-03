#import "../lib.typ": *

#let quien = "Pedro"

= Anexo · preguntas sobre el análisis

#pregunta(
  id: "q-pedro-01-aristas-cortas",
  owner: quien,
  title: "¿Qué son exactamente las «aristas cortas de la misma clase»?",
  fuente: [Informe §Comparación de las representaciones topológicas; `results/scratch_grid/README.md`.],
)[
  - En el MST de cada lote de 64 del test (último par), quitamos las 9 aristas más largas: con 10 clases bien
    separadas, son las fusiones entre clases.
  - Medimos qué fracción de las restantes une dos imágenes de la misma clase.
  - Profesor 91,8 %, KD 61,1 %, KD+Top comparando imágenes de persistencia 50 %, KD+Top con pérdida por MST 63,5 %.
]

#pregunta(
  id: "q-pedro-02-centroide",
  owner: quien,
  title: "¿Qué mide la precisión por centroide más cercano?",
  fuente: [Informe §Comparación de las representaciones topológicas; `results/scratch_grid/README.md`.],
)[
  - Se asigna cada imagen al centroide de clase más cercano en el espacio de características: mide si las
    clases forman grupos compactos y separados.
  - KD 81,8 % → comparando imágenes de persistencia ≈ 61,5 %.
  - Complementa a la cabeza de sondeo: separabilidad lineal frente a agrupamiento por distancia (figura (b)).
]

#pregunta(
  id: "q-pedro-03-dimension",
  owner: quien,
  title: "¿Cómo se calcula la dimensión efectiva y qué muestra la comparación con gaussianas?",
  fuente: [Informe §Comparación de las representaciones topológicas, figura de análisis geométrico.],
)[
  - (a) Varianza explicada acumulada por las componentes principales del último par (semilla 0):
    comparando imágenes de persistencia ≈ 2,7 frente a 12,0 en KD.
  - (b) Muertes de $H_0$ en las nubes reales frente a gaussianas con la misma covarianza.
  #a-preparar[Fórmula exacta de la dimensión efectiva y lectura del panel (b); no están en la memoria ni en el código del repositorio.]
]

#pregunta(
  id: "q-pedro-04-bajo-sin-entrenar",
  owner: quien,
  title: "¿Por qué comparar solo imágenes de persistencia queda por debajo de una red sin entrenar?",
  fuente: [Informe §Entrenamiento sin etiquetas; `results/scratch_grid/summary.csv` (Top comparando imágenes de persistencia, sin etiquetas).],
)[
  - Sin entrenar: 38,1 %. Solo comparar imágenes de persistencia: 21,37 ± 1,23 %. Solo pérdida por MST: 79,52 ± 0,08 %.
  - La pérdida solo pide que las *escalas* de fusión coincidan; cualquier reparto de imágenes con esas escalas vale.
  - En esas nubes solo el 13,3 % de las aristas cortas del MST une imágenes de la misma clase, y el centroide más cercano acierta el 16,6 %.
  - Minimizar la diferencia entre imágenes de persistencia no garantiza características útiles para clasificar.
]

#pregunta(
  id: "q-pedro-05-futuro",
  owner: quien,
  title: "¿Qué haríais a continuación?",
  fuente: [Informe §Resultados y conclusiones.],
)[
  - Conclusión de partida: la correspondencia entre puntos contiene información que el diagrama pierde.
  #a-preparar[La memoria no tiene sección de trabajo futuro. Ideas a decidir en el grupo antes del viernes.]
]
