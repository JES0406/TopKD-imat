#import "../lib.typ": *

#let quien = "Escobar"

= Experimentos

#diapo(id: "escobar-16-diseno", owner: quien, title: "Diseño experimental")[
  - CIFAR-10 · profesor ResNet-56 (94,37 %) · estudiante ResNet-8 (≈ 0,08 M parámetros) con *pesos aleatorios*.
  - *Cuatro entrenamientos*: Baseline (solo CE) · KD · Top (pérdida topológica) · KD+Top.
  - *Dos pérdidas topológicas*:
    - `h0-pi-norm`: diferencia entre imágenes de persistencia.
    - `h0-matched`: distancias de las aristas de los MST.
  - *Con etiquetas* (CE activa) y *sin etiquetas* (sin CE durante el entrenamiento del estudiante).
  - Pérdida topológica en el *último par de capas*, el que mejores resultados dio; ablación con los tres pares.
  - *45 entrenamientos*: 11 configuraciones principales + 4 de ablación, cada una con 3 semillas.
]

#diapo(id: "escobar-17-precision", owner: quien, title: "Precisión de clasificación")[
  #grid(
    columns: (1.3fr, 1fr),
    gutter: 1.2em,
    [
      #set text(size: .68em)
      #table(
        columns: (1fr, auto),
        stroke: none,
        align: (left, right),
        table.hline(stroke: .6pt),
        [*Configuración*], [*Precisión (%)*],
        table.hline(stroke: .4pt),
        [Baseline, con etiquetas], [85,30 ± 0,19],
        [KD, con etiquetas], [86,10 ± 0,02],
        [KD, sin etiquetas], [86,09 ± 0,21],
        [Top (`h0-pi-norm`), con etiquetas], [83,19 ± 0,58],
        [Top (`h0-matched`), con etiquetas], [84,95 ± 0,27],
        [KD+Top (`h0-pi-norm`), con etiquetas], [85,62 ± 0,36],
        [KD+Top (`h0-pi-norm`), sin etiquetas], [85,62 ± 0,25],
        [KD+Top (`h0-matched`), con etiquetas], [85,85 ± 0,41],
        [KD+Top (`h0-matched`), sin etiquetas], [85,99 ± 0,23],
        [KD+Top (`h0-matched`), tres pares, sin etiquetas], [86,31 ± 0,26],
        table.hline(stroke: .6pt),
      )
      #text(size: .85em, fill: palette.muted)[Media ± desviación típica de tres semillas.]
    ],
    [
      - KD mejora el Baseline en #dato[0,80] puntos, *con y sin etiquetas*.
      - KD+Top supera al Baseline casi siempre, pero *no mejora a KD*.
      - Tres pares: 86,31 %, diferencia con KD pequeña frente a la variabilidad entre semillas.
    ],
  )
]
