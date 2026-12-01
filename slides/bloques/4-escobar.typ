#import "../lib.typ": *
#import "../diagramas/topo.typ": precision-chart

#let quien = "Escobar"

= Experimentos

#diapo(id: "escobar-16-diseno", owner: quien, title: "Qué comparamos: 11 configuraciones")[
  #let si = text(fill: palette.accent, weight: "semibold")[●]
  #let no = text(fill: palette.muted)[—]
  #v(.4em)
  #align(center, table(
    columns: (auto, auto, auto),
    inset: (x: 1.2em, y: .55em),
    stroke: none,
    align: (left, center, center),
    table.hline(stroke: .6pt),
    [], [*Con etiquetas*], [*Sin etiquetas*],
    table.hline(stroke: .4pt),
    [*Baseline* (solo entropía cruzada)], si, no,
    [*KD*], si, si,
    [*Top* · `h0-pi-norm` y `h0-matched`], [#si #si], [#si #si],
    [*KD+Top* · `h0-pi-norm` y `h0-matched`], [#si #si], [#si #si],
    table.hline(stroke: .6pt),
  ))
  #v(.6em)
  - *Sin etiquetas*: sin entropía cruzada; el estudiante solo aprende del profesor.
  - Ablación: KD+Top con los *tres pares de capas* en lugar del último (4 configuraciones más).
]

#diapo(id: "escobar-16b-protocolo", owner: quien, title: "Cómo lo medimos")[
  #v(.5em)
  - CIFAR-10 · profesor ResNet-56 (94,37 %) → estudiante ResNet-8 *desde cero*.
  - Pérdida topológica en el *último par de capas*.
  - 11 + 4 configuraciones × *3 semillas* = *45 entrenamientos*.
  - Medimos: precisión en test, *cabeza de sondeo* cuando no hay etiquetas, y la estructura del MST.
]

#diapo(id: "escobar-17-grafico", owner: quien, title: "Precisión de clasificación")[
  #grid(
    columns: (2.5fr, 1fr),
    column-gutter: 1em,
    align: horizon,
    precision-chart(escala: .98),
    [
      #set text(size: .82em)
      #text(fill: palette.accent)[●] con etiquetas \
      #text(fill: palette.accent)[○] sin etiquetas \
      #text(size: .85em, fill: palette.muted)[media ± desviación típica, 3 semillas]
      #v(.8em)
      - KD mejora el Baseline en #dato[0,80] puntos, *con y sin etiquetas*.
      - KD+Top *no mejora a KD*.
    ],
  )
  #v(1fr)
  #text(size: .6em, fill: palette.muted)[Top sin etiquetas no tiene cabeza de clasificación entrenada: su precisión se mide con la cabeza de sondeo (diapositiva de Pedro). Tabla completa en el anexo.]
]
