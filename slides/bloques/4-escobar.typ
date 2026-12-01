#import "../lib.typ": *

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

