#import "../lib.typ": *
#import "../diagramas/topo.typ": precision-chart

#let quien = "Escobar"

#diapo(id: "escobar-17-grafico", owner: quien, title: "Conclusión: la topología ayuda si sabe qué punto es cuál")[
  #grid(
    columns: (2.3fr, 1fr),
    column-gutter: 1em,
    align: horizon,
    precision-chart(escala: .92),
    [
      #set text(size: .78em)
      #text(fill: palette.accent)[●] con etiquetas \
      #text(fill: palette.accent)[○] sin etiquetas \
      #text(fill: palette.accent)[◇] solo topología#super[†]
      #v(.6em)
      - Solo imágenes de persistencia: #dato[21,37~%], peor que sin entrenar (38,1~%).
      - Pérdida por MST: #dato[79,52~%] *sin etiquetas*.
      - La topología sirve si le decimos *qué punto es cuál*.
      - Junto a KD, no mejora a KD.
    ],
  )
  #v(1fr)
  #text(size: .6em, fill: palette.muted)[Media ± desviación típica, 3 semillas. Eje cortado. #super[†] Cabeza de sondeo (clasificador lineal sobre las características congeladas); en los modelos entrenados casi coincide con la precisión en test (Baseline: 85,59 frente a 85,30). Tabla en el anexo.]
]
