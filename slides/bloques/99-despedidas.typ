#import "../lib.typ": *
#import "../diagramas/topo.typ": profesor-estudiante

#let repo = [github.com/JES0406/TopKD-imat]

// Gracias con profesor y estudiante
#lienzo(id: "comun-despedida-c", owner: "Escobar", parte: "despedida", title: "Despedida · gracias con profesor y estudiante")[
  #set align(horizon)
  #grid(
    columns: (1fr, 1fr),
    align: horizon,
    pad(left: 2.4em)[
      #text(size: 2.4em, weight: "semibold", fill: palette.ink)[Gracias]
      #v(.5em)
      #text(size: .8em, fill: palette.muted)[#repo]
    ],
    align(center, profesor-estudiante(escala: 1.05)),
  )
]
