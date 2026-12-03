#import "../lib.typ": *

#let repo = [github.com/JES0406/TopKD-imat]

// Gracias con la nube del profesor (UMAP, último par de capas)
#lienzo(id: "comun-despedida-c", owner: "Escobar", parte: "despedida", title: "Despedida · gracias con la nube del profesor")[
  #set align(horizon)
  #grid(
    columns: (1fr, 1fr),
    align: horizon,
    pad(left: 2.4em)[
      #text(size: 2.4em, weight: "semibold", fill: palette.ink)[Gracias]
      #v(.5em)
      #text(size: .8em, fill: palette.muted)[#repo]
    ],
    align(center, image("../figs/umap_par3_etiquetas.png", height: 78%)),
  )
]
