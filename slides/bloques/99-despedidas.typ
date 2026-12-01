#import "../lib.typ": *
#import "../diagramas/nube.typ": nube-mst
#import "../diagramas/topo.typ": profesor-estudiante

#let repo = [github.com/JES0406/TopKD-imat]

// A · gracias + repositorio
#lienzo(id: "comun-despedida-a", owner: "Escobar", parte: "despedida", title: "Despedida A · gracias")[
  #align(center + horizon)[
    #text(size: 2.4em, weight: "semibold", fill: palette.ink)[Gracias]
    #v(.4em)
    #line(length: 12%, stroke: 2pt + palette.accent)
    #v(.6em)
    #text(size: .9em, fill: palette.muted)[Código y resultados: #repo]
  ]
]

// B · la conclusión en una frase
#lienzo(id: "comun-despedida-b", owner: "Escobar", parte: "despedida", title: "Despedida B · conclusión", fill: palette.ink)[
  #pad(x: 3em)[
    #set text(fill: palette.paper)
    #v(1fr)
    #text(size: 1.45em, weight: "medium")[
      Para transferir información topológica útil no basta con reproducir las imágenes de
      persistencia: también importa conservar qué puntos están relacionados entre sí.
    ]
    #v(1em)
    #text(size: .8em, fill: palette.accent-light)[Gracias · #repo]
    #v(1fr)
  ]
]

// C · ¿Preguntas?
#lienzo(id: "comun-despedida-c", owner: "Escobar", parte: "despedida", title: "Despedida C · preguntas")[
  #set align(horizon)
  #grid(
    columns: (1fr, 1fr),
    align: horizon,
    pad(left: 2.4em)[
      #text(size: 2.4em, weight: "semibold", fill: palette.ink)[¿Preguntas?]
      #v(.5em)
      #text(size: .8em, fill: palette.muted)[#repo]
    ],
    align(center)[
      #profesor-estudiante(escala: 1.05)
      #v(.3em)
      #text(size: .6em, fill: palette.muted)[Misma forma, distintas imágenes: lo que la imagen de persistencia no ve.]
    ],
  )
]
