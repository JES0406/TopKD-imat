#import "../lib.typ": *
#import "@preview/cetz:0.5.3"
#import "../diagramas/topo.typ": topkd-esquema

#let titulo = [Topología aplicada a la destilación de conocimiento]
#let autores = [Javier Ahumada · Javier Escobar · Marcos Garrido · Mario Alonso · Pedro Meseguer]
#let curso = [Geometría de la Información · Máster en Inteligencia Artificial · Comillas ICAI]
#let fecha = [4 de diciembre de 2026]

// A · tipográfica mínima
#lienzo(id: "comun-portada-a", owner: "Escobar", title: "Portada A · tipográfica")[
  #pad(x: 2.4em, y: 2em)[
    #v(1fr)
    #text(size: 1em, fill: palette.accent, weight: "medium", tracking: .08em)[TOPKD · CIFAR-10]
    #v(.4em)
    #text(size: 2.1em, weight: "semibold", fill: palette.ink)[#titulo]
    #v(.6em)
    #line(length: 30%, stroke: 2pt + palette.accent)
    #v(.8em)
    #text(size: .9em)[#autores]
    #v(1fr)
    #text(size: .7em, fill: palette.muted)[#curso · #fecha]
  ]
]

// B · curva de imagen de persistencia de fondo (decorativa)
#lienzo(id: "comun-portada-b", owner: "Escobar", title: "Portada B · esquema de TopKD")[
  #place(bottom, cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let g(x, m, s, w) = w * calc.exp(-calc.pow(x - m, 2) / (2 * s * s))
    let f(x) = g(x, 3, .9, 4.2) + g(x, 7, 1.4, 2.4) + g(x, 12, .8, 1.3) + g(x, 17, 1.8, .9)
    let pts = range(0, 298).map(i => (i / 10, f(i / 10)))
    line(..pts, (29.7, 0), (0, 0), close: true, fill: palette.accent-light.transparentize(30%), stroke: none)
    line(..pts, stroke: 2pt + palette.accent)
  }))
  #pad(x: 2.4em, top: 2.2em)[
    #text(size: 2em, weight: "semibold", fill: palette.ink)[#titulo]
    #v(.4em)
    #text(size: .85em, fill: palette.ink)[#autores]
    #v(.3em)
    #text(size: .7em, fill: palette.muted)[#curso · #fecha]
  ]
  #place(right + horizon, dx: -2.2em, dy: 5.4em, box(fill: palette.paper.transparentize(10%), inset: .6em, radius: 6pt)[
    #topkd-esquema(escala: 1.25)
    #align(right, text(size: .5em, fill: palette.muted)[Esquema de TopKD, basado en Kim et al. (2024)])
  ])
]

// C · bloque de color con autores
#lienzo(id: "comun-portada-c", owner: "Escobar", title: "Portada C · bloque de color")[
  #grid(
    columns: (58%, 42%),
    rows: 100%,
    block(width: 100%, height: 100%, fill: palette.ink, inset: 2.2em)[
      #set text(fill: palette.paper)
      #v(1fr)
      #text(size: 2em, weight: "semibold")[#titulo]
      #v(.6em)
      #text(size: .8em, fill: palette.accent-light)[#curso]
      #v(1fr)
      #text(size: .7em)[#fecha]
    ],
    block(width: 100%, height: 100%, inset: 2em)[
      #v(1fr)
      #set text(size: .85em)
      Javier Ahumada \ Javier Escobar \ Marcos Garrido \ Mario Alonso \ Pedro Meseguer
      #v(1fr)
      #text(size: .65em, fill: palette.muted)[github.com/JES0406/TopKD-imat]
    ],
  )
]
