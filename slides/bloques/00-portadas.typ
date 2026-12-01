#import "../lib.typ": *
#import "@preview/cetz:0.5.3"
#import "../diagramas/topo.typ": topkd-esquema

#let titulo = [Topología aplicada a la destilación de conocimiento]
#let autores = [Javier Ahumada · Javier Escobar · Marcos Garrido · Mario Alonso · Pedro Meseguer]
#let curso = [Geometría de la Información · Máster en Inteligencia Artificial · Comillas ICAI]
#let fecha = [4 de diciembre de 2026]

// Curva de imagen de persistencia de fondo (decorativa) y esquema de TopKD
#lienzo(id: "comun-portada-b", owner: "Escobar", title: "Portada · esquema de TopKD")[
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
