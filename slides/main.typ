// Borrador de la presentación (GI · TopKD-imat).
// Compilar: typst compile --font-path fonts main.typ   (desde slides/)

#import "lib.typ": *

#show: metropolis-theme.with(
  aspect-ratio: "16-9",
  footer-right: context utils.slide-counter.display() + " / " + utils.last-slide-number,
  config-info(
    title: [Topología aplicada a la destilación de conocimiento],
    author: [Javier Ahumada, Javier Escobar, Marcos Garrido, Mario Alonso y Pedro Meseguer],
    date: datetime(year: 2026, month: 12, day: 4),
    institution: [Geometría de la Información · Máster en IA · Comillas ICAI],
  ),
  config-colors(
    primary: palette.accent,
    primary-light: palette.accent-light,
    secondary: palette.ink,
    neutral-lightest: palette.paper,
    neutral-dark: palette.ink,
    neutral-darkest: palette.ink,
  ),
)

#set text(font: "Fira Sans", lang: "es", size: 20pt)
#show math.equation: set text(font: "Fira Math")
#set par(justify: false)

#diapo(id: "prueba", owner: "Común", title: "Prueba")[
  Diapositiva de prueba con $X subset RR^d$.
]
