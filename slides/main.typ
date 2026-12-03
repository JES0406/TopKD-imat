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

#include "bloques/00-portadas.typ"
#include "bloques/1-ahumada.typ"
#include "bloques/2-mario.typ"
#include "bloques/3-marcos.typ"
#include "bloques/4-escobar.typ"
#include "bloques/5-pedro.typ"
#include "bloques/6-escobar-cierre.typ"
#include "bloques/99-despedidas.typ"
#include "anexo/1-ahumada.typ"
#include "anexo/2-mario.typ"
#include "anexo/3-marcos.typ"
#include "anexo/4-escobar.typ"
#include "anexo/5-pedro.typ"
