// Shared helpers for the TopKD-imat slides.
// Every reviewable slide is created with `diapo`, which also records
// (id, owner, title, page) as `<diapo>` metadata, so that
// `typst query main.typ "<diapo>"` lists the slides for the review dashboard.

#import "@preview/touying:0.8.0": *
#import themes.metropolis: *

#let palette = (
  ink: rgb("#1d2b36"),
  paper: rgb("#fbfaf7"),
  accent: rgb("#2a6f97"),
  accent-light: rgb("#c9dbe6"),
  muted: rgb("#6b7780"),
)

#let owner-colors = (
  "Común": rgb("#5c6b73"),
  "Ahumada": rgb("#2a6f97"),
  "Mario": rgb("#7a4e9e"),
  "Marcos": rgb("#16857a"),
  "Escobar": rgb("#b8452f"),
  "Pedro": rgb("#a0662a"),
)

#let tag(owner) = box(
  fill: owner-colors.at(owner),
  inset: (x: .55em),
  outset: (y: .3em),
  radius: 3pt,
  text(fill: white, size: .85em, weight: "medium", owner),
)

// `parte`: contenido | portada | despedida | anexo (the dashboard groups slides by it).
#let mark(id, owner, title, parte) = context [#metadata((
    id: id,
    owner: owner,
    title: title,
    parte: parte,
    page: here().page(),
  ))<diapo>]

/// Content slide. `title` must be a string (it goes to the manifest).
/// `parte: "anexo"` moves a slide to the annex in the dashboard while keeping its id.
#let diapo(id: none, owner: none, title: none, parte: "contenido", ..args) = {
  assert(type(id) == str and type(title) == str, message: "diapo needs str id and title")
  assert(owner in owner-colors, message: "unknown owner " + repr(owner))
  let bodies = args.pos()
  if bodies.len() == 0 { bodies = ([],) }
  bodies.at(0) = mark(id, owner, title, parte) + bodies.at(0)
  slide(
    title: title,
    config: config-store(footer: tag(owner) + h(.6em) + text(size: .8em, raw(id))),
    ..args.named(),
    ..bodies,
  )
}

/// Full-bleed slide without header/footer (title and closing variants).
#let lienzo(id: none, owner: "Común", title: none, parte: "portada", fill: palette.paper, body) = touying-slide-wrapper(self => {
  self = utils.merge-dicts(
    self,
    config-common(freeze-slide-counter: true),
    config-page(header: none, footer: none, margin: 0pt, fill: fill),
  )
  touying-slide(self: self, mark(id, owner, title, parte) + body)
})

/// Question slide for the annex.
#let pregunta(id: none, owner: none, title: none, fuente: none, body) = diapo(
  id: id,
  owner: owner,
  title: title,
  parte: "anexo",
  {
    set text(size: .92em)
    body
    if fuente != none {
      v(1fr)
      line(length: 100%, stroke: .4pt + palette.muted)
      text(size: .72em, fill: palette.muted)[Fuente: #fuente]
    }
  },
)

/// Box for an answer that is not covered by the report or the course material.
#let a-preparar(body) = block(
  width: 100%,
  inset: .7em,
  radius: 4pt,
  stroke: (left: 3pt + rgb("#c9302c")),
  fill: rgb("#c9302c").lighten(90%),
)[*A preparar.* #body]

/// Highlighted number taken verbatim from the report.
#let dato(x) = text(weight: "semibold", fill: palette.accent, x)
