// Illustrative diagrams (toy data computed here, not experimental results), except
// `precision-chart`, which plots the memoria's accuracy table.
#import "@preview/cetz:0.5.3"
#import "nube.typ": puntos, grupos, colores, mst, nube-mst

#let ink = rgb("#1d2b36")
#let muted = rgb("#6b7780")
#let accent = rgb("#2a6f97")
#let teacher-c = rgb("#2a6f97")
#let student-c = rgb("#b8452f")

// H0 deaths of the toy cloud: MST edge lengths, shortest first.
#let muertes = mst(puntos).map(a => a.at(2))

/// Persistence diagram of H0: every class is born at 0, so all points sit on the vertical axis.
#let diagrama-h0(escala: 1) = cetz.canvas(length: escala * 1cm, {
  import cetz.draw: *
  let top = 3.0
  let s = top / calc.max(..muertes)
  line((0, 0), (top + .3, 0), mark: (end: ">"), stroke: .8pt + muted)
  line((0, 0), (0, top + .3), mark: (end: ">"), stroke: .8pt + muted)
  line((0, 0), (top, top), stroke: (paint: muted, thickness: .6pt, dash: "dashed"))
  content((top + .3, -.05), text(size: 10pt, fill: muted)[nacimiento], anchor: "north-east")
  content((-.1, top + .3), text(size: 10pt, fill: muted)[muerte], anchor: "north-east")
  for (k, d) in muertes.enumerate() {
    let larga = k >= muertes.len() - 2
    circle((0, d * s), radius: .09, fill: if larga { rgb("#b8452f") } else { ink }, stroke: .6pt + white)
  }
  content((.25, top - .2), text(size: 10pt, fill: muted)[$n-1$ puntos en $b = 0$], anchor: "west")
})

/// 1-D persistence image of the same deaths: persistence-weighted Gaussians, summed.
#let imagen-h0(escala: 1) = cetz.canvas(length: escala * 1cm, {
  import cetz.draw: *
  let w = 3.4
  let h = 2.4
  let dmax = calc.max(..muertes) * 1.15
  let sigma = dmax * .045
  let f(x) = muertes.map(d => d * calc.exp(-calc.pow(x - d, 2) / (2 * sigma * sigma))).sum()
  let xs = range(0, 201).map(i => i / 200 * dmax)
  let ys = xs.map(f)
  let ymax = calc.max(..ys)
  let pts = xs.zip(ys).map(((x, y)) => (x / dmax * w, y / ymax * h))
  line(..pts, (w, 0), (0, 0), close: true, fill: accent.lighten(75%), stroke: none)
  line(..pts, stroke: 1.4pt + accent)
  line((0, 0), (w + .3, 0), mark: (end: ">"), stroke: .8pt + muted)
  line((0, 0), (0, h + .3), mark: (end: ">"), stroke: .8pt + muted)
  content((w + .3, -.05), text(size: 10pt, fill: muted)[persistencia], anchor: "north-east")
  content((-.1, h + .3), text(size: 10pt, fill: muted)[intensidad], anchor: "north-east")
})

/// Kruskal on the toy cloud: MST edges numbered in the order they are added.
#let mst-ordenado(escala: 1) = cetz.canvas(length: escala * 1cm, {
  import cetz.draw: *
  let arbol = mst(puntos)
  for (k, a) in arbol.enumerate() {
    let (p, q) = (puntos.at(a.at(0)), puntos.at(a.at(1)))
    let larga = k >= arbol.len() - 2
    line(p, q, stroke: if larga { (paint: muted, thickness: 1.2pt, dash: "dashed") } else { 1.2pt + ink })
    let m = ((p.at(0) + q.at(0)) / 2, (p.at(1) + q.at(1)) / 2)
    circle(m, radius: .19, fill: white, stroke: .5pt + muted)
    content(m, text(size: 8pt, fill: ink, str(k + 1)))
  }
  for (i, p) in puntos.enumerate() {
    circle(p, radius: .12, fill: colores.at(grupos.at(i)), stroke: .8pt + white)
  }
})

/// Barcode of H0 read off the MST: one bar per point, born at 0, dying at its MST edge.
#let barras-h0(escala: 1) = cetz.canvas(length: escala * 1cm, {
  import cetz.draw: *
  let w = 4.2
  let dmax = calc.max(..muertes) * 1.1
  let n = muertes.len()
  let dy = .26
  for (k, d) in muertes.enumerate() {
    let y = (n - k) * dy
    let larga = k >= n - 2
    line((0, y), (d / dmax * w, y), stroke: if larga { 2.4pt + rgb("#b8452f") } else { 2.4pt + ink })
    content((-.12, y), text(size: 7pt, fill: muted, str(k + 1)), anchor: "east")
  }
  line((0, 0), (w + .3, 0), mark: (end: ">"), stroke: (paint: accent, thickness: 2.4pt))
  content((w + .3, .15), text(size: 9pt, fill: muted)[$infinity$], anchor: "south-east")
  line((0, -.25), (w, -.25), stroke: .6pt + muted)
  content((w, -.35), text(size: 9pt, fill: muted)[distancia $r$], anchor: "north-east")
})

/// Teacher and student ResNets: three stages each, paired at the stage outputs.
#let resnets(escala: 1) = cetz.canvas(length: escala * 1cm, {
  import cetz.draw: *
  let etapas = ((16, "ℝ¹⁶"), (32, "ℝ³²"), (64, "ℝ⁶⁴"))
  let x0 = 1.4
  let ancho = 4.2
  let hueco = .7
  content((0, 3), text(size: 11pt, weight: "medium", fill: teacher-c)[Profesor\ ResNet-56], anchor: "east")
  content((0, 0), text(size: 11pt, weight: "medium", fill: student-c)[Estudiante\ ResNet-8], anchor: "east")
  for (i, (c, r)) in etapas.enumerate() {
    let xa = x0 + i * (ancho + hueco)
    let xb = xa + ancho
    rect((xa, 2.4), (xb, 3.6), fill: teacher-c.lighten(80%), stroke: 1pt + teacher-c, radius: 4pt)
    content(((xa + xb) / 2, 3), align(center, text(size: 10pt)[*etapa #(i + 1)* \ 9 bloques · #c canales]))
    rect((xb - 1.2, -.5), (xb, .5), fill: student-c.lighten(80%), stroke: 1pt + student-c, radius: 4pt)
    content((xb - .6, 0), text(size: 9pt)[1 bloque])
    line((xb + .08, 2.45), (xb + .08, .55), stroke: (paint: muted, thickness: 1pt, dash: "dashed"), mark: (start: ">", end: ">"))
    content((xb + .2, 1.5), text(size: 9.5pt, fill: ink)[par #(i + 1)\ #r], anchor: "west")
    if i < 2 {
      line((xb, 3), (xb + hueco, 3), mark: (end: ">"), stroke: .8pt + muted)
    }
  }
})

/// TopKD at a glance: KD on the outputs, topology loss on the latent clouds' persistence images.
#let topkd-esquema(escala: 1) = cetz.canvas(length: escala * 1cm, {
  import cetz.draw: *
  let fila(y, color, nombre, nube) = {
    rect((0, y - .45), (2.4, y + .45), fill: color.lighten(80%), stroke: 1pt + color, radius: 4pt)
    content((1.2, y), text(size: 10pt, weight: "medium")[#nombre])
    line((2.4, y), (3.1, y), mark: (end: ">"), stroke: .8pt + muted)
    content((3.7, y), text(size: 10pt)[#nube])
    line((4.3, y), (5.0, y), mark: (end: ">"), stroke: .8pt + muted)
    rect((5.0, y - .45), (6.6, y + .45), stroke: .8pt + color, radius: 3pt)
    let f(x) = calc.exp(-calc.pow((x - .35) / .12, 2)) + .6 * calc.exp(-calc.pow((x - .75) / .1, 2))
    line(..range(0, 41).map(i => (5.1 + i / 40 * 1.4, y - .35 + .65 * f(i / 40))), stroke: 1pt + color)
  }
  fila(1.6, teacher-c, [Profesor], $X_T$)
  fila(0, student-c, [Estudiante], $X_S$)
  content((5.8, 2.35), text(size: 9pt, fill: muted)[imagen de persistencia])
  line((6.75, 1.5), (6.75, .1), mark: (start: ">", end: ">"), stroke: 1pt + ink)
  content((6.9, .8), text(size: 11pt)[$cal(L)_"top"$], anchor: "west")
  line((1.2, 1.12), (1.2, .48), mark: (start: ">", end: ">"), stroke: (paint: ink, thickness: 1pt, dash: "dotted"))
  content((1.35, .8), text(size: 11pt)[$cal(L)_"KD"$], anchor: "west")
})

/// Teacher cloud (classes as clusters) next to a student cloud with the same shape but mixed classes.
#let profesor-estudiante(escala: 1) = grid(
  columns: 2,
  column-gutter: 1.2em,
  row-gutter: .4em,
  align: center,
  nube-mst(escala: escala),
  nube-mst(escala: escala, clases: (0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2)),
  text(size: 11pt, fill: teacher-c, weight: "medium")[profesor],
  text(size: 11pt, fill: student-c, weight: "medium")[estudiante],
)

/// Accuracy (%) per condition: mean ± standard deviation over 3 seeds, from the memoria's tables.
/// Filled dot = con etiquetas, open dot = sin etiquetas. The fourth field marks the "sin etiquetas"
/// value as measured with the cabeza de sondeo (Top alone has no trained classification head):
/// drawn as an open diamond on the cut-off lower segments of the axis.
#let precision-datos = (
  ("Baseline", (85.30, 0.19), none, false),
  ("KD", (86.10, 0.02), (86.09, 0.21), false),
  ("Top\nimágenes de\npersistencia", (83.19, 0.58), (21.37, 1.23), true),
  ("Top\npérdida\npor MST", (84.95, 0.27), (79.52, 0.08), true),
  ("KD+Top\nimágenes de\npersistencia", (85.62, 0.36), (85.62, 0.25), false),
  ("KD+Top\npérdida\npor MST", (85.85, 0.41), (85.99, 0.23), false),
  ("KD+Top\npérdida por MST\ntres pares", none, (86.31, 0.26), false),
)

#let precision-chart(escala: 1) = cetz.canvas(length: escala * 1cm, {
  import cetz.draw: *
  // Broken axis: three segments (lo, hi, bottom, height, ticks), bottom to top.
  let tramos = (
    (19.5, 23.5, 0, 1.3, (20, 22)),
    (78.8, 80.2, 1.9, 1.1, (79, 80)),
    (82.5, 87, 3.6, 5.2, (83, 84, 85, 86, 87)),
  )
  let h = 3.6 + 5.2
  let dx = 2.3
  let y(v) = {
    for (lo, hi, b, alto, _) in tramos {
      if v >= lo and v <= hi { return b + (v - lo) / (hi - lo) * alto }
    }
    panic("valor fuera de los tramos del eje: " + str(v))
  }
  let w = dx * precision-datos.len()
  for (lo, hi, b, alto, ticks) in tramos {
    for t in ticks {
      line((0, y(t)), (w, y(t)), stroke: .4pt + rgb("#dcd8cf"))
      content((-.15, y(t)), text(size: 10pt, fill: muted, str(t)), anchor: "east")
    }
    line((0, b), (0, b + alto), stroke: .8pt + muted)
  }
  // Cut marks between segments.
  for (_, _, b, _, _) in tramos.slice(1) {
    for x in (0, w) {
      for dy in (-.42, -.18) {
        line((x - .15, b + dy - .08), (x + .15, b + dy + .08), stroke: .8pt + muted)
      }
    }
  }
  content((-1.1, h / 2), text(size: 10pt, fill: muted)[precisión en test (%)], angle: 90deg)
  line((0, y(85.30)), (w, y(85.30)), stroke: (paint: muted, thickness: .8pt, dash: "dashed"))
  content((w + .1, y(85.30)), text(size: 9pt, fill: muted)[Baseline], anchor: "west")
  for (i, (nombre, con, sin, sondeo)) in precision-datos.enumerate() {
    let xc = (i + .5) * dx
    for (k, v) in (con, sin).enumerate() {
      if v == none { continue }
      let x = xc + (if con != none and sin != none { (k - .5) * .5 } else { 0 })
      let (m, sd) = v
      line((x, y(m - sd)), (x, y(m + sd)), stroke: 1.4pt + accent)
      line((x - .1, y(m - sd)), (x + .1, y(m - sd)), stroke: 1.4pt + accent)
      line((x - .1, y(m + sd)), (x + .1, y(m + sd)), stroke: 1.4pt + accent)
      if k == 1 and sondeo {
        let r = .19
        line((x, y(m) + r), (x + r, y(m)), (x, y(m) - r), (x - r, y(m)), close: true,
          fill: white, stroke: 1.6pt + accent)
      } else {
        circle((x, y(m)), radius: .14, fill: if k == 0 { accent } else { white }, stroke: 1.6pt + accent)
      }
    }
    content((xc, -.2), align(center, text(size: 9.5pt, fill: ink, nombre)), anchor: "north")
  }
  line((0, 0), (w, 0), stroke: .8pt + muted)
})
