// Toy point clouds with their minimum spanning tree (Kruskal, computed here).
#import "@preview/cetz:0.5.3"

// Three groups of four points (toy data, not experimental results).
#let puntos = (
  (0.0, 0.0), (0.6, 0.3), (0.2, 0.8), (0.8, 0.9),
  (3.8, 0.2), (4.4, 0.5), (4.0, 1.0), (4.6, 1.1),
  (1.8, 2.8), (2.4, 3.0), (2.0, 3.5), (2.6, 3.6),
)
#let grupos = (0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2)
#let colores = (rgb("#2a6f97"), rgb("#b8452f"), rgb("#16857a"))

#let dist(p, q) = calc.sqrt(calc.pow(p.at(0) - q.at(0), 2) + calc.pow(p.at(1) - q.at(1), 2))

/// Kruskal: returns MST edges as (i, j, length), shortest first.
#let mst(pts) = {
  let n = pts.len()
  let aristas = ()
  for i in range(n) {
    for j in range(i + 1, n) { aristas.push((i, j, dist(pts.at(i), pts.at(j)))) }
  }
  aristas = aristas.sorted(key: a => a.at(2))
  let padre = range(n)
  let raiz(p, x) = {
    while p.at(x) != x { x = p.at(x) }
    x
  }
  let arbol = ()
  for a in aristas {
    let (ri, rj) = (raiz(padre, a.at(0)), raiz(padre, a.at(1)))
    if ri != rj {
      padre.at(ri) = rj
      arbol.push(a)
    }
  }
  arbol
}

/// Draw a cloud with its MST. `clases` gives each point's colour index;
/// the `largas` longest edges are drawn dashed (merges between groups).
#let nube-mst(pts: puntos, clases: grupos, largas: 2, escala: 1, etiquetas: false) = cetz.canvas(length: escala * 1cm, {
  import cetz.draw: *
  let arbol = mst(pts)
  let corte = arbol.len() - largas
  for (k, a) in arbol.enumerate() {
    let larga = k >= corte
    line(
      pts.at(a.at(0)),
      pts.at(a.at(1)),
      stroke: if larga { (paint: rgb("#6b7780"), thickness: 1.2pt, dash: "dashed") } else { 1.2pt + rgb("#1d2b36") },
    )
    if larga and etiquetas {
      let m = ((pts.at(a.at(0)).at(0) + pts.at(a.at(1)).at(0)) / 2, (pts.at(a.at(0)).at(1) + pts.at(a.at(1)).at(1)) / 2)
      content(m, box(fill: white, inset: 2pt, text(size: 11pt, fill: rgb("#6b7780"))[fusión]))
    }
  }
  for (i, p) in pts.enumerate() {
    circle(p, radius: 0.13, fill: colores.at(clases.at(i)), stroke: 0.8pt + white)
  }
})
