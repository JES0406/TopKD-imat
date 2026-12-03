#import "../lib.typ": *

#let quien = "Pedro"

= Análisis y conclusiones

#diapo(id: "pedro-19-clases", owner: quien, title: "Comparar imágenes de persistencia copia el diagrama, no las clases")[
  - *Diagrama:* distancia a la imagen de persistencia del profesor: #dato[0,28] con KD → #box(dato[0,03–0,04]) con KD+Top comparando imágenes de persistencia.
  - *Vecinos:* aristas cortas del MST que unen la misma clase: profesor #dato[91,8~%] · KD #dato[61,1~%] · KD+Top (imágenes de persistencia) #dato[50~%].
  - Linealmente, las clases siguen siendo separables (b).
  #align(center, image("../figs/fig3_diagrama_vs_clases.png", height: 60%))
]

#diapo(id: "pedro-21-sin-etiquetas", owner: quien, title: "Solo topología, sin etiquetas")[
  - Entrenamos *solo* con la pérdida topológica: sin etiquetas y sin las salidas del profesor.
  - Evaluamos con un clasificador lineal sobre las características congeladas (cabeza de sondeo).
  #v(.6em)
  #align(center)[
    #set text(size: 1.05em)
    #table(
      columns: (auto, auto),
      stroke: none,
      align: (left, right),
      inset: (x: 1em, y: .45em),
      table.hline(stroke: .6pt),
      [Estudiante sin entrenar], [38,1 %],
      [Solo comparar imágenes de persistencia], [#dato[21,37 ± 1,23 %]],
      [Solo pérdida por MST], [#dato[79,52 ± 0,08 %]],
      table.hline(stroke: .6pt),
    )
  ]
  - Comparar imágenes de persistencia queda *por debajo de una red sin entrenar*; la pérdida por MST
    aprende las clases *sin etiquetas*.
  - *Conclusión:* copiar la imagen de persistencia no basta; importa *qué imágenes van juntas*.
]
