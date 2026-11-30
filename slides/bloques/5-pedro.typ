#import "../lib.typ": *

#let quien = "Pedro"

= Análisis y conclusiones

#diapo(id: "pedro-18-pi", owner: quien, title: "h0-pi-norm sí copia la imagen de persistencia")[
  #grid(
    columns: (1fr, 1.35fr),
    gutter: 1em,
    [
      - Distancia medida con la propia pérdida: ≈ #dato[0,28] con KD → #dato[0,03–0,04] con KD+Top `h0-pi-norm`.
      - Las curvas de los modelos con `h0-pi-norm` se acercan a la del profesor.
      - Es similitud del *descriptor*, no necesariamente de cómo se reparten las imágenes.
    ],
    align(center + horizon, image("../figs/fig7_imagenes_persistencia.png", width: 100%)),
  )
]

#diapo(id: "pedro-19-clases", owner: quien, title: "…pero no la organización por clases")[
  Aristas cortas del MST que unen imágenes de la *misma clase*: profesor #dato[91,8 %] · KD #dato[61,1 %] ·
  KD+Top `h0-pi-norm` #dato[50 %] · KD+Top `h0-matched` (con etiquetas) #dato[63,5 %]. \
  Centroide de clase más cercano: 81,8 % con KD → 61,5 % con `h0-pi-norm`.
  #align(center, image("../figs/fig3_diagrama_vs_clases.png", height: 64%))
]

#diapo(id: "pedro-20-dimension", owner: quien, title: "h0-pi-norm comprime la geometría")[
  - La varianza de KD+Top `h0-pi-norm` se concentra en menos direcciones que en KD:
    dimensión efectiva ≈ #dato[2,7] frente a #dato[12,0] (semilla 0).
  - Compatible con aproximar el descriptor topológico mediante una representación de baja dimensión.
  #align(center, image("../figs/fig4_dimension.png", height: 62%))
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
      [Solo `h0-pi-norm`], [#dato[21,37 ± 1,23 %]],
      [Solo `h0-matched`], [#dato[79,52 ± 0,08 %]],
      table.hline(stroke: .6pt),
    )
  ]
  - `h0-pi-norm` queda *por debajo de una red sin entrenar*: minimizar la diferencia entre imágenes de persistencia no garantiza características útiles para clasificar.
  - `h0-matched` aprende representaciones útiles *sin usar etiquetas*: la correspondencia transfiere información del profesor.
]

#diapo(id: "pedro-22-conclusiones", owner: quien, title: "Conclusiones")[
  + *KD convencional basta* para mejorar al estudiante; sus resultados son prácticamente iguales con y sin etiquetas.
  + *Ninguna pérdida topológica mejora de forma consistente* la precisión de KD en CIFAR-10.
  + *Imágenes de persistencia parecidas ≠ mismas relaciones entre imágenes*: `h0-pi-norm` copia las escalas a
    las que se unen las componentes, pero puede hacerlo sin conservar las agrupaciones.
  + *La correspondencia entre puntos importa*: `h0-matched` conserva parte de las relaciones y aprende
    representaciones útiles incluso sin etiquetas.
]
