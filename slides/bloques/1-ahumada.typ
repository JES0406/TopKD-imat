#import "../lib.typ": *
#import "../diagramas/nube.typ": nube-mst
#import "../diagramas/topo.typ": diagrama-h0, imagen-h0

#let quien = "Ahumada"

= Introducción y fundamentos

#diapo(id: "ahumada-01-motivacion", owner: quien, title: "Motivación")[
  - Los grandes avances recientes en IA se apoyan en *modelos enormes* y mucho cómputo.
  - Quien usa los modelos a menudo no puede desplegarlos, o necesita modelos *más rápidos y baratos*.
  - *Destilación de conocimiento*: aprovechar un modelo grande ya entrenado (*profesor*) para
    entrenar uno pequeño (*estudiante*).
  - El estudiante usa las predicciones del profesor como información adicional y suele mejorar
    respecto a entrenarse solo.
]

#diapo(id: "ahumada-02-resumen", owner: quien, title: "De KD a TopKD, y qué aportamos")[
  - *KD clásica* (Hinton et al., 2015): el estudiante reproduce las distribuciones de probabilidad del profesor.
  - Variantes posteriores transfieren también *cómo construye el profesor sus representaciones internas*.
  - *TopKD* (Kim et al., 2024): pérdida que compara las *imágenes de persistencia* de profesor y estudiante,
    aproximadas con *RipsNet*. Resultados positivos en CIFAR-100 e ImageNet-1K.
  #v(.4em)
  *Nuestro trabajo*, sobre CIFAR-10:
  + Solo homología de dimensión cero, calculada *de forma exacta* con el árbol de expansión mínima (sin red auxiliar).
  + Una segunda pérdida que usa la *correspondencia entre puntos* (inspirada en Moor et al., 2020).
]

#diapo(id: "ahumada-03-nube", owner: quien, title: "Representaciones internas como nubes de puntos")[
  #let etapa(n) = block(width: 100%, inset: .45em, radius: 4pt, fill: palette.accent-light, stroke: .8pt + palette.accent,
    align(center, text(size: .75em)[*etapa #n*]))
  #let nube(n, d) = align(center)[
    #image("../figs/umap_par" + str(n) + ".png", width: 88%)
    #v(-.4em)
    #text(size: .72em)[par #n · $RR^#d$]
  ]
  #let flecha = text(size: 1.6em, fill: palette.muted)[→]
  #grid(
    columns: (1.25fr, auto, 1fr, auto, 1fr, auto, 1fr),
    column-gutter: .35em,
    row-gutter: .3em,
    align: center + horizon,
    image("../figs/cifar_collage.png", width: 100%), flecha, etapa(1), flecha, etapa(2), flecha, etapa(3),
    text(size: .72em)[imágenes de CIFAR-10], [], text(size: 1.2em, fill: palette.muted)[↓], [],
    text(size: 1.2em, fill: palette.muted)[↓], [], text(size: 1.2em, fill: palette.muted)[↓],
    [], [], nube(1, 16), [], nube(2, 32), [], nube(3, 64),
  )
  #v(1fr)
  #text(size: .85em)[Cada imagen es un punto: $X = {f(x_1), ..., f(x_n)} subset RR^d$, una nube por etapa y por red ($X_T$, $X_S$).]
  #text(size: .6em, fill: palette.muted)[\ Nubes del profesor (ResNet-56) para 1000 imágenes de test, proyectadas a 2D con UMAP solo para dibujarlas; cada color es una clase.]
]

#diapo(id: "ahumada-04-vr", owner: quien, title: "De la nube a su imagen de persistencia")[
  #let flecha = text(size: 2em, fill: palette.muted)[→]
  #v(.6em)
  #grid(
    columns: (1fr, auto, 1fr, auto, 1fr),
    column-gutter: .6em,
    align: center + horizon,
    nube-mst(escala: 1.0), flecha, diagrama-h0(escala: 1.45), flecha, imagen-h0(escala: 1.45),
  )
  #v(.4em)
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 1.2em,
    text(size: .78em)[*Nube de puntos.* Filtración de Vietoris–Rips: unimos los puntos a distancia $<= r$ y hacemos crecer $r$.],
    text(size: .78em)[*Diagrama de persistencia $H_0$.* Todas las componentes nacen en $0$; cada punto es una muerte $d_i$.],
    text(size: .78em)[*Imagen de persistencia.* Una gaussiana por muerte, ponderada por su persistencia: un vector de tamaño fijo.],
  )
  #v(1fr)
  #text(size: .6em, fill: palette.muted)[Ejemplo ilustrativo con una nube pequeña; en rojo, las dos muertes más tardías (fusiones entre grupos).]
]

#diapo(id: "ahumada-05-persistencia", owner: quien, title: "Homología persistente y H0")[
  - Una característica *nace* en $b_i$ y *muere* en $d_i$; su *persistencia* es $p_i = d_i - b_i$.
    Los pares $(b_i, d_i)$ forman el diagrama de persistencia $op("PD")_k (X)$.
  - *$H_0$ = componentes conexas.* En $r = 0$ nacen $n$ componentes; se van uniendo hasta que queda una,
    de persistencia infinita.
  - Todos los nacimientos son $0$ ⇒ basta con las $n - 1$ muertes:
  $ op("PD")_0 (X) = {d_1, d_2, ..., d_(n-1)} $
]


#diapo(id: "ahumada-07-pi", owner: quien, title: "Imágenes de persistencia")[
  - Un diagrama no es un vector de tamaño fijo: no se puede meter directamente en una pérdida.
  - *Imagen de persistencia* (Adams et al., 2017): una gaussiana por punto del diagrama, centrada en su
    persistencia y ponderada por su importancia; se suman y se discretizan.
  - Con $H_0$ todos los nacimientos son $0$ ⇒ la imagen es *unidimensional*.
  #align(center)[
    #image("../figs/persistence-example.png", width: 92%)
    #text(size: .6em, fill: palette.muted)[Profesor, estudiante al inicio y en el paso 300 (problema reducido); a la derecha, intensidad frente a persistencia.]
  ]
]
