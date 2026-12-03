#import "../lib.typ": *
#import "../diagramas/topo.typ": resnets

#let quien = "Mario"

= Datos y modelos

#diapo(id: "mario-08-datos", owner: quien, title: "Profesor y estudiante: tres pares de capas")[
  #v(1fr)
  #align(center, resnets(escala: 1.45))
  #v(1fr)
  #align(center, text(size: .8em)[
    CIFAR-10 · profesor #dato[94,37 %], 855.770 parámetros · estudiante desde cero, 78.042 parámetros (unas 11 veces menos)
  ])
]

#diapo(id: "mario-09-estudiante", owner: quien, title: "Modelo estudiante: ResNet-8 podada")[
  #grid(
    columns: (1.1fr, 1fr),
    gutter: 1.2em,
    [
      #set text(size: .9em)
      - Podamos una ResNet-20 de CIFAR-100 (68,83 %) hasta una *ResNet-8*. Tras la poda: 1,29 % (azar).
      - En CIFAR-10, los pesos podados conservan información frente a pesos reiniciados.
      - Reentrenada 30 épocas en CIFAR-100 y ajustada en CIFAR-10: 85,63 %.
      - *Tamaño*: 855.770 parámetros el profesor frente a 78.042 el estudiante (unas 11 veces menos).
      - Los resultados que presentamos usan el estudiante *con pesos aleatorios* (scratch).
    ],
    [
      #set text(size: .72em)
      #table(
        columns: (auto, 1fr, auto),
        stroke: none,
        align: (left, left, right),
        table.hline(stroke: .6pt),
        [*\#*], [*Experimento*], [*Precisión*],
        table.hline(stroke: .4pt),
        [1], [Ajustar todos los pesos (CIFAR-10)], [83,52 %],
        [2], [Reiniciar pesos y ajustar], [83,17 %],
        [3], [Congelar pesos, solo nueva cabeza], [52,79 %],
        [4], [Reiniciar pesos, solo nueva cabeza], [38,53 %],
        [5], [ResNet-8 desde cero en CIFAR-100], [52,88 %],
        [6], [Podada reentrenada 30 ép. en CIFAR-100], [57,45 %],
        [7], [Ajustar el modelo 6 en CIFAR-10], [85,63 %],
        table.hline(stroke: .6pt),
      )
      #text(size: .85em, fill: palette.muted)[1–4 en CIFAR-10. Pruebas orientativas con versiones preliminares del entrenamiento.]
    ],
  )
]

#diapo(id: "marcos-12-ripsnet", owner: quien, title: "Cómo calculamos la persistencia")[
  #v(1fr)
  - *El artículo:* filtración de Vietoris–Rips, con la imagen de persistencia *aproximada por RipsNet*,
    una red que la predice a partir de la nube.
  - En un apéndice reconocen que para $H_0$ se puede *calcular directamente*.
  - *Nuestra solución:* ni RipsNet ni una librería de persistencia. Calculamos $H_0$ de forma exacta y
    diferenciable con el *árbol de expansión mínima*.
  #v(1fr)
]
