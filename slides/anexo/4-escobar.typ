#import "../lib.typ": *
#import "../diagramas/topo.typ": precision-chart

#let quien = "Escobar"

= Anexo · preguntas sobre los experimentos

#diapo(id: "escobar-16b-protocolo", owner: quien, parte: "anexo", title: "Cómo lo medimos")[
  #v(.5em)
  - CIFAR-10 · profesor ResNet-56 (94,37 %) → estudiante ResNet-8 *desde cero*.
  - Pérdida topológica en el *último par de capas*.
  - 11 + 4 configuraciones × *3 semillas* = *45 entrenamientos*.
  - Medimos: precisión en test, *cabeza de sondeo* cuando no hay etiquetas, y la estructura del MST.
]

#diapo(id: "escobar-17-grafico", owner: quien, parte: "anexo", title: "Conclusión: la topología ayuda si sabe qué punto es cuál")[
  #grid(
    columns: (2.3fr, 1fr),
    column-gutter: 1em,
    align: horizon,
    precision-chart(escala: .92),
    [
      #set text(size: .78em)
      #text(fill: palette.accent)[●] con etiquetas \
      #text(fill: palette.accent)[○] sin etiquetas \
      #text(fill: palette.accent)[◇] solo topología#super[†]
      #v(.6em)
      - Solo imágenes de persistencia: #dato[21,37~%], peor que sin entrenar (38,1~%).
      - Pérdida por MST: #dato[79,52~%] *sin etiquetas*.
      - La topología sirve si le decimos *qué punto es cuál*.
      - Junto a KD, no mejora a KD.
    ],
  )
  #v(1fr)
  #text(size: .6em, fill: palette.muted)[Media ± desviación típica, 3 semillas. Eje cortado. #super[†] Cabeza de sondeo (clasificador lineal sobre las características congeladas); en los modelos entrenados casi coincide con la precisión en test (Baseline: 85,59 frente a 85,30). Tabla en la siguiente diapositiva.]
]

#diapo(id: "escobar-17-precision", owner: quien, title: "Precisión de clasificación: tabla", parte: "anexo")[
  #grid(
    columns: (1.3fr, 1fr),
    gutter: 1.2em,
    [
      #set text(size: .68em)
      #table(
        columns: (1fr, auto),
        stroke: none,
        align: (left, right),
        table.hline(stroke: .6pt),
        [*Configuración*], [*Precisión (%)*],
        table.hline(stroke: .4pt),
        [Baseline, con etiquetas], [85,30 ± 0,19],
        [KD, con etiquetas], [86,10 ± 0,02],
        [KD, sin etiquetas], [86,09 ± 0,21],
        [Top (imágenes de persistencia), con etiquetas], [83,19 ± 0,58],
        [Top (pérdida por MST), con etiquetas], [84,95 ± 0,27],
        [Top (imágenes de persistencia), sin etiquetas#super[†]], [21,37 ± 1,23],
        [Top (pérdida por MST), sin etiquetas#super[†]], [79,52 ± 0,08],
        [KD+Top (imágenes de persistencia), con etiquetas], [85,62 ± 0,36],
        [KD+Top (imágenes de persistencia), sin etiquetas], [85,62 ± 0,25],
        [KD+Top (pérdida por MST), con etiquetas], [85,85 ± 0,41],
        [KD+Top (pérdida por MST), sin etiquetas], [85,99 ± 0,23],
        [KD+Top (pérdida por MST), tres pares, sin etiquetas], [86,31 ± 0,26],
        table.hline(stroke: .6pt),
      )
      #text(size: .85em, fill: palette.muted)[Media ± desviación típica de tres semillas. #super[†] Cabeza de sondeo; estudiante sin entrenar: 38,1.]
    ],
    [
      - KD mejora el Baseline en #dato[0,80] puntos, *con y sin etiquetas*.
      - KD+Top supera al Baseline casi siempre, pero *no mejora a KD*.
      - Tres pares: 86,31 %, diferencia con KD pequeña frente a la variabilidad entre semillas.
    ],
  )
]

#pregunta(
  id: "q-escobar-02-semillas",
  owner: quien,
  title: "Con 3 semillas, ¿son significativas las diferencias?",
  fuente: [Informe §Resultados, tabla de precisión.],
)[
  - KD frente a Baseline: 86,10 ± 0,02 frente a 85,30 ± 0,19.
  - KD+Top frente a KD: diferencias pequeñas frente a la variabilidad entre semillas; no afirmamos mejora.
  - Tres pares, sin etiquetas: 86,31 ± 0,26, la diferencia con KD es pequeña en relación con esa variabilidad.
  #a-preparar[No hay test estadístico formal en la memoria.]
]

#pregunta(
  id: "q-escobar-03-pesos",
  owner: quien,
  title: "¿Cómo elegisteis w_kd y w_top?",
  fuente: [`docs/plan.md` (decisiones de W4); `results/search_h0-pi-norm_all-pairs/` y `results/search_last-pair/` (README).],
)[
  #set text(size: .92em)
  Tres búsquedas, siempre por precisión de *validación* (nunca test):
  + *Primer barrido* (estudiante preentrenado, 30 épocas, pérdida H0 inicial): `w_top` ∈ {0,01; 0,1; 1};
    criterio: el mayor `w_top` con KD+Top ≥ KD en validación (1 no lo cumplía).
  + *Primera pasada desde cero* (comparar imágenes de persistencia en los tres pares, 60 épocas, semilla 0):
    `w_top` ∈ {3, 10, 30, 100} con `w_kd` 1 y {3, 10} con `w_kd` 2, más controles KD; después se acotó.
  + *Segunda pasada* (solo último par): comparar imágenes de persistencia con `w_top` ∈ {0,3; 1; 3} y pérdida por MST con
    `w_top` ∈ {1, 3, 10}, × `w_kd` ∈ {1, 2, 4}: 21 configuraciones.
  Resultado para la parrilla final: `w_kd` 2 y `w_top` 1 en ambas pérdidas (tres pares: `w_top` 3).
  Fijos sin buscar: temperatura 4, lote 64, lr 0,1.
]

#pregunta(
  id: "q-escobar-04-ultimo-par",
  owner: quien,
  title: "¿Por qué la pérdida solo en el último par de capas?",
  fuente: [Informe §Metodología y §Resultados; ADR 0007 y `results/layer_topology/` del repositorio (no está en la memoria).],
)[
  - Es la configuración que mejores resultados dio en las pruebas previas (informe).
  - *En los pares 1 y 2 no hay estructura que destilar, ni en el profesor* (ADR 0007): sus nubes no se
    organizan por clase (centroide más cercano: 38 % y 55 %) y su persistencia $H_1$–$H_4$ no se distingue
    de la de nubes gaussianas con la misma covarianza. Con KD, el estudiante ya coincide ahí con el profesor.
  - El último par alimenta al clasificador: ahí el profesor tiene sus 10 clases como componentes.
  - Ablación con los tres pares (KD+Top con pérdida por MST, sin etiquetas): 86,31 ± 0,26, en el rango de KD.
]

#pregunta(
  id: "q-escobar-05-epocas",
  owner: quien,
  title: "¿Por qué 60 épocas?",
  fuente: [`docs/plan.md`, decisiones de W4.],
)[
  - *Solo comparamos 30 y 60 épocas*, en tres configuraciones de referencia. No probamos más de 60.
  - Regla fijada antes de mirar: pasar a 60 si la ganancia media en validación superaba 0,5 puntos.
    La ganancia fue de +1,13 puntos ⇒ 60 épocas para todas las condiciones.
  - Por tanto justificamos 60 frente a 30, *no* que 60 sea suficiente: con más épocas podría seguir mejorando.
]

#pregunta(
  id: "q-escobar-06-sonda",
  owner: quien,
  title: "¿Qué es la cabeza de sondeo y por qué la usamos?",
  fuente: [Informe §Entrenamiento sin etiquetas; `src/topkd_imat/training/probe.py`; `results/scratch_grid/README.md`.],
)[
  #set text(size: .92em)
  - *Problema*: entrenado solo con la pérdida topológica, la última capa del estudiante (la que da las clases)
    no recibe señal. Su precisión no dice nada; lo que queremos saber es si las *características* sirven.
  - *Cabeza de sondeo*: congelamos el estudiante y entrenamos *solo* un clasificador lineal nuevo sobre las
    64 características del último par:
    $ hat(y) = W z + b, quad z = (f(x) - mu) \/ sigma, quad W in RR^(10 times 64) $
    con entropía cruzada + penalización $lambda ||W||^2$, ajustado con L-BFGS en el conjunto de entrenamiento
    y evaluado en test.
  - Mide *separabilidad lineal*: cuánta información de clase es accesible linealmente. La misma medida para
    todos: profesor 94,29 %, estudiante sin entrenar 38,1 %.
]
