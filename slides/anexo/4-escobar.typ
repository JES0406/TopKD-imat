#import "../lib.typ": *

#let quien = "Escobar"

= Anexo · preguntas sobre los experimentos

#pregunta(
  id: "q-escobar-01-64-puntos",
  owner: quien,
  title: "¿Bastan 64 puntos para describir la topología de una nube en ℝ⁶⁴?",
  fuente: [Informe §TopKD; `results/scratch_grid/README.md`; ADR 0004 del repositorio.],
)[
  - 64 es el tamaño de lote del artículo y el de nuestro entrenamiento; cambiarlo cambia también la topología.
  - Cada lote da una estimación ruidosa; el entrenamiento promedia sobre muchos lotes y las métricas se miden
    en todo el test, por lotes de 64.
  - Medido en el profesor (ADR 0004): con lotes equilibrados de 80 el objetivo $H_0$ varía menos entre lotes
    (−8 / −18 / −27 % en el MSE de la imagen, por par de capas). No se adoptó.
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
  fuente: [`results/scratch_grid/README.md`; `results/search_last-pair/README.md`.],
)[
  - Búsqueda con semilla 0, 60 épocas, KD+Top con etiquetas: `w_kd` ∈ {1, 2, 4} × `w_top` por pérdida, más un
    control KD en cada `w_kd`.
  - Criterio: mejor precisión de *validación* en la última época, nunca test.
  - Elegido para todo: `w_kd` 2 y `w_top` 1 en ambas pérdidas (ablación de tres pares: `w_top` 3, el mismo peso en el último par). Sin etiquetas se heredan (no hay CE que equilibrar).
  - Fijos sin buscar: temperatura 4, lote 64, lr 0,1, SGD con weight decay 5e-4.
]

#pregunta(
  id: "q-escobar-04-ultimo-par",
  owner: quien,
  title: "¿Por qué la pérdida solo en el último par de capas?",
  fuente: [Informe §Metodología y §Resultados; ADR 0004 y ADR 0007 del repositorio.],
)[
  - Es la configuración que mejores resultados dio en las pruebas previas (informe).
  - Es el par que alimenta al clasificador: ahí es donde esperamos ver las clases como componentes.
  - Ablación con los tres pares (KD+Top `h0-matched`, sin etiquetas): 86,31 ± 0,26, en el rango de KD.
]

#pregunta(
  id: "q-escobar-05-epocas",
  owner: quien,
  title: "¿Por qué 60 épocas?",
  fuente: [`docs/plan.md`, decisiones de W4.],
)[
  - Se compararon 30 y 60 épocas en tres configuraciones de referencia.
  - Regla fijada antes de mirar: pasar a 60 si la ganancia media en validación superaba 0,5 puntos.
  - La ganancia fue de +1,13 puntos ⇒ 60 épocas para todas las condiciones.
]

#pregunta(
  id: "q-escobar-06-sonda",
  owner: quien,
  title: "¿Cómo evaluáis un modelo entrenado sin etiquetas?",
  fuente: [Informe §Entrenamiento sin etiquetas; `results/scratch_grid/README.md`; `src/topkd_imat/training/probe.py`.],
)[
  - Sin etiquetas ni salidas del profesor, la cabeza del estudiante no recibe señal: no se puede usar su precisión.
  - Ajustamos una *cabeza de sondeo* (clasificador lineal) sobre las características congeladas del último par, con L-BFGS
    sobre el conjunto de entrenamiento, y medimos en test.
  - Referencias: estudiante sin entrenar 38,1 %; profesor 94,29 % con la misma cabeza de sondeo.
]
