#import "../lib.typ": *

#let quien = "Ahumada"

= Anexo · preguntas sobre fundamentos

#pregunta(
  id: "q-ahumada-01-complejos",
  owner: quien,
  title: "¿Por qué Vietoris–Rips y no Čech o Alfa?",
  fuente: [GI Tema 1, Topología (2026-27), pp. 44–49; informe §TopKD, "Árbol de expansión mínima".],
)[
  - Temario: Alfa es la versión eficiente de Čech (solo aristas de la triangulación de Delaunay) y sus
    homologías persistentes coinciden. VR es el complejo transitivo: mucho más rápido, el más usado en la práctica.
  - Para $H_0$ solo importan las aristas: la persistencia $H_0$ de VR es la del complejo Alfa salvo la escala
    del parámetro (informe).
  - Y en $H_0$ no hace falta construir ningún complejo: las muertes son las aristas del MST.
]

#pregunta(
  id: "q-ahumada-02-estabilidad",
  owner: quien,
  title: "¿Es estable lo que comparáis frente a pequeñas perturbaciones de la nube?",
  fuente: [GI Tema 1, Topología (2026-27), pp. 44–49 (Wasserstein, bottleneck y continuidad).],
)[
  - Temario: la aplicación $cal(X) |-> op("PD")(cal(X))$ es continua para la distancia de Wasserstein $W_p$
    (y $W_infinity$ es la distancia bottleneck).
  - Así, nubes parecidas dan diagramas parecidos: tiene sentido usar el diagrama como objetivo.
  #a-preparar[Estabilidad de la imagen de persistencia frente al diagrama: ver Adams et al. (2017), citado en la memoria.]
]

#pregunta(
  id: "q-ahumada-03-mst-h0",
  owner: quien,
  title: "¿Por qué las muertes de H0 son exactamente las aristas del MST?",
  fuente: [Informe §Fundamentos, "Cálculo de H0 con el árbol de expansión mínima"; §TopKD, "Árbol de expansión mínima".],
)[
  - Al crecer $r$, una componente muere cuando aparece una arista que une dos componentes hasta entonces separadas.
  - Kruskal recorre las aristas por longitud creciente y acepta solo las que unen componentes distintas:
    simula exactamente esa filtración en $H_0$.
  - Las $n - 1$ aristas aceptadas forman el MST y sus longitudes son los $n - 1$ tiempos de muerte.
  - En el código, las muertes se comprueban contra gudhi/ripser en los tests (ADR 0004).
]

#pregunta(
  id: "q-ahumada-04-normalizacion",
  owner: quien,
  title: "¿Por qué normalizar por la distancia media entre pares?",
  fuente: [Informe §Fundamentos; `src/topkd_imat/topology/paper_pi.py` y ADR 0006 del repositorio.],
)[
  - Profesor y estudiante tienen escalas internas distintas; sin normalizar, compararíamos tamaños y no formas.
  - Repo (ADR 0006): con distancias sin normalizar, las muertes de un estudiante desde cero caen por debajo del
    rango del profesor y apenas reciben gradiente.
  - Tras normalizar, la distancia media es 1; la rejilla de la imagen se fija en $[0, 2]$.
  #a-preparar[Por qué la media y no el diámetro u otra escala robusta.]
]

#pregunta(
  id: "q-ahumada-05-pi-parametros",
  owner: quien,
  title: "¿Qué peso y qué σ usa la imagen de persistencia? ¿Qué se pierde?",
  fuente: [GI Tema 1 (2026-27), pp. 50–51; `src/topkd_imat/topology/paper_pi.py` (ADR 0006).],
)[
  - Temario: $p_D (x, y) = sum_i w(b_i, p_i) g_((b_i, p_i))(x, y)$, con $w$ la persistencia normalizada y un núcleo
    gaussiano de parámetro $sigma$; después se discretiza.
  - Comparar imágenes de persistencia: peso $w(p) = p$; $sigma$ = percentil 20 de las diferencias no nulas entre muertes del profesor;
    200 celdas en $[0, 2]$; se divide por un máximo calibrado en el profesor.
  - Se pierde *qué punto es cada imagen*: la imagen es invariante a permutaciones (base de la pérdida por MST).
]

#pregunta(
  id: "q-ahumada-06-geodesica",
  owner: quien,
  title: "¿Por qué distancia euclídea y no geodésica en el espacio latente?",
  fuente: [GI Tema 4, Aprendizaje de variedades, pp. 0–5 y 13–28; do Carmo, _Riemannian Geometry_, Def. 2.4, p. 160.],
)[
  - Temario: si los datos viven en una subvariedad $M$, la distancia natural es la intrínseca: el ínfimo de las
    longitudes de las curvas que unen dos puntos (do Carmo).
  - Temario (UMAP): con radio fijo hay problemas si la densidad varía, y se adapta el radio a cada punto.
  #a-preparar[La memoria no justifica la elección. Posibles argumentos, a verificar: es diferenciable y barata, y con
    64 puntos por lote es difícil estimar geodésicas con un grafo de vecinos.]
]

#pregunta(
  id: "q-ahumada-07-variedad",
  owner: quien,
  title: "¿Qué dice la hipótesis de la variedad sobre vuestras nubes?",
  fuente: [GI Tema 4, Aprendizaje de variedades, pp. 0–5; informe §Comparación de las representaciones topológicas.],
)[
  - Temario: los datos de $RR^n$ viven cerca de una subvariedad $M$ con $dim M = m << n$, más ruido transversal.
  - Informe: comparando imágenes de persistencia la varianza se concentra en pocas direcciones (dimensión efectiva ≈ 2,7 frente a
    12,0 de KD): compatible con aproximar el descriptor mediante una representación de baja dimensión (semilla 0).
  #a-preparar[La dimensión efectiva es una medida lineal (PCA), no una estimación de la dimensión intrínseca de $M$.]
]

#pregunta(
  id: "q-ahumada-08-kd-fisher",
  owner: quien,
  title: "¿Qué tiene que ver la KD con la geometría de la información?",
  fuente: [Amari, _Information Geometry and Its Applications_, §3.5, pp. 72–76; `src/topkd_imat/training/kd.py`.],
)[
  - Nuestra pérdida KD es $T^2 dot op("KL")(op("softmax")(z_T \/ T) || op("softmax")(z_S \/ T))$ con $T = 4$: una
    divergencia entre distribuciones del símplice de 10 clases.
  - Amari: localmente $D_"KL" [xi : xi + d xi] = 1/2 g_(i j) d xi^i d xi^j$, con $g$ la *métrica de Fisher*,
    la única métrica invariante salvo una constante (Chentsov).
  - A segundo orden, la KD mide la separación entre las salidas con la métrica de Fisher (no es su distancia
    geodésica); TopKD añade la geometría de las representaciones internas.
]
