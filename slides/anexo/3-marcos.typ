#import "../lib.typ": *
#import "../diagramas/topo.typ": mst-ordenado, barras-h0

#let quien = "Marcos"

= Anexo · preguntas sobre la técnica

#diapo(id: "ahumada-06-mst", owner: "Marcos", parte: "anexo", title: "H0 se lee en el árbol de expansión mínima")[
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 1.5em,
    align: center + horizon,
    mst-ordenado(escala: 1.45), barras-h0(escala: 1.5),
    text(size: .75em)[*Kruskal*: recorre las aristas de más corta a más larga y añade cada una si une dos componentes distintas.],
    text(size: .75em)[*Código de barras de $H_0$*: la arista $k$ mata una componente en $r = d_k$. Queda una barra infinita.],
  )
  #v(.3em)
  $ {d_1, ..., d_(n-1)} = {d(x_i, x_j) : (i, j) in E_"MST"} $
  #v(1fr)
  #text(size: .6em, fill: palette.muted)[Ejemplo ilustrativo con 12 puntos: las aristas 1–9 unen puntos de un mismo grupo; la 10 y la 11 (discontinuas, barras rojas) fusionan grupos. Para comparar redes, normalizamos las distancias por la distancia media entre pares.]
]

#pregunta(
  id: "q-marcos-01-h1",
  owner: quien,
  title: "¿Por qué solo H0 y no también H1?",
  fuente: [Informe §TopKD, "Pérdida topológica" (ablación del artículo de Kim et al., 2024).],
)[
  - $H_0$ son las componentes conexas: en clasificación, idealmente cada componente persistente es una clase.
  - El artículo lo comprueba: solo $H_0$ da 71,58 % frente a 71,36 % con $H_0$ y $H_1$.
  - Su argumento: $H_1$ no aporta información relevante y emborrona el diagrama.
  - Además, $H_0$ admite el cálculo exacto y diferenciable por el MST.
]

#pregunta(
  id: "q-marcos-02-ripsnet",
  owner: quien,
  title: "Sin RipsNet, ¿es justa la comparación con el artículo?",
  fuente: [Informe §TopKD, "Cálculo exacto del diagrama de persistencia frente a RipsNet"; §Introducción.],
)[
  - Usamos la persistencia *exacta*: medimos el efecto de destilar la topología sin el error de aproximación de una red auxiliar.
  - El propio artículo reconoce que la imagen exacta de un lote de 64 cuesta 1,07 ms con Gudhi.
  - No replicamos su configuración (CIFAR-10, ResNet-8 podada, comparar imágenes de persistencia con nuestra normalización):
    comparamos tendencias, no cifras.
  #a-preparar[Si RipsNet, al suavizar, pudiera actuar como regularizador que ayude en precisión.]
]

#pregunta(
  id: "q-marcos-03-diferenciable",
  owner: quien,
  title: "¿Qué pasa cuando el MST cambia o hay empates? ¿Es diferenciable?",
  fuente: [Informe §TopKD, "Árbol de expansión mínima"; ADR 0004 del repositorio.],
)[
  - Dentro de una región donde el MST no cambia, cada muerte es una distancia: diferenciable en las posiciones.
  - Al cambiar el MST, la selección de aristas salta y el gradiente cambia de régimen, como una ReLU en su codo.
  - La parte combinatoria no tiene derivada útil con ninguna librería; el gradiente pasa solo por los valores seleccionados (ADR 0004).
  #a-preparar[La memoria dice que el conjunto de fallo "debería ser de medida 0": cerrar el argumento (los empates
    exigen igualdades entre distancias).]
]

#pregunta(
  id: "q-marcos-04-coste",
  owner: quien,
  title: "¿Cuánto cuesta calcular la pérdida topológica?",
  fuente: [Informe §TopKD; ADR 0004 del repositorio.],
)[
  - 64 puntos: matriz de 2016 distancias, MST con Kruskal sobre la copia sin gradiente.
  - Medido en el proyecto (ADR 0004): unos 4,5–6 ms por lote en GPU para los tres pares de capas, sobre todo por la
    copia GPU → CPU del MST; memoria despreciable.
]

#pregunta(
  id: "q-marcos-05-topologica",
  owner: quien,
  title: "¿La pérdida por MST sigue siendo topológica o ya es métrica?",
  fuente: [Informe §Destilación topológica con correspondencias; Moor et al. (2020).],
)[
  - Compara *distancias* entre pares concretos, pero solo en los pares que la topología selecciona: las aristas
    del MST, que definen $H_0$.
  - Es la idea de _Topological Autoencoders_ (Moor et al.) restringida a $H_0$.
  - Diferencia con comparar imágenes de persistencia: no es invariante a permutaciones; sabe qué imagen es cada punto.
  #a-preparar[Cómo presentarla: "pérdida métrica guiada por la topología" frente a "topológica" en sentido estricto.]
]

#pregunta(
  id: "q-marcos-06-gromov",
  owner: quien,
  title: "Si la pérdida por MST es cero, ¿las dos nubes son isométricas?",
  fuente: [Informe §Destilación topológica con correspondencias.],
)[
  - $cal(L)_"MST" = 0$ implica que las distancias normalizadas coinciden en las aristas de *ambos* MST.
  - No fija las distancias fuera de esos 63 + 63 pares: no implica isometría.
  #a-preparar[Argumento propuesto en la revisión (no está en la memoria, comprobar): si $cal(L)_"MST" = 0$,
    $w_S (E_S) <= w_S (E_T) = w_T (E_T) <= w_T (E_S) = w_S (E_S)$, así que $E_T$ también es MST de $X_S$ y los
    diagramas $H_0$ normalizados coinciden. Relación con Gromov–Hausdorff: no está en el temario indexado.]
]

#pregunta(
  id: "q-marcos-07-solo-mst",
  owner: quien,
  title: "¿Por qué solo las aristas del MST y para qué sirve el término L_S?",
  fuente: [Informe §Destilación topológica con correspondencias.],
)[
  - Todos los pares (2016) son caros y obligan a copiar distancias irrelevantes (un camión concreto frente a un caballo concreto).
  - Las aristas del MST son exactamente las que definen $H_0$: las cortas unen vecinos, las largas separan clases.
  - $cal(L)_T$ solo mira el MST del profesor: si el estudiante acerca otro par hasta unirlo en su MST, no se entera;
    $cal(L)_S$ mira el MST del estudiante y lo penaliza. Un par que se aleja fuera de ambos MST no se ve.
]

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
