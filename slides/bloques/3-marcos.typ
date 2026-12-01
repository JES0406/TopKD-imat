#import "../lib.typ": *
#import "../diagramas/nube.typ": nube-mst, grupos
#import "../diagramas/topo.typ": mst-ordenado, barras-h0

#let quien = "Marcos"

= La técnica: TopKD y nuestra variante

#diapo(id: "marcos-10-kd", owner: quien, title: "Destilación de conocimiento (KD)")[
  - Dos modelos: un *profesor* ya entrenado y un *estudiante* más pequeño que debería replicar su comportamiento.
  - Entrenamiento estándar: el estudiante aprende de las etiquetas con *entropía cruzada* (CE).
  - *KD*: se añade una pérdida que obliga al estudiante a imitar las *salidas del profesor*, es decir,
    la probabilidad que asigna a cada clase.
  - *TopKD*: además, que imite la *forma* de las representaciones internas del profesor.
]

#diapo(id: "marcos-11-topkd", owner: quien, title: "TopKD: pares de capas y pérdida total")[
  #grid(
    columns: (1fr, 1fr),
    gutter: 1.2em,
    [
      #set text(size: .75em)
      #table(
        columns: 3,
        stroke: none,
        align: (left, center, center),
        table.hline(stroke: .6pt),
        [], [*Profesor ResNet-56*], [*Estudiante ResNet-8*],
        table.hline(stroke: .4pt),
        [Etapas (pares de capas)], [3], [3],
        [Canales por etapa], [16/32/64], [16/32/64],
        [Bloques por etapa], [9], [1],
        [Parámetros], [855.770], [78.042],
        table.hline(stroke: .6pt),
      )
    ],
    [
      - Mismo número de etapas y misma dimensión de salida ⇒ podemos emparejar capas: *pares de capas* (Layer Pairs).
      - Un lote de 64 imágenes tras la primera etapa da 64 puntos en $RR^16$: la *nube de puntos del estado latente*.
    ],
  )
  #v(.6em)
  $ cal(L)_"TopKD" = w_"CE" dot cal(L)_"CE" + w_"KD" dot cal(L)_"KD" + w_"top" dot cal(L)_"top" $
  - $cal(L)_"top"$ en el artículo: MSE entre las imágenes de persistencia ($H_0$) de profesor y estudiante.
]

#diapo(id: "marcos-12-ripsnet", owner: quien, title: "Persistencia exacta en lugar de RipsNet")[
  - El artículo no calcula la filtración de Vietoris–Rips: usa *RipsNet* (Surrel et al., 2022), una red que
    predice la imagen de persistencia a partir de la nube y que se congela antes de destilar.
  - Pero su propia Tabla 13: Gudhi calcula la imagen *exacta* de un lote de 64 en *1,07 ms*,
    despreciable frente a un paso de entrenamiento (lo reconocen en el apéndice F.1 para $H_0$).
  - Problema: Gudhi *no registra el gradiente*, y la pérdida tiene que ser diferenciable.
  - Nuestra solución: calcular $H_0$ exacto *de forma diferenciable* con el MST.
]

#diapo(id: "ahumada-06-mst", owner: "Marcos", title: "H0 se lee en el árbol de expansión mínima")[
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

#diapo(id: "marcos-13-diferenciable", owner: quien, title: "Persistencia H0 diferenciable con el MST")[
  - 64 puntos, todos nacen en $0$ ⇒ persistencia = muerte; la componente infinita se ignora ⇒ *63 muertes*.
  - Con 10 clases bien separadas esperaríamos 54 muertes rápidas y 9 lentas (fusiones entre clases).
  - Las 63 muertes son las longitudes de las aristas del MST (algoritmo de *Kruskal*). Dos partes:
    + *Combinatoria*: qué aristas forman el MST → SciPy, sobre una copia sin gradiente.
    + *Numérica*: cuánto mide cada arista → se lee de la matriz de distancias de PyTorch, *con* gradiente.
  - El gradiente de cada muerte es el de su distancia: mover dos puntos unidos estira o encoge esa arista.
  - Falla solo cuando el MST cambia de aristas; en la práctica no ha sido relevante.
]

#diapo(id: "marcos-14-permutacion", owner: quien, title: "El hueco: la imagen de persistencia no sabe qué punto es qué imagen")[
  #grid(
    columns: (1fr, 1fr),
    gutter: 1.5em,
    align(center)[
      #nube-mst(escala: .95)
      #text(size: .7em)[Estudiante A: cada grupo, una clase]
    ],
    align(center)[
      #nube-mst(escala: .95, clases: (0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2))
      #text(size: .7em)[Estudiante B: mismos puntos, imágenes permutadas]
    ],
  )
  #v(.3em)
  - Mismas posiciones ⇒ mismo MST, mismo diagrama, *misma imagen de persistencia* ⇒ misma pérdida.
  - Pero en B cada imagen cae en un grupo erróneo. Queremos que las imágenes cercanas para el profesor
    lo sean también para el estudiante.
  #text(size: .6em, fill: palette.muted)[Ejemplo ilustrativo; los colores son las clases de cada imagen.]
]

#diapo(id: "marcos-15-matched", owner: quien, title: "Pérdida con correspondencias: h0-matched")[
  #set text(size: .9em)
  - Mismo lote, mismo orden ⇒ sabemos qué punto es cada imagen: \
    $tilde(d)_T (i, j) = tilde(d)(t_i, t_j)$ y $tilde(d)_S (i, j) = tilde(d)(s_i, s_j)$.
  - Comparar *todos* los pares (2016) es caro y obliga a copiar distancias irrelevantes. Usamos solo las
    *63 aristas del MST*: las que definen $H_0$ (cortas = vecinos, largas = entre clases).
  #grid(
    columns: (1fr, 1fr),
    $ cal(L)_T = 1 / (n-1) sum_((i, j) in E_"MST" (X_T)) (tilde(d)_S (i, j) - tilde(d)_T (i, j))^2 $,
    $ cal(L)_S = 1 / (n-1) sum_((i, j) in E_"MST" (X_S)) (tilde(d)_S (i, j) - tilde(d)_T (i, j))^2 $,
  )
  $ cal(L)_"matched" = 1 / 2 (cal(L)_T + cal(L)_S) $
  - $cal(L)_T$ no ve un par que el estudiante acerca hasta unirlo en su propio MST; $cal(L)_S$ sí lo penaliza.
    Inspirada en Moor et al. (_Topological Autoencoders_), restringida a $H_0$.
]
