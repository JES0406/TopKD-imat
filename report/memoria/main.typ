#set page(margin: (x: 2.8cm, y: 3cm), numbering: "1")
#set text(lang: "es", size: 11pt)
#set par(justify: true, leading: 0.8em, spacing: 1.4em, first-line-indent: 0em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set block(above: 2.2em, below: 1.2em)
#show heading.where(level: 2): set block(above: 1.8em, below: 1em)
#show heading.where(level: 3): set block(above: 1.6em, below: 0.9em)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set block(above: 1.3em, below: 1.3em)
#show figure: set block(above: 1.8em, below: 1.8em)
#set enum(spacing: 0.9em)
#show raw.where(block: false): box

#align(center)[
  #v(1em)
  #text(16pt, weight: "bold", hyphenate: false)[TOPOLOGÍA APLICADA A LA DESTILACIÓN DE CONOCIMIENTO]
  #v(0.6em)
  Javier Ahumada, Javier Escobar, Marcos Garrido, Mario Alonso y Pedro Meseguer
  #v(0.4em)
  #text(size: 0.9em)[Código: #link("https://github.com/JES0406/TopKD-imat")[github.com/JES0406/TopKD-imat]]
  #v(1.5em)
]

#outline(title: "Índice", indent: auto, depth: 3)

#pagebreak()

// ---------------------------------------------------------------------------
// Parte de Javi
// ---------------------------------------------------------------------------

= Introducción

Gran parte de los avances en inteligencia artificial en los últimos años han sido posibles gracias a mayores capacidades de computación, que permiten a los grandes laboratorios entrenar modelos enormes capaces de obtener resultados extraordinarios. Sin embargo, muchas veces los usuarios de los modelos no tienen la capacidad de cómputo para desplegar estos modelos tan grandes, o simplemente quieren modelos más rápidos o que gasten menos recursos.

En lugar de entrenar modelos más pequeños de manera independiente, una técnica habitual en el ámbito de la inteligencia artificial es la destilación de conocimiento, que consiste en aprovechar los conocimientos de un gran modelo ya entrenado (llamado profesor) para entrenar un modelo más pequeño (llamado estudiante). Esta técnica aprovecha la mayor capacidad de los grandes modelos para aprender patrones y relaciones complejas que un modelo pequeño tendría muchas dificultades para identificar por sí mismo. Con la destilación, el modelo estudiante aprovecha las predicciones del profesor como una fuente de información adicional durante su entrenamiento, obteniendo a menudo resultados mejores que con un entrenamiento independiente.

La destilación de conocimiento convencional desarrollada por Hinton et al. en 2015 @hinton2015 consiste en entrenar al estudiante para que reproduzca las distribuciones de probabilidad generadas por el profesor. Sin embargo, a partir de entonces se han propuesto múltiples formas de destilación que pretenden aprovechar distintas formas de conocimiento que el modelo profesor pueda haber aprendido. En concreto, muchas de estas técnicas se centran en aprovechar no solo las predicciones finales del profesor, sino también cómo ha aprendido a construir sus representaciones internas.

Estas representaciones internas pueden interpretarse como conjuntos de puntos en un espacio de alta dimensión, donde la posición de cada punto depende de la información que la red ha extraído de su entrada. El análisis topológico de datos (TDA) nos permite estudiar la estructura de estos conjuntos de puntos. En concreto, la homología persistente nos permite analizar cómo se agrupan los datos y qué estructuras forman a distintas escalas de distancia. Con estas técnicas podemos obtener representaciones como los diagramas o las imágenes de persistencia, que nos permiten comparar propiedades topológicas de los espacios de representaciones internas del profesor y del estudiante, pudiendo así incorporar esta información al entrenamiento. De esta forma, el estudiante puede aprender a reproducir no solo las predicciones del profesor sino también la estructura de sus representaciones internas.

Un trabajo que parte de esta idea es TopKD de Kim et al. (2024) @kim2024. En él proponen una función de pérdida que compara las imágenes de persistencia del profesor y el estudiante. Como calcular estas imágenes de persistencia puede ser muy costoso, utilizan una red llamada RipsNet @surrel2022 para aproximar las imágenes de persistencia. Sus resultados en los conjuntos de datos CIFAR-100 @krizhevsky2009 e ImageNet-1K @deng2009 son positivos, especialmente al combinar TopKD con la destilación tradicional.

En este trabajo estudiamos una adaptación de TopKD aplicada a la clasificación de imágenes del conjunto de datos CIFAR-10.  Basándonos en los resultados del artículo original, utilizamos únicamente la homología persistente de dimensión cero, que describe cómo se van conectando los distintos puntos de la nube a medida que aumenta la distancia considerada. A diferencia del artículo original, calculamos directamente las persistencias de dimensión cero mediante un árbol de expansión mínima, sin una red auxiliar que introduzca errores de aproximación en ese cálculo, pudiendo analizar de forma más directa el impacto de destilar la topología del profesor.

Además, proponemos una segunda forma de transferir información topológica. Aunque dos conjuntos de puntos tengan diagramas de persistencia similares, esto no implica necesariamente que sus puntos estén agrupados de la misma manera, ya que la función de pérdida no considera la correspondencia entre los puntos. Por tanto, proponemos una función de pérdida alternativa que utiliza las correspondencias entre las imágenes procesadas por el profesor y el estudiante comparando las distancias asociadas a sus respectivos árboles de expansión mínima #cite(<moor2020>).

= Fundamentos matemáticos

== Como representar las representaciones internas

Para estudiar la estructura de las representaciones internas de una red neuronal, consideramos un conjunto de $n$ imágenes $cal(B) = {x_1, ..., x_n}$ y una función $f: cal(X) -> RR^d$ que devuelve el vector de características obtenido en una capa de la red. Las representaciones del conjunto forman una nube de puntos
$
  X = {f(x_1), ..., f(x_n)} subset RR^d.
$
Cada punto corresponde a una imagen y su posición depende de las características aprendidas por el modelo. En la destilación distinguimos la nube del profesor, $X_T = {t_1, ..., t_n}$, y la del estudiante, $X_S = {s_1, ..., s_n}$, obtenidas al procesar las mismas imágenes.

Para analizar estas nubes de puntos utilizamos los complejos de Vietoris--Rips. Dada una nube $X$ y un umbral $r >= 0$, el complejo de Vietoris--Rips se define como
$
  op("VR")_r (X) = {sigma subset.eq X: d(x_i, x_j) <= r " para cualesquiera " x_i, x_j in sigma}.
$
donde $d$ es la distancia Euclídea. Dos puntos se unen mediante una arista cuando su distancia no supera $r$. Si un conjunto de $k+1$ puntos están unidos dos a dos, se incluye el símplice de dimensión $k$ correspondiente junto con todas sus caras.

Para poder estudiar la estructura de los datos sin tener que escoger una única escala de distancia, vamos aumentando el umbral de forma progresiva y calculando cada complejo simplicial. Como al aumentar el umbral se mantienen todas las conexiones anteriores:
$
  op("VR")_(r_1) (X) subset.eq op("VR")_(r_2) (X) subset.eq dots.c subset.eq op("VR")_(r_n) (X), wide r_1 <= r_2 <= dots.c <= r_n.
$
Esta sucesión de complejos se denomina filtración, y nos permite estudiar cómo aparecen y desaparecen las características topológicas de la nube de puntos a medida que consideramos escalas distintas.

La homología persistente estudia cómo cambian estas características a lo largo de una filtración. Una característica aparece en un valor $b_i$, llamado _nacimiento_, y puede desaparecer en otro valor $d_i$, llamado _muerte_. La diferencia $p_i = d_i - b_i$ se denomina _persistencia_. Los pares $(b_i, d_i)$ se representan en un diagrama de persistencia $op("PD")_k (X)$.

En este trabajo nos centramos en la homología de dimensión cero $H_0$, que describe las componentes conexas. Al comienzo de la filtración cada punto constituye su propia componente, y a medida que aumenta el umbral algunas componentes se unen. Por tanto, en el momento $0$ nacen $n$ componentes que van muriendo hasta que solo queda una componente que persiste infinitamente. Como todas las componentes nacen en el mismo instante, podemos representar el diagrama de persistencia utilizando únicamente los tiempos de muerte de las $n-1$ componentes que desaparecen, obviando las coordenadas de nacimiento y la componente de persistencia infinita.
$
  P D_0 (X) = {d_1, d_2, ..., d_(n-1)}.
$

Los diagramas de persistencia no tienen una estructura vectorial de tamaño fijo que permita compararlos directamente mediante una función de pérdida. Para ello utilizamos las imágenes de persistencia @adams2017, que transforman la información del diagrama en una representación numérica de dimensión fija.

Para construir una imagen de persistencia, cada punto del diagrama se representa mediante una función gaussiana centrada en su persistencia y ponderada según la importancia de la característica topológica correspondiente. La imagen se obtiene sumando todas estas funciones gaussianas y discretizando. En nuestro caso, como trabajamos únicamente con $H_0$ y todos los nacimientos son cero, las imágenes de persistencia se pueden representar en una sola dimensión.

== Cálculo de $H_0$ con el árbol de expansión mínima

Para calcular las muertes de $H_0$ no es necesario construir todos los complejos simpliciales de la filtración. Para ello construimos un grafo cuyos vértices son los puntos de $X$ y donde el peso de cada arista es la distancia euclídea entre sus extremos. A partir de este grafo obtenemos el árbol de expansión mínima, que es un grafo que contiene exactamente $n-1$ aristas que permiten conectar los $n$ puntos de la nube sin formar ciclos y minimizando la suma de las longitudes de sus aristas

La relación entre el MST y la homología de dimensión cero se debe a que, al aumentar el umbral $r$ de la filtración de Vietoris--Rips, una componente conexa desaparece cuando una arista conecta dos componentes que hasta ese momento estaban separadas. Las longitudes de las aristas del MST coinciden con los valores del umbral $r$ en los que se producen estas uniones. Por tanto, podemos obtener los $n-1$ tiempos de muerte de $H_0$ directamente a partir de las longitudes de las aristas del MST:
$
  {d_1, ..., d_(n-1)} = {d(x_i, x_j) : (i, j) in E_"MST"},
$

Para poder comparar las persistencias del profesor y del estudiante sin que afecten las diferencias en la escala de sus representaciones internas, normalizamos las distancias de cada nube dividiéndolas entre la distancia media de todos los pares de puntos distintos:
$
  tilde(d)(x_i, x_j) = d(x_i, x_j) / (1 / (n(n-1)) sum_(a != b) d(x_a, x_b)).
$

// ---------------------------------------------------------------------------
// Parte de Mario
// ---------------------------------------------------------------------------

= Selección de base de datos y de modelos profesor y estudiante

El artículo de referencia (Kim et al., 2024 @kim2024) usaba CIFAR-100 (base de datos de imágenes con 100 clases), una ResNet-56 @he2016 con 72,34% de precisión como profesor y una ResNet-20 desde cero como estudiante. Entrenando sin destilación obtuvieron un 69,06% de precisión, y entrenando con la función de pérdida completa (CE, KD y pérdida de destilación topológica) un 71,58%. Nosotros hemos elegido como base de datos CIFAR-10 @krizhevsky2009, que tiene 10 clases, una cantidad mucho mejor para diseñar visualizaciones. El objetivo final es comparar varias funciones de pérdida distintas en distintas inicializaciones del mismo modelo: scratch, sin pesos preentrenados, y pretrained, con pesos preentrenados.

El modelo profesor será de nuevo una ResNet-56 entrenada en CIFAR-10 con pesos públicos (chenyaofo/pytorch-cifar-models @chenyaofo), dado que no es muy pesada y tiene una muy buena precisión (94,37%). Para elegir el modelo estudiante hemos valorado varias opciones. Una opción era completar el par del artículo de referencia usando una ResNet-20 con un 92,6% de precisión entrenada desde cero en CIFAR-10, una diferencia entre estudiante y profesor demasiado baja para lo que buscamos. Otras redes interesantes fueron descartadas por esa misma razón (como las ViTs @dosovitskiy2021), por incompatibilidades (por ejemplo, al estar entrenadas con imágenes con otras dimensiones), o por ser demasiado pesadas (queremos que el estudiante sea bastante más pequeño que el profesor).

Pensamos en podar una ResNet-20 preentrenada en CIFAR-100 (para que el modelo pretrained nunca haya visto las etiquetas de CIFAR-10) con pesos públicos (chenyaofo/pytorch-cifar-models) y un 68,83% de precisión, hasta convertirla en una ResNet-8. Sin embargo, la poda era tan agresiva que el modelo daba un resultado al nivel del azar (1,29%) en CIFAR-100. Para observar si los pesos aún conservaban información, decidimos hacer 4 experimentos en CIFAR-10:

1. Ajustar todos los pesos. Precisión: 83,52%
2. Reiniciar los pesos y ajustarlos. Precisión: 83,17%
3. Congelar los pesos y entrenar solo la nueva cabeza clasificadora de 10 clases. Precisión: 52,79%
4. Reiniciar los pesos y entrenar solo la nueva cabeza clasificadora. Precisión: 38,53%

En el caso de las pruebas donde ajustamos toda la red, en la mayor parte del entrenamiento la red preentrenada estaba por encima de la red con pesos reiniciados, lo que puede indicar que los pesos sí mantienen información, aunque al final las precisiones se acerquen hasta estar dentro del ruido. Si solo entrenamos la cabeza clasificadora, vemos cómo con los pesos reiniciados la red es capaz de sacar algo de información, pero bastante menos que con los pesos congelados, mostrando que mantienen capacidad informativa. Tras esto, hicimos otros 3 experimentos:

5. Entrenar desde cero en CIFAR-100 una ResNet-8. Precisión: 52,88%
6. Reentrenar durante 30 épocas en CIFAR-100 la ResNet-8 podada. Precisión: 57,45%
7. Ajustar los pesos del experimento anterior en CIFAR-10. Precisión: 85,63%

La ResNet-8 podada en pocas épocas pasa de ser aleatoria a tener una precisión aceptable y estar varios puntos por encima de una red entrenada desde cero, lo que nos hace pensar que podemos usar esta nueva red como nuestro modelo estudiante. Para comprobarlo, lanzamos un ajuste completo en CIFAR-10, que devuelve una precisión más de dos puntos por encima de la que salía de los experimentos 1 y 2, y podemos considerarla fuera del rango del ruido.

Por ello, decidimos quedarnos como modelo estudiante esta ResNet-8, con los pesos reentrenados en CIFAR-100 como inicialización pretrained (experimento 6), y con los pesos reiniciados como scratch. Ambas inicializaciones están lejos del 94,37% del profesor (a 8,7 y 11,2 puntos respectivamente), por lo que tiene un margen de mejora que nos interesa. El tamaño del profesor es de 855.770 parámetros y el del estudiante de 78.042 parámetros, unas 11 veces menos. Cabe recalcar que todos los entrenamientos que se ejecutaron en esta etapa del proyecto fueron realizados con versiones preliminares del entrenamiento final o como pruebas orientativas.

// ---------------------------------------------------------------------------
// Parte de Marcos
// ---------------------------------------------------------------------------

= Destilación de conocimiento (KD)

La destilación de conocimiento tradicional parte de dos modelos: un profesor (ya entrenado sobre un conjunto de datos), y un alumno (una red de menor tamaño que idealmente debería replicar el comportamiento del profesor). En entrenamiento estándar, el alumno aprende directamente de las etiquetas utilizando la entropía cruzada. En KD, se introduce una pérdida que fuerza al modelo alumno a imitar las salidas de su profesor, es decir, la probabilidad que asigna éste a cada clase.


= TopKD (Kim et Al, 2024 @kim2024)

La idea TopKD es la siguiente: además de imitar las salidas (KD), se intenta que el alumno imite la forma que tienen las representaciones internas del profesor. Para entender a qué nos referimos con esto, es necesario comentar brevemente la estructura de los modelos que hemos escogido:

#figure(
  table(
    columns: 3,
    [], [*Profesor (ResNet-56)*], [*Alumno (ResNet-8*],
    [Etapas (Layer Pairs)], [3], [3],
    [Canales por etapa], [16/32/64], [16/32/64],
    [Bloques por etapa], [9], [1],
    [Parámetros], [855.770], [78.042 (unas 11 veces menos)],
    [Pesos], [Públicos (congelados)], [*Pretrained*: ResNet-20 de CIFAR-100,\ podada y reentrenada. \ *Scratch*: aleatorios],
  ),
  caption: [Comparación entre modelos profesor y alumno.],
) <teacher-vs-student>

Como se puede ver en @teacher-vs-student, el modelo alumno cuenta con una fracción de los parámetros que tiene su profesor. No obstante, ambos comparten dos características fundamentales para este trabajo: el número de etapas que tiene cada modelo, así como la dimensión de la salida de cada etapa. Esto nos permite establecer una correspondencia entre las salidas de la misma entre el profesor y el alumno, que en el artículo original recibe el nombre de Layer Pair. Al tener 3 etapas en cada modelo, tenemos 3 Layer Pairs de dimensiones 16, 32 y 64, respectivamente. Al final de cada etapa de las ResNet, la representación interna de cada imagen es un vector de la longitud correspondiente.

Al comienzo de este apartado, mencionamos que la idea de TopKD es intentar que el alumno imite la forma de las representaciones internas del profesor. Para ello, se pasa un batch de 64 imágenes por cada red. Tras la primera etapa, cada modelo habrá convertido las imágenes en vectores de 16 entradas. Por consiguiente, tendremos 64 puntos en $RR^16$. Este conjunto recibe el nombre de nube de puntos latente (Latent Point Cloud). En un modelo bueno, las representaciones de las imágenes de la misma clase quedarían cerca, mientras que las de clases distintas estarían más separadas. TopKD mide la forma de esa nube a través de homología persistente y añade una pérdida que obliga a que la nube del alumno se parezca a la de su profesor. De este modo, la pérdida total es una suma ponderada de la siguiente forma:

$
  cal(L)_"TopKD" = w_"CE" dot cal(L)_"CE" + w_"KD" dot cal(L)_"KD" + w_"top" dot cal(L)_"top"
$

== Pérdida topológica

Las pérdidas de la entropía cruzada y KD son las habituales en destilación de conocimiento. Por lo tanto, el término novedoso aquí es la pérdida topológica. En el paper original, esta pérdida se basa en la imagen persistente de la filtración del complejo de Vietoris-Rips sobre las nubes de puntos. Se calcula la imagen persistente (PI) @adams2017 a partir del diagrama de persistencia de la filtración, tanto en el modelo alumno como en el profesor. Después, se define la pérdida como el error cuadrático medio (MSE) entre la PI del profesor y la del alumno. En el artículo, utilizan únicamente los H0, puesto que representa las componentes conexas y ésto es lo que tiene mayor interés en un problema de clasificación: como hemos mencionado anteriormente, para un modelo perfecto cada componente bien distinguida por persistencia corresponde unívocamente a una clase. Además, el equipo investigador justifica su elección mediante una prueba: destilan el mismo modelo utilizando esta pérdida que sólo tiene en cuenta los H0, así como una que también incluye los H1. Observan que la primera tiene un mejor rendimiento (precisión de 71,58% frente a 71,36%), argumentando que el contenido adicional de H1 no aporta información relevante sobre las nubes de puntos, y es contraproducente al emborronar el diagrama de persistencia.

== Cálculo exacto del diagrama de persistencia frente a RipsNet
Otro aspecto que merece la pena mencionar del artículo original de 2024 es que no implementan realmente la filtración de Vietoris-Rips. Según ellos, es un proceso demasiado costoso computacionalmente para calcular de manera exacta en tiempo de ejecución, por lo que emplean una red para aproximar la salida del algoritmo: RipsNet. Esta red fue presentada en 2022 por Surrel et al. @surrel2022 y predice directamente la imagen de persistencia a partir de una nube de puntos (en este caso, la representación interna del modelo tras una etapa).Tras entrenar la RipsNet, la congelan para el resto de la destilación. Sobre el papel, parece una aproximación razonable, pero en la Tabla 13 de su artículo muestran que Gudhi @gudhi calcula una imagen de persistencia exacta para un batch de 64 imágenes en 1,07ms. Esto es un coste despreciable en comparación al de un paso del entrenamiento, y ellos mismos lo acaban reconociendo en el apéndice F.1: según ellos, el cómputo de la PI exacta no es exigente si sólo se tienen en cuenta los H0.

Después de leer esto, lo primero que nos planteamos fue eliminar la RipsNet de la arquitectura y utilizar directamente la implementación de Gudhi. Sin embargo, nos topamos entonces con un problema: para llevar a cabo descenso de gradiente, la pérdida debe ser diferenciable. La implementación de Gudhi calcula los diagramas sin registro del gradiente, y como la RipsNet es, en esencia, una función diferenciable, no existe este problema al utilizarla.

No obstante, nosotros utilizamos un truco para calcular la persistencia exacta de forma diferenciable. Como ya hemos mencionado, sólo vamos a tener en cuenta los H0. La filtración se inicializa con todos los puntos de la nube (en nuestro caso, 64 en cualquier etapa). Esto significa que podemos despreciar el tiempo de nacimiento de las componentes conexas, puesto que todos son 0. Además, por ende la persistencia de una componente será igual al tiempo de su muerte. Al final quedará una sola componente, que se ignora al no morir nunca. Todo esto reduce el problema a 63 muertes. Si la nube tiene 10 clases correctamente separadas, cabría esperar que hubiera 54 muertes rápidas y 9 significativamente más lentas (fusiones entre clases).

=== Árbol de expansión mínima  (MST)
También tenemos en cuenta que los H0 en la persistencia según Vietoris-Rips es idéntica a la del complejo Alfa (salvo escala temporal, en principio). Y lo que es más relevante aún: esta persistencia en H0 también es equivalente al árbol de expansión mínima (minimum spanning tree, MST) de la nube de puntos. Para construirlo, utilizamos el algoritmo de Kruskal @kruskal1956 (del que todos, por supuesto, nos acordábamos desde 2º). Este algoritmo ordena todas las conexiones posibles en orden ascendente de longitud, y añade cada una según ese orden si une dos componentes conexas distintas. Con todo esto, llegamos a lo siguiente: las 63 muertes en H0 son las longitudes de las aristas del MST. Calcular este árbol es más barato.

Ya tenemos el árbol de expansión mínima. Ahora, cabe preguntarse por qué esto resuelve la cuestión de la diferenciabilidad. En nuestra implementación, calcular las muertes tiene dos partes: una combinatoria (qué aristas forman el MST) y otra numérica (cuánto mide cada una de esas aristas). Llevamos a cabo la priemra con Scipy @scipy, sobre una copia desconectada del grafo de gradientes de Torch @pytorch. La segunda simplemente lee el valor de la matriz de distancias calculada en Torch, que por supuesto sí que lleva el gradiente. De este modo, el gradiente de cada muerte es el gradiente de su distancia. Mover dos puntos de la nube que están conectados por una arista estira o comprime esa arista concreta. Cabe destacar que esto falla en los instantes en los que el MST cambia de aristas. En la práctica, hemos observado que esto no es relevante (según creo, el conjunto en el que falla debería ser de medida 0 y, por lo tanto, sería equivalente al cambio de régimen en una ReLU).

== Imágenes de persistencia

#figure(
  image("persistence-example.png"),
  caption: [Ejemplo de imagen de persistencia (únicamente con H0)]
)<persistence-example>

En la @persistence-example se muestran varias imágenes de persistencia en una capa, en un problema reducido: la del modelo profesor, la del alumno al comienzo de la destilación y la del alumno en el paso 300 de la destilación. El último diagrama de esta figura representa las intensidades de cada una de estas imágenes en función de la persistencia, puesto que como ya hemos visto todos los nacimientos se producen en el origen temporal.

= Destilación topológica con correspondencias (matched)

La pérdida de TopKD, como hemos visto, compara las imágenes de persistencia directamente. No obstante, está perdiendo información vital en el camino: no tiene forma de saber a qué imagen corresponde cada punto del diagrama. Esto significa que, por ejemplo, si permutáramos las representaciones de las imágenes (puntos en la nube) del alumno, su pérdida sería la misma, pese a que cada imagen ahora cayera en un grupo erróneo. Para un problema de clasificación, como es nuestro caso, idealmente querríamos que el alumno no sólo copiara la persistencia de las nubes del profesor, sino que además las imágenes cuya representación fuera cercana para el profesor también lo fueran para el alumno.

Para este propósito, introdujimos una modificación a la pérdida. Veamos de forma intuitiva la idea. Partimos de la base que acabamos de mencionar: queremos que los puntos que quedan cerca según el profesor también lo estén según el alumno. Para ello necesitamos saber a qué imagen corresponde cada punto de las nubes, lo que se consigue trivialmente pasando a las redes el batch de 64 imágenes ordenado igual. Una primera aproximación por fuerza bruta para definir la pérdida podría ser la siguiente:

$
  tilde(d)_T (i, j) = tilde(d)(t_i, t_j), quad tilde(d)_S (i, j) = tilde(d)(s_i, s_j)
$

$
  cal(L)_"todas" = 2 / (n(n-1)) sum_(i=1)^n sum_(j=i+1)^n (tilde(d)_S (i, j) - tilde(d)_T (i, j))^2
$

De esta manera, evaluaríamos la diferencia entre las distancias de las representaciones para cada par de imágenes. Sin embargo, es aparente que esto sería computacionalmente muy costoso, dada la cantidad de combinaciones posibles. Adicionalmente, obligaríamos al alumno a copiar de manera rigurosa la representación del profesor, con todas sus distancias, aunque muchas de ellas realmente no importen (por ejemplo, la distancia entre un camión concreto y un caballo concreto). Por estos motivos, consideramos únicamente las distancias que conforman el MST. Estas son 63 parejas en vez de 2/(63\*64) = 2016. Escogimos estas porque son exactamente lo que define la topología H0. Además, consideramos que son las más importantes porque las aristas cortas unen vecinos, normalmente en la misma clase, mientras que las largas definen distancias entre clases.

Así, comparamos las distancias entre las 63 parejas del MST del profesor con las distancias de dichas parejas según el alumno

$
  cal(L)_T = 1 / (n-1) sum_((i, j) in E_"MST" (X_T)) (tilde(d)_S (i, j) - tilde(d)_T (i, j))^2
$

De momento, sólo estamos penalizando que las parejas lejanas del profesor también lo sean para el alumno. Ahora bien, al fijarnos únicamente en estas parejas no estamos teniendo en cuenta otro factor: si el alumno acerca o aleja una pareja cuya arista no se encuentra en el MST del profesor, este término no se ve afectado. La solución es evaluar también las distancias entre las 63 parejas del MST del alumno

$
  cal(L)_S = 1 / (n-1) sum_((i, j) in E_"MST" (X_S)) (tilde(d)_S (i, j) - tilde(d)_T (i, j))^2
$

De este modo: la pérdida quedaría como:

$
  cal(L)_"matched" = 1 / 2 (cal(L)_T + cal(L)_S)
$

Esta pérdida está inspirada en la de Moor et al. (_Topological Autoencoders_, @moor2020) restringida a H0.

// ---------------------------------------------------------------------------
// Metodología, resultados y conclusiones
// ---------------------------------------------------------------------------

= Metodología experimental

Para evaluar el efecto de la destilación topológica utilizamos el conjunto de datos CIFAR-10 y como profesor utilizamos una ResNet-56 previamente entrenada, cuya precisión en test es del 94,37~%. El estudiante es una ResNet-8 con aproximadamente 0,08 millones de parámetros e inicializada con pesos aleatorios.

Realizamos cuatro tipos de entrenamiento diferentes: entrenamiento únicamente mediante entropía cruzada (_Baseline_), destilación de conocimiento convencional (KD), entrenamiento con pérdida topológica (Top) y la combinación de ambas técnicas (KD+Top). Además, comparamos dos tipos de pérdida topológica: `h0-pi-norm`, basada en la diferencia entre imágenes de persistencia, y `h0-matched`, basada en las distancias correspondientes a las aristas de los árboles de expansión mínima.

En las configuraciones supervisadas se emplean las etiquetas de CIFAR-10 para calcular la entropía cruzada, mientras que en las configuraciones sin etiquetas se elimina este término durante el entrenamiento del estudiante. Aunque los experimentos principales aplican la pérdida topológica únicamente a las características del último par de capas al ser las que mejores resultados han dado, también se realizan experimentos de ablación en los que se utiliza la información de los tres pares de capas. En total se analizan 45 entrenamientos: 11 configuraciones principales y cuatro de ablación, cada una con tres semillas.


= Resultados y conclusiones

== Precisión de clasificación

La @tab-precision muestra la precisión media en test y su desviación típica entre las tres semillas. El modelo Baseline obtiene un 85,30~%, mientras que la destilación convencional alcanza un 86,10~%. Esta mejora de 0,80 puntos porcentuales aparece también cuando el estudiante se entrena sin utilizar las etiquetas verdaderas y aprende exclusivamente de las predicciones del profesor.

#[
  #set figure.caption(position: top)
  #figure(
    text(size: 0.9em, table(
      columns: (68%, auto),
      align: (left, right),
      stroke: none,
      table.hline(stroke: 0.8pt),
      [*Configuración*], [*Precisión (%)*],
      table.hline(stroke: 0.5pt),
      [Baseline, con etiquetas], [85,30 ± 0,19],
      [KD, con etiquetas], [86,10 ± 0,02],
      [KD, sin etiquetas], [86,09 ± 0,21],
      [Top (`h0-pi-norm`), con etiquetas], [83,19 ± 0,58],
      [Top (`h0-matched`), con etiquetas], [84,95 ± 0,27],
      [KD+Top (`h0-pi-norm`), con etiquetas], [85,62 ± 0,36],
      [KD+Top (`h0-pi-norm`), sin etiquetas], [85,62 ± 0,25],
      [KD+Top (`h0-matched`), con etiquetas], [85,85 ± 0,41],
      [KD+Top (`h0-matched`), sin etiquetas], [85,99 ± 0,23],
      [KD+Top (`h0-matched`), tres pares, sin etiquetas], [86,31 ± 0,26],
      table.hline(stroke: 0.8pt),
    )),
    caption: [Precisión en test para las principales configuraciones. Media y desviación típica de tres semillas.],
  ) <tab-precision>
]

Las combinaciones KD+Top superan al Baseline en la mayoría de los casos, pero no muestran una mejora clara respecto a KD por sí solo. En particular, `h0-pi-norm` reduce la precisión hasta el 85,62~% cuando se combina con KD. La mejor configuración de la ablación de tres pares alcanza un 86,31~%, aunque la diferencia con KD es pequeña en relación con la variabilidad observada entre semillas.

Estos resultados indican que la destilación convencional es suficiente para mejorar el rendimiento del estudiante respecto al entrenamiento independiente y que añadir información topológica no produce una mejora sistemática de la precisión en nuestros experimentos. Además, el hecho de que KD obtenga prácticamente los mismos resultados con y sin etiquetas sugiere que las predicciones del profesor ya proporcionan una señal de entrenamiento suficiente para esta tarea.

== Comparación de las representaciones topológicas

Aunque la pérdida `h0-pi-norm` no mejora la clasificación, sí consigue acercar las imágenes de persistencia del estudiante a las del profesor. La distancia medida mediante esta misma pérdida es aproximadamente 0,28 para KD y desciende hasta 0,03--0,04 con KD+Top `h0-pi-norm`. No obstante, esta similitud no implica que las imágenes estén agrupadas de la misma manera en ambos espacios de características.

La @fig-pi compara directamente las imágenes de persistencia unidimensionales obtenidas a partir del último par de capas. Las curvas de los modelos entrenados con `h0-pi-norm` se aproximan más a la del profesor, por lo que vemos que las representaciones internas del estudiante producen imágenes de persistencia más similares a las del profesor.

#figure(
  image("fig7_imagenes_persistencia.png", width: 88%),
  caption: [Imágenes de persistencia de dimensión cero de la última pareja de capas, promediadas sobre lotes de test. La proximidad entre curvas indica similitud del descriptor topológico, no necesariamente de la asignación de imágenes a las clases.],
) <fig-pi>

Sin embargo, que las imágenes de persistencia se parezcan no significa que los puntos correspondientes a cada imagen se estén repartiendo como lo hacen en el profesor. Para comprobarlo, se analiza qué proporción de las aristas cortas del árbol MST conectan imágenes de la misma clase. En el profesor esta proporción es del 91,8~%; en KD es aproximadamente del 61,1~%, y en KD+Top `h0-pi-norm` baja al 50~%. También analizamos la precisión obtenida al asignar cada imagen al centroide de clase más cercano, que disminuye desde el 81,8~% en KD hasta aproximadamente el 61,5~% con `h0-pi-norm`.

#figure(
  image("fig3_diagrama_vs_clases.png", width: 95%),
  caption: [Relación entre la semejanza topológica y la organización por clases. (a) Pérdida de imagen de persistencia frente a la proporción de aristas cortas del MST que conectan ejemplos de la misma clase. (b) Precisión del centroide de clase más cercano frente a la precisión del clasificador lineal de sondeo.],
) <fig-topologia-clases>

La pérdida `h0-matched` presenta un comportamiento diferente. Aunque no aproxima tanto la imagen de persistencia del profesor, conserva mejor las relaciones entre imágenes concretas. Con KD+Top supervisado, alrededor del 63,5~% de las aristas cortas del MST conectan puntos de la misma clase.

El análisis de las características también sugiere una diferencia geométrica entre las pérdidas. Como muestra la @fig-dimension, la varianza de las representaciones de KD+Top `h0-pi-norm` se concentra en menos direcciones que en KD, obtieniendo una dimensión efectiva aproximada de 2,7 frente a 12,0. Esta observación es compatible con una aproximación del descriptor topológico mediante una representación de baja dimensión.

#figure(
  image("fig4_dimension.png", width: 92%),
  caption: [Análisis geométrico del último par de capas para la semilla 0. (a) Varianza explicada acumulada por las componentes principales. (b) Comparación de las muertes de $H_0$ en las nubes reales y en distribuciones gaussianas con la misma covarianza.],
) <fig-dimension>

En conjunto, estos resultados muestran que conseguir imágenes de persistencia similares no garantiza reproducir la organización de las clases del profesor. La pérdida `h0-pi-norm` consigue transferir las escalas a las que se unen las componentes, pero puede hacerlo mediante representaciones que no conservan las mismas agrupaciones. Por el contrario, `h0-matched` mantiene parte de las relaciones entre imágenes concretas, aunque no reproduzca tan fielmente el descriptor de persistencia. Esto indica que la correspondencia entre los puntos contiene información relevante que se pierde al representar una nube únicamente mediante su diagrama de persistencia.

== Entrenamiento sin etiquetas y evaluación de las características

Los experimentos entrenados únicamente mediante la pérdida topológica permiten estudiar qué información se transfiere sin recurrir ni a las etiquetas ni a las predicciones de salida del profesor. En estas condiciones, la capa de clasificación del estudiante no recibe una señal de entrenamiento adecuada. Por ello, las representaciones se evalúan posteriormente ajustando un clasificador lineal sobre sus características congeladas.

El estudiante sin entrenar alcanza un 38,1~% de precisión con este procedimiento. El modelo entrenado únicamente con `h0-pi-norm` obtiene un 21,37 ± 1,23~%, mientras que `h0-matched` alcanza un 79,52 ± 0,08~%. Esta diferencia indica que conservar la correspondencia entre las imágenes aporta información discriminativa que no queda reflejada necesariamente en la distribución de persistencias.

El resultado de `h0-pi-norm` es especialmente significativo porque su precisión es inferior a la de un estudiante sin entrenar. Esto muestra que minimizar la diferencia entre imágenes de persistencia no garantiza que las características aprendidas sean útiles para clasificar. En cambio, `h0-matched` consigue aprender representaciones con una capacidad de clasificación considerablemente mayor sin utilizar etiquetas durante el entrenamiento de la red. Por tanto, la correspondencia entre las imágenes permite transferir parte de la información aprendida por el profesor incluso cuando no se dispone de supervisión mediante etiquetas.

Los resultados de nuestra adaptación de TopKD muestran que obtener imágenes de persistencia similares a las del profesor no garantiza que el estudiante conserve las mismas relaciones entre imágenes. Nuestra pérdida alternativa, `h0-matched`, aborda parcialmente esta limitación al tener en cuenta las correspondencias entre los puntos y permite aprender representaciones útiles incluso sin utilizar etiquetas durante el entrenamiento. Sin embargo, ninguna de las dos pérdidas topológicas consigue mejorar de forma consistente la precisión obtenida mediante destilación convencional en CIFAR-10.

En consecuencia, nuestros experimentos sugieren que, para transferir información topológica útil, no basta con reproducir las imágenes de persistencia, sino que también es importante conservar qué puntos están relacionados entre sí.

#bibliography("refs.bib", style: "ieee")
