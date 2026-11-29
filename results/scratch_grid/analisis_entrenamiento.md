# Análisis del entrenamiento — scratch grid

Notas de trabajo (27/11/2026) para entender los resultados de `results/scratch_grid/`. **No es texto para la memoria**: la memoria se redacta sin IA (normas del equipo). Las figuras están en [`figures/`](figures/) y se regeneran con [`scripts/analyse_scratch_grid.py`](../../scripts/analyse_scratch_grid.py). Hay una versión en lenguaje sencillo en [`analisis_sencillo.md`](analisis_sencillo.md).

Cada sección tiene un bloque **Teoría** con el resultado conocido que explica lo observado; las referencias están al final.

## Resumen

1. **KD es lo único que mejora al Baseline**: +0.8 puntos (85.3 → 86.1 %), igual con o sin etiquetas.
2. **Añadir la topología (Top) a KD no mejora sobre KD**: todas las variantes quedan entre −0.5 y +0.2 puntos de KD, dentro del ruido.
3. **`h0-pi-norm` (la pérdida del paper) copia el diagrama de persistencia del Teacher, pero no sus clases.** Lo consigue aplastando la nube a 2–3 dimensiones, no formando grupos por clase.
4. **`h0-matched` sí transmite información de clase**, porque compara pares concretos de imágenes: sin etiquetas saca 79.5 %, frente al 38 % del Student sin entrenar y al 21 % de `h0-pi-norm`.
5. **El techo de todo es la capacidad del Student**: entrena a ~88 % y valida a ~86.5 %, lejos del 94.4 % del Teacher.

## 1. Qué se entrenó

Todos los modelos son **el mismo Student** (ResNet-8, 0.08 M parámetros, pesos aleatorios al empezar), entrenado 60 épocas en CIFAR-10 con lotes de 64, SGD, lr 0.1. El **Teacher** es una ResNet-56 ya entrenada (94.4 %) que nunca se modifica.

Lo único que cambia entre modelos es **qué términos lleva la pérdida**:

| Término | Qué le pide al Student | Necesita |
|---|---|---|
| **CE** | Acertar la clase verdadera | Etiquetas |
| **KD** | Que sus probabilidades de salida (suavizadas, T = 4) se parezcan a las del Teacher | Teacher |
| **Top** | Que la "forma" de su nube de puntos en la última capa se parezca a la del Teacher | Teacher |

| Modelo | Términos |
|---|---|
| Baseline | CE |
| KD | CE + 2·KD |
| Top | CE + 1·Top |
| KD+Top (lo que propone el paper) | CE + 2·KD + 1·Top |

Variantes:

- **"sin etiquetas"**: se quita la CE; solo aprende del Teacher.
- **`h0-pi-norm`**: el término Top del paper. Compara las *imágenes de persistencia* H0, que en la práctica son un histograma de las distancias a las que se van uniendo los puntos (las aristas del árbol de expansión mínima, MST). **No sabe qué punto es cada imagen.**
- **`h0-matched`**: variante del equipo. Mira las aristas del MST del Teacher (pares de imágenes vecinas) y pide que esas mismas parejas estén a la misma distancia en el Student, y viceversa. **Sí sabe qué imagen es cada punto.**
- **"3 pares"** (ablación): el término Top se aplica en las 3 capas en vez de solo en la última.

Los modelos Top sin etiquetas nunca entrenan su capa de clasificación (no tienen ni CE ni KD), así que se evalúan con una **cabeza de sondeo**: un clasificador lineal que se entrena después, encima de su última capa.

## 2. Dinámica del entrenamiento

Figuras: [`fig2_entrenamiento.png`](figures/fig2_entrenamiento.png), [`fig8_precision_por_modelo.png`](figures/fig8_precision_por_modelo.png), [`fig9_perdida_por_modelo.png`](figures/fig9_perdida_por_modelo.png).

**Los saltos de precisión (épocas 38 y 46) son el learning rate.** Se divide entre 10 al 62.5 %, 75 % y 87.5 % del entrenamiento (épocas 38, 46, 53), como en el paper (150/180/210 de 240). En KD:

| Época | lr | Validación |
|---|---|---|
| 37 | 0.1 | 72.4 % |
| 38 | 0.01 | 83.8 % (+11) |
| 46 | 0.001 | 86.3 % (+1.3) |
| 53 | 0.0001 | 86.6 % (~0) |

Con lr 0.1 los pasos son grandes y el ruido de cada lote hace rebotar al modelo alrededor del fondo del valle (por eso la validación salta entre 65 y 74 %). Al bajar el lr, los pasos son pequeños y el modelo baja al fondo: la loss cae y la precisión sube de golpe. Cada bajada aporta menos porque ya está casi abajo. Consecuencia: **solo tiene sentido comparar modelos al final**; antes de la época 38 las curvas son ruido.

> **Teoría (ruido de SGD).** El gradiente de un lote de B imágenes es el gradiente verdadero más un ruido de varianza ∝ 1/B. Smith y Le (2018) muestran que la "temperatura" efectiva de SGD es g ≈ ε·N/B (ε = learning rate, N = tamaño del dataset): SGD no converge a un punto sino que fluctúa en una región cuyo tamaño crece con g. Con ε = 0.1 y B = 64 la región es ancha (validación ruidosa); dividir ε entre 10 divide g entre 10 y el modelo cae hacia el fondo de esa región. Por eso el salto es grande en la primera bajada y casi nulo en la tercera: ya no queda región por la que bajar. El ruido alto al principio no es un defecto: ayuda a no quedarse en mínimos estrechos, que generalizan peor (Keskar et al., 2017).

**El Student está limitado por capacidad.** Al final, entrenamiento ≈ 88 % y validación ≈ 86.5 % en todos los modelos con KD. No sobreajusta: simplemente no le cabe más. Ningún término extra puede romper ese techo.

> **Teoría (sesgo frente a varianza).** Error de validación = error de entrenamiento + hueco de generalización. Aquí el hueco es de ~1.5 puntos y el error de entrenamiento de ~12: domina el **sesgo** (el modelo no puede representar la función), no la varianza. Las técnicas que transmiten conocimiento extra (KD, topología) actúan sobre todo como regularizadores o como mejores objetivos, y su margen es pequeño cuando el problema es el sesgo. Además, la ResNet-8 tiene ~0.08 M parámetros frente a ~0.86 M del Teacher: Mirzadeh et al. (2020) y Cho y Hariharan (2019) muestran que con un hueco de capacidad grande el Student no consigue absorber todo lo que el Teacher sabe, y la ganancia de KD se reduce.

**KD domina la pérdida.** En valor, 2·KD es 10–15 veces la CE y 30–70 veces el término Top al final del entrenamiento (fig 9). Ojo: valor no es lo mismo que gradiente, pero da una idea del reparto.

**Durante el entrenamiento, KD y Baseline se alejan del perfil H0 del Teacher** (la distancia `h0-pi-norm` sube de 0.20 a 0.35, fig 2d). Los modelos con `h0-pi-norm` sí se acercan (0.03–0.08).

## 3. Resultados frente al Baseline

Figura: [`fig1_precision.png`](figures/fig1_precision.png). Precisión en test, media ± desviación de 3 semillas.

| Modelo | Test (%) | vs Baseline | Semillas por encima |
|---|---|---|---|
| **Baseline** | **85.30 ± 0.19** | — | — |
| KD, con etiquetas | 86.10 ± 0.02 | **+0.80** | 3/3 |
| KD, sin etiquetas | 86.09 ± 0.21 | **+0.79** | 3/3 |
| KD+Top `h0-matched`, con etiquetas | 85.85 ± 0.41 | +0.55 | 3/3 |
| KD+Top `h0-matched`, sin etiquetas | 85.99 ± 0.23 | +0.69 | 3/3 |
| KD+Top `h0-pi-norm`, con etiquetas | 85.62 ± 0.36 | +0.31 | 3/3 |
| KD+Top `h0-pi-norm`, sin etiquetas | 85.62 ± 0.25 | +0.31 | 2/3 |
| KD+Top `h0-matched`, 3 pares, sin etiquetas | 86.31 ± 0.26 | +1.01 | 3/3 |
| KD+Top, resto de ablaciones con 3 pares | 85.79–85.83 | ~+0.5 | 3/3 |
| Top `h0-matched`, con etiquetas | 84.95 ± 0.27 | −0.36 | 0/3 |
| Top `h0-pi-norm`, con etiquetas | 83.19 ± 0.58 | **−2.11** | 0/3 |
| Top `h0-matched`, sin etiquetas | 79.52 * | — | — |
| Top `h0-pi-norm`, sin etiquetas | 21.37 * | — | — |
| Student sin entrenar | 38.1 * | — | — |
| Teacher | 94.37 | — | — |

\* Cabeza de sondeo. No ven etiquetas, así que no se comparan con el Baseline sino con el Student sin entrenar.

Lectura:

- KD mejora de verdad (+0.8, en las 3 semillas, mucho más que la variación entre semillas).
- Los KD+Top superan al Baseline **porque llevan KD dentro**, no por la topología: frente a KD (86.10) quedan entre −0.5 y +0.2.
- Top sin KD no supera al Baseline: `h0-matched` empata; `h0-pi-norm` empeora 2 puntos.
- Con 3 semillas, diferencias de menos de ~0.4 puntos no se distinguen del ruido. La única pauta pequeña pero consistente: KD+Top `h0-pi-norm` queda ~0.5 por debajo de KD en las 6 parejas de semillas (con y sin etiquetas).

## 4. Por qué KD funciona, también sin etiquetas

- Las probabilidades suavizadas del Teacher dicen la clase **y** cuánto se parece a las demás ("este gato se parece un poco a un perro"). Es más información que la etiqueta sola.
- **Sin etiquetas da lo mismo** (−0.01) porque el Teacher se entrenó con estas mismas imágenes: su salida ya contiene la etiqueta. La CE no añade nada nuevo y, además, pesa mucho menos que KD.
- La mejora es pequeña (+0.8 de un hueco de 9 puntos hasta el Teacher) por el techo de capacidad.

> **Teoría (KD de Hinton et al., 2015).** El Teacher produce logits z_T; con temperatura T sus probabilidades son p_T = softmax(z_T / T). La pérdida KD es T² · KL(p_T ‖ p_S). Su gradiente respecto a un logit del Student es
>
> ∂L_KD / ∂z_S,i = T · (p_S,i − p_T,i)
>
> Con T = 4 las probabilidades se suavizan y las clases "casi correctas" reciben masa: es el *dark knowledge*, la estructura de similitud entre clases que la etiqueta one-hot no tiene. El factor T² compensa que, sin él, el gradiente escalaría como 1/T² (Hinton et al.). Cuando T → ∞ y los logits están centrados, KD se reduce a igualar los logits por mínimos cuadrados.
>
> **Por qué sobran las etiquetas.** La cross-entropy empuja hacia la etiqueta y (one-hot); KD empuja hacia p_T. El Teacher se entrenó en estas mismas imágenes, así que argmax p_T = y casi siempre: las dos señales apuntan al mismo sitio, y la de KD lleva además la similitud entre clases. Quitar la CE no quita información. Relacionado: Müller, Kornblith y Hinton (2019) muestran que KD actúa en parte como un *label smoothing* adaptado a cada imagen.

## 5. Por qué KD+Top no mejora sobre KD

1. **Techo de capacidad** (sección 2).
2. **Información redundante.** En la última capa, la topología del Teacher es "10 grupos, uno por clase". Eso es lo mismo que dicen sus logits, y KD ya lo transmite imagen a imagen, de forma más directa.
3. **La precisión depende de la separabilidad lineal, y esa la fija KD.** Un clasificador lineal sobre la nube de test da ≈ 85.5 % en KD, KD+Top-pi y KD+Top-matched. En cambio, el clasificador por centroide más cercano (métrica euclídea) cae de 82 % (KD) a 63 % (KD+Top-pi). El término topológico cambia la geometría en direcciones que a la cabeza lineal le dan igual (fig 3b).
4. **El peso del término Top se eligió por precisión en validación.** Con pesos grandes la precisión caía (en la búsqueda: `w_top` 30 → 82.9 %, 100 → 57.9 %). El peso elegido es uno con el que la topología molesta poco.

> **Teoría (lo que ve una cabeza lineal).** La cabeza calcula z = W·f + b con W de 10 × 64. La predicción solo depende de la proyección de f sobre las filas de W (un subespacio de dimensión ≤ 10); las otras ≥ 54 direcciones del espacio de rasgos son invisibles para ella. Además, la separabilidad lineal no cambia con transformaciones lineales invertibles: si f' = A·f, basta usar W' = W·A⁻¹. En cambio, el centroide más cercano y el MST dependen de la **métrica euclídea**, que sí cambia con A. Así que un término que solo mira distancias puede reorganizar mucho la nube (el MST, los centroides) sin cambiar lo que la cabeza lineal puede separar. Eso es lo que mide la fig 3b.
>
> **Teoría (neural collapse).** Papyan, Han y Donoho (2020) observaron que, al final del entrenamiento, la última capa de una red bien entrenada colapsa: (NC1) la variabilidad dentro de cada clase tiende a 0 frente a la variabilidad entre clases, y (NC2) los C centros de clase se colocan como los vértices de un símplex regular (todos a la misma distancia, cosenos de −1/(C−1)), que ocupa C − 1 dimensiones. **Esa es exactamente la "topología" del último par del Teacher:**
>
> | Nube | NC1 = tr(Σ_W Σ_B⁺)/C (0 = colapso total) | Dispersión de cosenos entre centros (0 = símplex) | Dimensión efectiva |
> |---|---|---|---|
> | Teacher | **0.16** | **0.09** | **8.9** (≈ C − 1 = 9) |
> | KD+Top `h0-matched` | 0.73 | 0.45 | 7.1 |
> | KD | 0.82 | 0.37 | 12.0 |
> | Baseline | 1.21 | 0.44 | 7.6 |
> | KD+Top `h0-pi-norm` | 1.47 | 0.75 | 2.7 |
>
> Los "10 clusters con 9 aristas largas" del diagrama H0 del Teacher son la huella topológica del neural collapse. El Student no llega a colapsar porque no tiene capacidad para separar tanto las clases (sección 2). `h0-matched` es el que más se acerca (NC1 0.73); `h0-pi-norm` es el que más se aleja.

## 6. `h0-pi-norm`: copia el diagrama pero no las clases

Figuras: [`fig3_diagrama_vs_clases.png`](figures/fig3_diagrama_vs_clases.png), [`fig4_dimension.png`](figures/fig4_dimension.png), [`fig5_pca.png`](figures/fig5_pca.png), [`fig5_umap.png`](figures/fig5_umap.png), [`fig6_codigos_de_barras.png`](figures/fig6_codigos_de_barras.png), [`fig7_imagenes_persistencia.png`](figures/fig7_imagenes_persistencia.png).

**Qué se observa.** Es el modelo cuyo diagrama más se parece al del Teacher (distancia `h0-pi-norm` 0.03–0.04 frente a 0.28 de KD; W2 1.1 frente a 2.3). Pero solo el 50 % de las aristas cortas del MST unen imágenes de la misma clase (KD 61 %, Teacher 92 %), y el centroide más cercano acierta el 60 % (KD 82 %).

> **Teoría (H0 de Rips = árbol de expansión mínima).** En la filtración de Vietoris-Rips de una nube X, todas las componentes conexas nacen en r = 0. Al crecer r, dos componentes se unen cuando aparece la arista más corta entre ellas: es exactamente el algoritmo de Kruskal. Por tanto las n − 1 muertes finitas de H0 son las longitudes de las aristas del MST de X, y cortar las k aristas más largas da el *single-linkage clustering* en k + 1 grupos. Por eso el código calcula H0 con un MST (ADR 0004) y por eso "9 barras largas" equivale a "10 grupos".
>
> **Teoría (lo que el diagrama no puede saber).** Sea σ una permutación de los puntos y g una isometría. Entonces PD(σX) = PD(X) y PD(gX) = PD(X); con la normalización por la distancia media, también PD(λX) = PD(X) para todo λ > 0. La pérdida `h0-pi-norm` depende de los 64 × 64 números de la nube del Student solo a través de **63 números** (las longitudes del MST, sin orden). Su conjunto de mínimos es enorme, y en él la asignación "qué imagen va en qué grupo" es arbitraria: un Student que tenga los grupos del Teacher con las imágenes barajadas tiene pérdida 0 (el ADR 0005 lo comprueba en un ejemplo de juguete: pérdida PI exactamente 0, pureza de grupos 0.21).
>
> El **teorema de estabilidad** (Cohen-Steiner, Edelsbrunner y Harer, 2007; para Rips, Chazal, de Silva y Oudot, 2014) dice d_B(PD(X), PD(Y)) ≤ 2 · d_GH(X, Y): nubes parecidas tienen diagramas parecidos. Las imágenes de persistencia heredan una estabilidad análoga (Adams et al., 2017). **Lo contrario no es cierto**: diagramas parecidos no implican nubes parecidas. Minimizar la distancia entre diagramas no obliga a acercar las nubes, y menos a poner las mismas imágenes juntas.
>
> **Teoría (concentración de distancias).** Para n puntos independientes en dimensión d, las distancias se concentran al crecer d: el cociente (distancia máxima − mínima) / distancia mínima tiende a 0 (Beyer et al., 1999). En una nube así el vecino más próximo está casi tan lejos como cualquier otro punto, y las aristas del MST normalizadas se acercan a 1. En sentido contrario, la longitud total del MST de n puntos en dimensión d crece como n^((d−1)/d) (Steele, 1988), así que una arista típica mide ~ n^(−1/d) veces el tamaño de la nube: **cuanto menor es d, más cortas son las aristas del MST comparadas con la distancia media**. Con n = 64, y solo como orden de magnitud (sin constantes): n^(−1/2) ≈ 0.13, n^(−1/12) ≈ 0.71. Estos dos hechos son los que reproduce la tabla de nubes aleatorias de abajo, y dicen que hay dos formas de obtener aristas cortas: **formar grupos** o **bajar la dimensión**. La segunda no necesita saber nada de las clases.

**Por qué: el ejemplo de la sala.** Imagina 64 personas en una sala. El diagrama H0 solo mide dos cosas: lo cerca que tiene cada uno a su vecino más próximo comparado con la distancia media (barras cortas), y si hay unos pocos saltos grandes (barras largas). No sabe quién es quién.

- **Teacher = una fiesta con 10 mesas.** Dentro de cada mesa la gente está junta (barras cortas); entre mesas hay huecos (9 barras largas). La forma del diagrama viene de que hay grupos.
- **Student con `h0-pi-norm` = la misma gente en fila en un pasillo.** En una fila tu vecino está pegado y la persona media está lejísimos: también salen barras cortas. Si unos pocos se quedan al fondo, aparecen barras largas. **El diagrama queda casi igual, pero no hay mesas**: la gente de una misma clase está mezclada a lo largo de la fila.
- **Student con KD = gente repartida en un espacio de 12 dimensiones.** En muchas dimensiones todos quedan más o menos a la misma distancia de todos: ni vecinos claramente cerca ni saltos claros. Diagrama "plano".

**Comprobación con nubes aleatorias** de 64 puntos, sin ningún grupo; solo cambia la dimensión:

| Nube | Barra típica (fracción de la distancia media) | 9 barras largas / resto |
|---|---|---|
| Aleatoria, 64 dimensiones | 0.83 | 1.1 |
| Aleatoria, 12 dimensiones | 0.61 | 1.3 |
| **Student KD** (real) | **0.61** | **1.3** |
| Aleatoria, 3 dimensiones | 0.28 | 2.2 |
| Aleatoria, 2 dimensiones | 0.17 | **2.85** |
| **Teacher** (real, 10 grupos) | 0.23 | **2.85** |

KD se comporta como una nube aleatoria de 12 dimensiones, y una nube aleatoria plana (2-D), sin ningún grupo, da el mismo cociente que el Teacher. Para la pérdida, "formar grupos por clase" y "aplastar la nube" valen lo mismo, y aplastar es mucho más fácil porque no hace falta saber las clases. Así que el entrenamiento hace eso.

**Evidencia en los modelos reales:**

- **Dimensión efectiva** (cuántas direcciones llevan la varianza): Teacher 8.9, KD 12.0, KD+Top-pi **2.7**, Top-pi sin etiquetas **1.2** (fig 4a).
- **Nube real frente a una gaussiana con su misma covarianza** (fig 4b): el Teacher está muy lejos de su gaussiana (mediana de barra 0.23 frente a 0.56), así que sus grupos son reales. KD+Top-pi está cerca de la suya (0.36 frente a 0.45): casi todo se explica por la baja dimensión.
- **La cola larga:** la dirección dominante de KD+Top-pi es casi la norma del vector (correlación 0.91), con una cola de unas pocas imágenes muy lejos. Las barras largas están en esa cola: cuando aíslan un punto, ese punto está en el percentil 94 de norma. En el Teacher solo el 3 % de las barras largas aíslan un punto; el resto separan grupos.
- **Al cortar las 9 aristas más largas de un lote de 64:** en el Teacher salen ~8.6 trozos de 3 o más puntos con pureza de clase 0.88; en KD+Top-pi sale un trozo grande de ~50 puntos y unos ~7 puntos sueltos (pureza 0.34).
- En la PCA (fig 5), KD+Top-pi tiene forma de cometa: un núcleo denso y una cola.

**Top `h0-pi-norm` con etiquetas pierde 2.1 puntos** porque esta geometría pelea con la CE: le pide una forma que no sirve para clasificar (hipótesis, encaja con lo anterior).

## 7. `h0-matched` y Top sin etiquetas

**`h0-matched` mejora un poco la estructura de clases con KD** (aristas cortas de la misma clase: 63 % frente a 61 % de KD). Usa la correspondencia: compara pares concretos de imágenes tomados del MST del Teacher, y el 92 % de esas parejas son de la misma clase. Así le dice al Student "estas dos van juntas". Con KD el efecto es pequeño porque su peso es unas 30 veces menor. A cambio, **no copia la forma del diagrama** (fig 7): su distancia `h0-pi-norm` apenas baja (0.23 frente a 0.28). En resumen: pi-norm copia la forma, matched copia quién va con quién, y ninguna copia las dos cosas.

> **Teoría (`h0-matched` es destilación relacional).** Su pérdida es
>
> L = ½ · [ media_{(i,j) ∈ MST_T} (D_S[i,j] − D_T[i,j])² + media_{(i,j) ∈ MST_S} (D_S[i,j] − D_T[i,j])² ]
>
> con D las distancias normalizadas. Viene de los *Topological Autoencoders* de Moor et al. (2020), y es una versión restringida a las aristas del MST de la pérdida de distancias de RKD (*Relational Knowledge Distillation*, Park et al., 2019, que también aparece en las tablas del paper de TopKD). A diferencia de `h0-pi-norm`, **no es invariante a permutaciones**: si se barajan las imágenes del Student, la pérdida cambia (en el ejemplo de juguete del ADR 0005, pasa de 0 a 0.94). Por eso puede transmitir qué imágenes van juntas. Su gradiente sobre una arista del Teacher (i, j) tira de las imágenes i y j hacia la distancia que tienen en el Teacher; como el 92 % de esas aristas unen la misma clase, la mayor parte del gradiente agrupa imágenes de la misma clase.

**Top `h0-pi-norm` sin etiquetas: 21 %, peor que el Student sin entrenar (38 %).**

- Mueren 60 de los 64 canales de la última capa; la dimensión efectiva baja a 1.2.
- La nube es prácticamente una línea con todas las clases mezcladas (UMAP, fig 5).
- Aun así, su diagrama es el más parecido al del Teacher de todo el grid (0.02), y es casi idéntico al de una gaussiana con su covarianza: ha aprendido "una línea con el espaciado correcto".
- La pérdida no tiene ningún motivo para conservar información, y no cambia si se apagan canales. El Student aleatorio sí tenía 64 rasgos con algo de información; el entrenamiento los destruye. Que sea el *weight decay* quien mata los canales es una hipótesis plausible, no comprobada.

**Top `h0-matched` sin etiquetas: 79.5 %.**

- La información de clase llega por qué imágenes son vecinas en el Teacher, sin ver nunca una etiqueta ni los logits.
- Su dirección principal separa vehículos de animales, igual que la del Teacher; en la UMAP los vehículos salen separados y los animales mezclados entre sí.
- Se queda por debajo de KD (86.7 %) porque solo restringe unos 126 de los 2016 pares de cada lote, no ve logits y su nube es de baja dimensión (2.5).

> **Teoría (la cabeza de sondeo).** Es el protocolo de *linear probing* (Alain y Bengio, 2016), el estándar para evaluar representaciones aprendidas sin etiquetas: se congela la red y se ajusta solo un clasificador lineal encima. Mide cuánta información de clase es **linealmente accesible** en los rasgos. La referencia natural es la misma medida sobre la red sin entrenar: una red convolucional con pesos aleatorios ya da rasgos útiles (aquí 38 %), así que un método sin etiquetas solo aporta si supera esa cifra. `h0-pi-norm` queda por debajo: el entrenamiento destruye información en vez de crearla.
>
> **Teoría (canales muertos).** Los rasgos de la última capa salen de una ReLU seguida de un promedio, así que son ≥ 0, y un canal cuya entrada es negativa para todas las imágenes da 0 siempre y no recibe gradiente (*dying ReLU*). La pérdida `h0-pi-norm` no penaliza perder canales (solo mira 63 distancias normalizadas) y el *weight decay* encoge los pesos que no reciben gradiente. Es plausible que esto explique los 60 canales muertos, pero no lo hemos comprobado.

**Ablación de 3 pares = solo el último:** en las capas 0 y 1 no hay estructura de clases, ni siquiera en el Teacher, y KD ya las iguala (ADR 0007). No hay nada que transferir ahí.

## 8. Frente al paper: por qué allí sí mejora

Hipótesis, no comprobadas con experimentos:

1. **No es la misma pérdida.** El paper aproxima las imágenes de persistencia con una red (RipsNet); aquí se calculan exactas. Su propia tabla 20 dice que TopKD **no acerca de forma consistente** el diagrama del Student al del Teacher, y aun así mejora. Aquí pasa lo contrario: el diagrama se acerca mucho y la precisión no mejora. Juntas, sugieren que su mejora no viene de copiar la topología sino de algún efecto regularizador de RipsNet.
2. **El dataset cambia lo que significa el diagrama.** En CIFAR-10 un lote de 64 tiene ~6 imágenes por clase y el diagrama dice "10 grupos", lo mismo que KD. En CIFAR-100 (el paper) el número esperado de clases distintas en un lote de 64 es 100 · (1 − 0.99⁶⁴) ≈ 47, casi una imagen por clase: el diagrama ya no ve grupos de clase sino cómo se reparten muchas clases, algo que KD quizá no cubre. El propio paper (tabla 5) encuentra que H0 funciona mejor que H1 y lo atribuye a que H0 describe clusters.
3. **Student más pequeño.** ResNet-8 (0.08 M, 60 épocas) frente a ResNet-20 (0.27 M, 240 épocas). El nuestro está en su techo.
4. **Su mejora también es pequeña.** +0.92 sobre KD, con varianzas de 0.19–0.59 en su tabla 6, ajustando γ entre 1 y 50. A su favor: en su tabla 11 todos los γ quedan por encima de KD.

## 9. ¿Los resultados son buenos?

Como experimento, sí: 3 semillas, misma configuración, métricas medidas igual en todos los modelos, tendencias consistentes. Lo que no son es *positivos* para el paper, y eso también es un resultado:

- En destilación las mejoras típicas son de ~1 punto; nadie esperaba +5.
- La pregunta del proyecto era si la pérdida topológica hace que el Student tome la forma del Teacher y si eso ayuda más que KD. Respuesta: la forma del diagrama sí se copia; la precisión no mejora; y sabemos por qué (el diagrama no sabe quién es quién y se imita aplastando la nube).
- Eso solo se ve con persistencia exacta, que era justo la aportación del proyecto frente a RipsNet.
- Resultado positivo: `h0-matched` sin etiquetas (79.5 % frente a 38 % sin entrenar y 21 % con `h0-pi-norm`) muestra que lo que transmite información es la correspondencia entre imágenes, no el diagrama.

## 10. Qué está comprobado y qué no

| # | Resultado | ¿Funcionó? | Explicación | Figura | Seguridad |
|---|---|---|---|---|---|
| 1 | Saltos en épocas 38 y 46 | — | Bajadas del learning rate | 2a, 8 | Comprobado |
| 2 | Entrenamiento ≈ validación | — | Límite de capacidad | 2b, 8 | Comprobado |
| 3 | KD +0.8 | ✔ | Salidas suavizadas del Teacher | 1a | Comprobado |
| 4 | KD sin etiquetas = con etiquetas | ✔ | La salida del Teacher ya contiene la etiqueta | 1a, 9 | Comprobado |
| 5 | KD+Top ≈ KD | ✘ | Redundancia, capacidad, cabeza lineal | 1a, 3b | Hipótesis bien apoyada |
| 6 | `h0-pi-norm` copia el diagrama | ✔ como pérdida | La optimiza (0.28 → 0.03) | 3a, 7 | Comprobado |
| 7 | …pero mezcla clases | ✘ | Baja dimensión + cola larga | 4, 5, 6 | Comprobado |
| 8 | Top `h0-pi-norm` con etiquetas −2.1 | ✘ | Pelea con la CE | 1a | Hipótesis |
| 9 | Top `h0-pi-norm` sin etiquetas 21 % | ✘ | Nube 1-D, canales muertos | 4a, 5 | Comprobado (canales por weight decay: hipótesis) |
| 10 | Top `h0-matched` sin etiquetas 79.5 % | ✔ parcial | Correspondencia entre imágenes | 1b, 5 | Comprobado |
| 11 | `h0-matched` mejora clases con KD | ✔ leve | Ídem, con poco peso | 3a | Comprobado |
| 12 | 3 pares = último par | — | Sin estructura en capas 0–1 | 1a | Comprobado (ADR 0007) |
| 13 | El paper sí mejora | ? | RipsNet, CIFAR-100, Student mayor | — | Hipótesis |
| 14 | La última capa del Teacher está colapsada (neural collapse); los Students no | — | Capacidad; `h0-matched` es el que más se acerca | sección 5 | Comprobado (semilla 0) |

**Límites:** solo 3 semillas; la geometría (figs 4–7 y la tabla de geometría) es de la semilla 0; el clasificador lineal de la sección 5 se ajusta sobre la propia nube de test (2 mitades); la gaussiana de comparación es un único sorteo; la dimensión efectiva es un resumen de un número.

## Archivos

| Archivo | Qué es |
|---|---|
| [`figures/`](figures/) y su [`README.md`](figures/README.md) | Las 9 figuras y qué muestra cada una |
| [`analysis/geometry_pair2_s0.csv`](analysis/geometry_pair2_s0.csv) | Métricas de geometría de la última capa (dimensión efectiva, comparación con gaussiana, cortes del MST…) |
| [`runs.csv`](runs.csv), [`summary.csv`](summary.csv) | Resultados por run y por configuración |
| `runs/<modelo>_s<semilla>/metrics.csv` | Curvas por época de cada run |
| [`../../scripts/analyse_scratch_grid.py`](../../scripts/analyse_scratch_grid.py) | Script que genera todo lo anterior |

## Referencias

- Adams, H. et al. (2017). Persistence images: a stable vector representation of persistent homology. *JMLR* 18(8).
- Alain, G. y Bengio, Y. (2016). Understanding intermediate layers using linear classifier probes. arXiv:1610.01644.
- Beyer, K., Goldstein, J., Ramakrishnan, R. y Shaft, U. (1999). When is "nearest neighbor" meaningful? *ICDT*.
- Chazal, F., de Silva, V. y Oudot, S. (2014). Persistence stability for geometric complexes. *Geometriae Dedicata* 173.
- Cho, J. H. y Hariharan, B. (2019). On the efficacy of knowledge distillation. *ICCV*.
- Cohen-Steiner, D., Edelsbrunner, H. y Harer, J. (2007). Stability of persistence diagrams. *Discrete & Computational Geometry* 37.
- Hinton, G., Vinyals, O. y Dean, J. (2015). Distilling the knowledge in a neural network. arXiv:1503.02531.
- Keskar, N. S. et al. (2017). On large-batch training for deep learning: generalization gap and sharp minima. *ICLR*.
- Kim, J., You, J., Lee, D., Kim, H. Y. y Jung, J.-H. (2024). Do topological characteristics help in knowledge distillation? *ICML* (el paper de TopKD).
- Mirzadeh, S. I. et al. (2020). Improved knowledge distillation via teacher assistant. *AAAI*.
- Moor, M., Horn, M., Rieck, B. y Borgwardt, K. (2020). Topological autoencoders. *ICML*.
- Müller, R., Kornblith, S. y Hinton, G. (2019). When does label smoothing help? *NeurIPS*.
- Papyan, V., Han, X. Y. y Donoho, D. L. (2020). Prevalence of neural collapse during the terminal phase of deep learning training. *PNAS* 117(40).
- Park, W., Kim, D., Lu, Y. y Cho, M. (2019). Relational knowledge distillation. *CVPR*.
- Smith, S. L. y Le, Q. V. (2018). A Bayesian perspective on generalization and stochastic gradient descent. *ICLR*.
- Steele, J. M. (1988). Growth rates of Euclidean minimal spanning trees with power weighted edges. *Annals of Probability* 16(4).

Las referencias están citadas de memoria: comprobad año, revista y páginas antes de usarlas en la memoria.
