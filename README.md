# textModel-cpp 🧠
 
**textModel-cpp** es un modelo de lenguaje tipo GPT **escrito completamente desde cero en C++**: transformer estilo LLaMA con *backpropagation* hecho a mano, optimizador AdamW, entrenamiento en CPU y generación de texto por consola. No usa PyTorch ni ningún framework de deep learning; solo [OpenBLAS](https://www.openblas.net/) para multiplicar matrices.
 
Está entrenado con artículos de **Wikipedia en español** y tiene **~5,3 millones de parámetros**.
 
---
 
## Tabla de contenidos
 
1. [Características](#características)
2. [Estructura del repo](#estructura-del-repo)
3. [Requisitos](#requisitos)
4. [Cómo probarlo](#cómo-probarlo)
5. [Cómo se conecta todo](#cómo-se-conecta-todo)
6. [Dataset](#dataset)
7. [Tokenizador (BPE)](#tokenizador-bpe)
8. [Arquitectura del modelo](#arquitectura-del-modelo)
9. [Entrenamiento](#entrenamiento)
10. [Generación](#generación)
11. [Archivos generados](#archivos-generados)
12. [Cambiar el tamaño del modelo](#cambiar-el-tamaño-del-modelo)
13. [Problemas frecuentes](#problemas-frecuentes)
14. [Limitaciones e ideas](#limitaciones-e-ideas)
15. [Créditos](#créditos)
 
---
 
## Características
 
- **Transformer decoder-only estilo LLaMA**: *pre-norm*, conexiones residuales, **RoPE** (posiciones rotatorias), **RMSNorm** y feed-forward **SwiGLU**.
- **Forward y backward escritos a mano**: embeddings, atención multi-cabeza causal, feed-forward, normalización y pérdida cross-entropy fusionada con softmax. No hay autograd.
- ***Weight tying***: el embedding de tokens se reutiliza como capa de salida.
- **AdamW** con *gradient clipping*, *gradient accumulation* y *learning rate* con warmup + cosine decay.
- **Tokenizador BPE a nivel de bytes** (librería `tokenizers` de Hugging Face): sin tokens desconocidos, cualquier texto UTF-8 se puede codificar.
- **Generación** con temperatura, top-k y penalización de repeticiones.
- **Fórmulas documentadas en el código**: cada operación de `src/model.h` lleva su derivación en LaTeX en los comentarios.
 
---
 
## Estructura del repo
 
```text
textModel-cpp/
├── dataset/
│   ├── convert_dataset.py        # descarga Wikipedia, entrena el BPE y genera el .bin
│   ├── tokenizer.json            # tokenizador entrenado
│   └── wikipedia_es.bin          # dataset tokenizado (Git LFS)
├── src/
│   ├── model.h                   # arquitectura, backward, AdamW, guardado de pesos
│   ├── train.cpp                 # bucle de entrenamiento
│   ├── generate.cpp              # generación de texto
│   └── encode.py                 # tokeniza el prompt (lo llama generate)
├── arquitectura_gpt.pdf          # explicación de la arquitectura
├── model.bin                     # pesos entrenados (float32)
├── prompt.txt                    # (generado) último prompt
├── prompt_ids.txt                # (generado) ids del último prompt
└── README.md
```
 
---
 
## Requisitos
 
| Herramienta | Para qué |
|---|---|
| `g++` con C++17 | compilar |
| OpenBLAS (`libopenblas-dev` en Debian/Ubuntu) | multiplicación de matrices |
| [nlohmann/json](https://github.com/nlohmann/json) (`nlohmann-json3-dev`) | solo `generate`: lee `tokenizer.json` |
| Python 3 + `datasets`, `tokenizers`, `numpy` | preparar el dataset y tokenizar el prompt |
| [Git LFS](https://git-lfs.com/) | descargar `dataset/wikipedia_es.bin` |
| Extensión de VS Code `Comment Formula` | *(opcional)* ver las fórmulas de `model.h` renderizadas |
 
```bash
sudo apt install build-essential libopenblas-dev nlohmann-json3-dev python3-pip git-lfs
pip install datasets tokenizers numpy
```
 
El código incluye `<openblas/cblas.h>`. Si en tu distro el header está en otra ruta, ajustá ese `#include` en `src/model.h`.
 
---
 
## Cómo probarlo
 
> Todos los comandos se corren **desde la raíz del repo**: las rutas (`dataset/`, `model.bin`) son relativas.
 
El repo ya trae `model.bin` y `tokenizer.json`, así que podés generar texto sin entrenar nada:
 
```bash
git clone https://github.com/leandrogallo-dev/textModel-cpp.git
cd textModel-cpp
git lfs pull        # solo hace falta si vas a entrenar
 
g++ -O3 -march=native -DNDEBUG -std=c++17 -I/usr/include/openblas \
    src/generate.cpp -o generate -lopenblas
 
./generate "La historia de Argentina" 200 0.65 20
```
 
Para entrenar vos mismo:
 
```bash
# 1. Dataset (solo si no usás el de LFS)
python dataset/convert_dataset.py
 
# 2. Compilar y entrenar
g++ -O3 -march=native -fopenmp -fassociative-math -fno-signed-zeros -fno-trapping-math \
    -std=c++17 -I/usr/include/openblas src/train.cpp -o train -lopenblas
./train
 
# 3. Generar
./generate "La historia de Argentina" 200 0.65 20
```
 
Detalles de cada paso:
 
| Paso | Comando | Qué hace | Salida |
|---|---|---|---|
| 1 | `python dataset/convert_dataset.py` | descarga Wikipedia, entrena el BPE y tokeniza | `tokenizer.json`, `wikipedia_es.bin` |
| 2 | `./train` | entrena 10.000 pasos y guarda los pesos cada 500 | `model.bin` |
| 3 | `./generate "texto"` | continúa el texto que le pasás | texto por consola |
 
> ⚠️ `./train` **siempre empieza desde cero** y sobrescribe `model.bin`. Si querés conservar los pesos actuales, copiá el archivo antes.
 
Uso de `generate`:
 
```text
./generate [prompt] [max_tokens] [temperatura] [top_k] [seed]
```
 
| Argumento | Por defecto | Significado |
|---|---|---|
| `prompt` | *(vacío)* | texto inicial; vacío arranca solo desde `<\|eot\|>` |
| `max_tokens` | 200 | cantidad máxima de tokens a generar |
| `temperatura` | 0.8 | `0` = *greedy*; más alto = más variado |
| `top_k` | 40 | cantidad de candidatos entre los que se sortea |
| `seed` | aleatoria | semilla del muestreo (para repetir resultados) |
 
---
 
## Cómo se conecta todo
 
### Pipeline de datos
 
```mermaid
flowchart LR
    A["wikimedia/wikipedia (es)"] -->|"convert_dataset.py"| B["tokenizer.json"]
    A -->|"convert_dataset.py"| C["wikipedia_es.bin"]
    C --> D["./train"]
    D -->|"cada 500 pasos"| E["model.bin"]
    E --> F["./generate"]
    B --> F
    G["prompt"] --> F
    F -->|"system()"| H["encode.py"]
    B --> H
    H -->|"prompt_ids.txt"| F
```
 
### Dependencias entre archivos de código
 
```mermaid
flowchart TB
    MH["model.h"] --> BLAS["OpenBLAS"]
    TR["train.cpp"] --> MH
    GEN["generate.cpp"] --> MH
    GEN --> JSON["nlohmann/json"]
    GEN -.->|"system()"| ENC["encode.py"]
```
 
- `model.h` no sabe nada de texto ni de tokenizadores: solo trabaja con ids enteros.
- `train.cpp` es lo único que lee `wikipedia_es.bin`.
- `generate.cpp` lee `tokenizer.json` para **decodificar** (ids → texto) y llama a `encode.py` para **codificar** el prompt (texto → ids), porque el BPE se entrena y se aplica con la librería de Python.
 
### Contrato entre programas
 
Los programas **solo se comunican por archivos**:
 
- `model.bin` es `float32` crudo, **sin cabecera**. Depende de los hiperparámetros de `model.h`: `GPT::load` no valida el tamaño, así que si no coinciden se cargan pesos incorrectos sin ningún aviso.
- `tokenizer.json` tiene que ser el mismo con el que se tokenizó el dataset de entrenamiento. Si lo regenerás, hay que **reentrenar**.
- `vocab_size` en `model.h` y `VOCAB` en `convert_dataset.py` tienen que valer lo mismo (8192).
 
---
 
## Dataset
 
`dataset/convert_dataset.py` hace todo el trabajo de preparación:
 
1. Descarga en *streaming* los primeros **40.000 artículos** de [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.es`) a un archivo temporal, un artículo por línea y con los saltos de línea reemplazados por espacios.
2. Entrena el tokenizador BPE sobre ese texto.
3. Tokeniza todo por lotes de 256 artículos (para no agotar la RAM) y escribe `dataset/wikipedia_es.bin`.
4. Borra el archivo temporal y verifica que el id máximo sea menor que el tamaño del vocabulario.
 
Cada artículo termina con el token especial `<|eot|>`, que marca el fin de documento. El `.bin` es una secuencia continua de ids `uint16` (2 bytes por token).
 
`dataset/wikipedia_es.bin` se versiona con **Git LFS** porque es grande. Si preferís no descargarlo, lo regenerás con el script.
 
---
 
## Tokenizador (BPE)
 
Se entrena con la librería `tokenizers` de Hugging Face dentro de `convert_dataset.py`:
 
| Propiedad | Valor |
|---|---|
| Algoritmo | BPE a nivel de bytes (estilo GPT-2) |
| Tamaño del vocabulario | 8192 |
| Token especial | `<\|eot\|>` (fin de documento) |
| Pre-tokenizador | `ByteLevel` sin prefijo de espacio |
| Alfabeto inicial | los 256 bytes |
 
Al ser *byte-level*, cualquier texto UTF-8 se puede codificar sin tokens desconocidos. Los ids se guardan como `uint16`, por eso el vocabulario tiene que ser menor a 65536.
 
**Decodificación en C++**: el vocabulario de `tokenizer.json` representa cada byte con un carácter Unicode imprimible (`Ġ` es un espacio, `Ċ` un salto de línea). `generate.cpp` invierte ese mapeo (`build_unicode_to_byte`) para reconstruir los bytes originales y mostrar el texto.
 
**Codificación del prompt**: `generate` guarda el texto en `prompt.txt`, ejecuta `python3 src/encode.py prompt.txt > prompt_ids.txt` y lee los ids resultantes.
 
---
 
## Arquitectura del modelo
 
Todo vive en `src/model.h`.
 
### Hiperparámetros por defecto
 
| Constante | Valor | Significado |
|---|---|---|
| `dim_model` | 256 | ancho del modelo $d$ |
| `num_layers` | 4 | cantidad de bloques $L$ |
| `num_heads` | 8 | cabezas de atención |
| `dim_head` | 32 | dimensión por cabeza $d_h = d / h$ |
| `dim_ff` | 704 | ancho interno del SwiGLU |
| `seq_len` | 256 | contexto $T$ en tokens |
| `vocab_size` | 8192 | tamaño del vocabulario $V$ |
| `seed` | 42 | semilla del generador aleatorio |
 
### Parámetros
 
| Componente | Cuenta | Parámetros |
|---|---|---|
| Embedding de tokens (compartido con la salida) | $V \cdot d$ | 2.097.152 |
| Atención por bloque (`Wq`, `Wk`, `Wv`, `Wo`) | $4d^2$ | 262.144 |
| SwiGLU por bloque (`gate`, `up`, `down`) | $3 \cdot d \cdot d_{ff}$ | 540.672 |
| Normalizaciones por bloque (`n1`, `n2`) | $2d$ | 512 |
| **Total por bloque** | | 803.328 |
| 4 bloques | | 3.213.312 |
| Norma final | $d$ | 256 |
| **Total** | | **5.310.720** |
 
No hay biases en ninguna capa lineal. Como `model.bin` guarda `float32` crudo, su tamaño es 5.310.720 × 4 = 21.242.880 bytes (~21 MB).
 
### Flujo general
 
```mermaid
flowchart TB
    IDS["ids de tokens (T)"] --> TE["TokenEmbedding (V × d)"]
    TE --> BLK["4 × TransformerBlock"]
    BLK --> LNF["RMSNorm final"]
    LNF --> HEAD["logits = H · Eᵀ (weight tying)"]
    HEAD --> LOG["logits (T × V)"]
    LOG --> CE["Softmax + Cross-Entropy"]
```
 
No hay embedding de posición aprendido: la posición entra por **RoPE** dentro de la atención. La capa de salida **reutiliza** la matriz de embeddings $E$, así que no existe una matriz de salida aparte.
 
### Bloque Transformer (pre-norm)
 
```mermaid
flowchart TB
    X["x"] --> N1["RMSNorm 1"] --> MHA["Atención causal + RoPE"] --> ADD1(("+"))
    X --> ADD1
    ADD1 --> N2["RMSNorm 2"] --> FFN["SwiGLU"] --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 --> Y["y"]
```
 
$$
\boxed{H = X + \mathrm{MHA}\big(\mathrm{RMSNorm}(X)\big), \qquad Y = H + \mathrm{SwiGLU}\big(\mathrm{RMSNorm}(H)\big)}
$$
 
### Componentes
 
| Estructura | Qué hace |
|---|---|
| `TokenEmbedding` | tabla de búsqueda $V \times d$ |
| `RMSNormalization` | normalización por raíz cuadrática media con `gamma` aprendido |
| `RoPE` | rotación de pares de dimensiones según la posición (tablas de seno y coseno precalculadas) |
| `Linear` | $Y = XW$ (sin bias) usando `cblas_sgemm` |
| `MultiHeadAttention` | proyecciones Q, K, V, RoPE, máscara causal, softmax y proyección de salida |
| `SwiGLU` | feed-forward con compuerta: `gate`, `up` y `down` |
| `TransformerBlock` | un bloque pre-norm con conexiones residuales |
| `Softmax` | softmax estable + cross-entropy, con el gradiente ya fusionado |
| `GPT` | embedding + bloques + norma final + salida con *weight tying* |
| `AdamW` | optimizador, recorte de gradiente y *learning rate schedule* |
 
Las multiplicaciones de matrices pasan por tres envoltorios de `cblas_sgemm` (`matrixMultAB`, `matrixMultAtB`, `matrixMultABt`) que **acumulan** en la salida (`beta = 1`). Así los gradientes se suman solos entre micro-batches.
 
### Matemática principal
 
**RMSNorm** (por token $i$, con $x_i \in \mathbb{R}^d$):
 
$$
\boxed{r_i = \frac{1}{\sqrt{\frac{1}{d}\sum_{k=1}^{d} x_{ik}^{2} + \varepsilon}}, \qquad \hat{x}_{ij} = x_{ij}\, r_i, \qquad y_{ij} = \gamma_j\, \hat{x}_{ij}}
$$
 
**RoPE** (cada par de dimensiones $(x_{2m}, x_{2m+1})$ se rota un ángulo $p\,\theta_m$ según la posición $p$):
 
$$
\boxed{\theta_m = 10000^{-2m/d_h}, \qquad \begin{pmatrix} y_{2m} \\ y_{2m+1} \end{pmatrix} = \begin{pmatrix} \cos p\theta_m & -\sin p\theta_m \\ \sin p\theta_m & \cos p\theta_m \end{pmatrix}\begin{pmatrix} x_{2m} \\ x_{2m+1} \end{pmatrix}}
$$
 
**Atención causal** (`M` vale $-\infty$ por encima de la diagonal):
 
$$
\boxed{\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\left(\frac{Q'K'^{\top}}{\sqrt{d_h}} + M\right)V}
$$
 
donde $Q'$ y $K'$ son $Q$ y $K$ después de aplicar RoPE.
 
**SwiGLU**:
 
$$
\boxed{\mathrm{SwiGLU}(X) = \Big(\mathrm{SiLU}(XW_a) \odot XW_b\Big)W_c, \qquad \mathrm{SiLU}(z) = z\,\sigma(z)}
$$
 
**Salida con *weight tying***:
 
$$
\boxed{\mathrm{logits} = \hat{H}\,E^{\top}}
$$
 
**Pérdida** (cross-entropy estable, con $M_i = \max_j z_{ij}$):
 
$$
\boxed{\ell_i = -z_{i,t_i} + M_i + \log\sum_{j=1}^{V} e^{z_{ij} - M_i}, \qquad L = \frac{1}{T}\sum_{i=1}^{T} \ell_i}
$$
 
### Inicialización
 
Embedding y pesos lineales $\sim \mathcal{N}(0,\, 0.02^2)$; `gamma = 1` en todas las normalizaciones. Con esta inicialización, la pérdida del primer paso debería rondar $\ln V \approx 9{,}01$ (distribución casi uniforme).
 
### Backpropagation
 
No hay autograd: cada módulo guarda en caché lo que necesita en el forward y tiene su `backward()` derivado a mano. `GPT::backward` recorre la red al revés: softmax → salida → norma final → bloques (del último al primero) → embedding. Los gradientes se **acumulan** (`+=`) hasta que el optimizador los consume y `zero_grad()` los pone en cero.
 
**Softmax + cross-entropy** (con $N_{acc}$ = `grad_accum`):
 
$$
\boxed{\frac{\partial L}{\partial z_{ik}} = \frac{1}{N_{acc}\,T}\Big(y_{ik} - \mathbb{1}[k = t_i]\Big)}
$$
 
**Capa lineal**:
 
$$
\boxed{\frac{\partial L}{\partial W} = X^{\top} G, \qquad \frac{\partial L}{\partial X} = G\,W^{\top}}
$$
 
**RMSNorm**, con $s_i = \frac{1}{d}\sum_k G_{ik}\,\gamma_k\,\hat{x}_{ik}$:
 
$$
\boxed{\frac{\partial L}{\partial x_{ij}} = r_i\Big(G_{ij}\gamma_j - \hat{x}_{ij}\, s_i\Big), \qquad \frac{\partial L}{\partial \gamma_j} = \sum_{i} G_{ij}\,\hat{x}_{ij}}
$$
 
**Softmax de la atención** (por fila $i$, solo sobre las posiciones $k \le i$):
 
$$
\boxed{dS_{ij} = \frac{1}{\sqrt{d_h}}\, A_{ij}\left(dA_{ij} - \sum_{k=0}^{i} dA_{ik}\,A_{ik}\right)}
$$
 
**RoPE**: como es una rotación, su gradiente es la rotación inversa (el ángulo con signo opuesto).
 
**SwiGLU**, con $S = \mathrm{SiLU}(Z)$:
 
$$
\boxed{dU = dH \odot S, \qquad dZ = \big(dH \odot U\big) \odot \mathrm{SiLU}'(Z), \qquad \mathrm{SiLU}'(z) = \sigma(z)\big(1 + z\,(1 - \sigma(z))\big)}
$$
 
**Embedding con *weight tying*** (recibe gradiente por las dos vías: la salida y la búsqueda de tokens):
 
$$
\boxed{dE = D^{\top}\hat{H} \;+\; \text{scatter}\big(dZ_0\big)}
$$
 
---
 
## Entrenamiento
 
Código en `src/train.cpp`.
 
**Datos**: se carga `wikipedia_es.bin` completo en memoria. Cada muestra es una ventana aleatoria de `seq_len` tokens y el objetivo es el mismo texto desplazado un token.
 
**Gradient accumulation**: en cada paso se procesan 4 secuencias de a una y se acumulan sus gradientes, escalados por $1/4$. El batch efectivo es de $4 \times 256 = 1024$ tokens por paso.
 
**Constantes** (se cambian al principio de `main()`):
 
| Parámetro | Valor |
|---|---|
| Pasos totales | 10.000 |
| *Warmup* | 200 pasos |
| Acumulación de gradiente | 4 secuencias |
| Learning rate | de $3 \times 10^{-4}$ a $3 \times 10^{-5}$ |
| Norma máxima del gradiente | 1.0 |
| Log | cada 50 pasos |
| Guardado | cada 500 pasos (`model.bin`) |
 
En total el modelo ve unos 10,2 millones de tokens.
 
**Optimizador**: AdamW con $\beta_1 = 0.9$, $\beta_2 = 0.95$, $\varepsilon = 10^{-8}$ y *weight decay* $\lambda = 0.1$. El decaimiento se aplica a las matrices y al embedding, **no** a los `gamma` de las normalizaciones. Antes de cada paso se recorta la norma global del gradiente:
 
$$
\boxed{g \leftarrow g \cdot \min\left(1,\ \frac{c}{\lVert g \rVert_2}\right), \qquad c = 1}
$$
 
$$
\boxed{m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^{2}}
$$
 
$$
\boxed{\theta_t = (1 - \eta\lambda)\,\theta_{t-1} - \eta\,\frac{m_t / (1-\beta_1^{t})}{\sqrt{v_t / (1-\beta_2^{t})} + \varepsilon}}
$$
 
**Learning rate** (`lr_schedule`): warmup lineal durante $W = 200$ pasos y luego decaimiento coseno hasta el paso final $S = 10000$, de $\eta_{\max} = 3 \times 10^{-4}$ a $\eta_{\min} = 3 \times 10^{-5}$.
 
Durante el warmup ($s < W$):
 
$$
\boxed{\eta(s) = \eta_{\max}\,\frac{s + 1}{W}}
$$
 
Después del warmup ($s \ge W$):
 
$$
\boxed{\eta(s) = \eta_{\min} + \frac{1}{2}\left(\eta_{\max} - \eta_{\min}\right)\left(1 + \cos\left(\pi\,\frac{s - W}{S - W}\right)\right)}
$$
 
**Qué imprime** cada 50 pasos:
 
```text
step 50/10000 | loss: <loss> | lr: <lr> | grad_norm: <norma> | time: <segundos>s | <minutos>min left
```
 
Son el paso, la pérdida de entrenamiento promedio, el *learning rate*, la norma del gradiente (antes del recorte), el tiempo del último intervalo y una estimación de los minutos que faltan.
 
> 💡 Las multiplicaciones de matrices las paraleliza OpenBLAS. Podés limitar los hilos con `OPENBLAS_NUM_THREADS=4 ./train`, por ejemplo para controlar la temperatura de la CPU.
 
---
 
## Generación
 
Código en `src/generate.cpp`.
 
1. Se carga `model.bin` y se lee el vocabulario de `tokenizer.json`.
2. El contexto arranca con `<|eot|>`, seguido de los ids del prompt (codificado con `encode.py`).
3. En cada paso se hace forward sobre los últimos `seq_len` tokens, se toman los logits **solo de la última posición** y se muestrea el siguiente token.
4. El token se decodifica a bytes y se imprime en el momento (*streaming*).
5. Termina al llegar a `max_tokens` o cuando el modelo emite `<|eot|>`.
 
**Penalización de repeticiones**: antes de muestrear, los logits de los tokens que aparecieron en los últimos 64 se penalizan con $\rho = 1.15$:
 
$$
\boxed{z_k \leftarrow \begin{cases} z_k / \rho & \text{si } z_k > 0 \\ z_k \cdot \rho & \text{si } z_k \le 0 \end{cases}}
$$
 
**Muestreo** con temperatura $\tau$ y top-k (se descartan todos los logits fuera de los $k$ mayores):
 
$$
\boxed{p_i = \frac{\exp(z_i / \tau)}{\sum_{j \in \text{top-}k} \exp(z_j / \tau)}}
$$
 
Con `temperatura = 0` el muestreo es *greedy*: siempre se elige el token más probable.
 
---
 
## Archivos generados
 
| Archivo | Lo crea | Lo usan | Contenido |
|---|---|---|---|
| `dataset/tokenizer.json` | `convert_dataset.py` | `generate`, `encode.py` | vocabulario y reglas BPE |
| `dataset/wikipedia_es.bin` | `convert_dataset.py` | `train` | dataset tokenizado (`uint16`) |
| `model.bin` | `train` | `generate` | `float32` crudo de todos los parámetros, sin cabecera |
| `prompt.txt` | `generate` | `encode.py` | último prompt, se sobrescribe en cada ejecución |
| `prompt_ids.txt` | `encode.py` | `generate` | ids del último prompt, se sobrescribe en cada ejecución |
 
El orden de los parámetros en `model.bin` es el de `GPT::params()`: embedding, norma final y, para cada bloque, `Wq`, `Wk`, `Wv`, `Wo`, `gate`, `up`, `down`, `n1` y `n2`.
 
---
 
## Cambiar el tamaño del modelo
 
1. Editá las constantes de `src/model.h`: `dim_model`, `num_layers`, `num_heads`, `dim_ff` o `seq_len`.
   - `dim_model` tiene que ser divisible por `num_heads` (hay un `static_assert`).
   - `dim_head` tiene que ser **par**, porque RoPE rota pares de dimensiones.
2. Recompilá `train` y `generate`.
3. Entrená de nuevo. El `model.bin` anterior **no sirve** (ver [Contrato entre programas](#contrato-entre-programas)).
 
Para cambiar el vocabulario: modificá `VOCAB` en `dataset/convert_dataset.py` y `vocab_size` en `src/model.h` (mismo valor), corré el script otra vez y reentrená.
 
---
 
## Problemas frecuentes
 
| Síntoma | Causa / solución |
|---|---|
| `Error al abrir dataset/wikipedia_es.bin` | corré desde la raíz del repo, o generá el archivo con `convert_dataset.py` |
| `wikipedia_es.bin` pesa ~134 bytes y `./train` se cae | es el puntero de Git LFS: corré `git lfs pull` |
| `No se pudo cargar model.bin` | falta `model.bin` en el directorio actual: corré desde la raíz o entrená primero |
| `No se pudo abrir dataset/tokenizer.json` | corré desde la raíz del repo |
| `nlohmann/json.hpp: No such file or directory` | instalá `nlohmann-json3-dev` |
| `No se pudo ejecutar src/encode.py` | falta `python3` o la librería `tokenizers` (`pip install tokenizers`) |
| `cblas.h: No such file or directory` | instalá OpenBLAS o ajustá el `#include` de `src/model.h` |
| `generate` imprime texto sin sentido | `model.bin` no corresponde a los hiperparámetros de `model.h` o al `tokenizer.json` actual |
| `./train` calienta la CPU | limitá los hilos: `OPENBLAS_NUM_THREADS=4 ./train` |
 
---
 
## Limitaciones e ideas
 
- Es un modelo **muy chico** (~5,3 M de parámetros) entrenado con poco texto: produce español que suena razonable, pero no esperes datos fiables ni coherencia en textos largos.
- La generación **no usa KV-cache**: en cada token se recalcula el forward de toda la ventana de 256 posiciones.
- `train` **no retoma** el entrenamiento: no lee `model.bin` al arrancar ni guarda el estado de AdamW.
- No hay conjunto de validación: la pérdida que se imprime es la de entrenamiento.
- Se procesa **una secuencia por vez** (con acumulación de gradientes) y la atención está escrita con bucles escalares, sin paralelizar.
- Para tokenizar el prompt, `generate` depende de Python.
- Ideas: KV-cache, retomar entrenamiento (cargar pesos y estado de AdamW), conjunto de validación, paralelismo por hilos en la atención, más datos y un modelo más grande, tokenizador BPE propio en C++.
 
---
 
## Créditos
 
- Dataset: [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.es`), contenido bajo licencia CC BY-SA.
- Tokenizador: [🤗 tokenizers](https://github.com/huggingface/tokenizers).
- Álgebra lineal: [OpenBLAS](https://www.openblas.net/).
- Lectura de JSON: [nlohmann/json](https://github.com/nlohmann/json).
- Arquitectura inspirada en [LLaMA](https://arxiv.org/abs/2302.13971): RoPE, RMSNorm y SwiGLU.
- Proyectos relacionados: [ChiChaGPT-cpp](https://github.com/leandrogallo-dev/ChiChaGPT-cpp) y [NumberIA-cpp](https://github.com/leandrogallo-dev/NumberIA-cpp).
 
