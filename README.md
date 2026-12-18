# textModel-cpp

Un modelo de lenguaje tipo GPT escrito **desde cero en C++17**, sin frameworks de deep learning. El forward, el backward y el optimizador están implementados a mano; OpenBLAS se usa para las multiplicaciones de matrices. Se entrena en CPU con artículos de Wikipedia en español.

## Características

- Transformer *decoder-only* con *pre-norm* y conexiones residuales
- Atención multi-cabeza causal con **RoPE**
- **RMSNorm** y feed-forward **SwiGLU**
- *Weight tying* entre el embedding y la capa de salida
- **AdamW**, *gradient clipping*, *gradient accumulation* y *warmup* + *cosine schedule*
- Tokenizador **BPE** a nivel de bytes (librería `tokenizers` de Hugging Face)

## Arquitectura

| Hiperparámetro | Valor |
|---|---|
| Dimensión del modelo (`dim_model`) | 256 |
| Bloques (`num_layers`) | 4 |
| Cabezas de atención (`num_heads`) | 8 |
| Dimensión por cabeza | 32 |
| Dimensión SwiGLU (`dim_ff`) | 704 |
| Contexto (`seq_len`) | 256 tokens |
| Vocabulario (`vocab_size`) | 8192 |
| Parámetros totales | ~5,3 millones |

Cada bloque calcula:

```math
\boxed{H = X + \text{MHA}(\text{RMSNorm}(X)), \qquad Y = H + \text{SwiGLU}(\text{RMSNorm}(H))}
```

Atención causal, con RoPE aplicado sobre las consultas y claves:

```math
\boxed{\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^{\top}}{\sqrt{d_h}} + M_{\text{causal}}\right)V}
```

Feed-forward:

```math
\boxed{\text{SwiGLU}(X) = \left(\text{SiLU}(XW_a) \odot XW_b\right)W_c}
```

Salida, reutilizando la matriz de embeddings:

```math
\boxed{\text{logits} = \hat{H}E^{\top}}
```

Hay más detalle en [`arquitectura_gpt.pdf`](arquitectura_gpt.pdf) y en los comentarios de [`src/model.h`](src/model.h).

## Estructura

```
textModel-cpp/
├── dataset/
│   ├── convert_dataset.py   # descarga Wikipedia, entrena el BPE y genera el .bin
│   └── tokenizer.json       # tokenizador entrenado
├── src/
│   ├── model.h              # arquitectura, backward y AdamW
│   ├── train.cpp            # entrenamiento
│   ├── generate.cpp         # generación de texto
│   └── encode.py            # tokenización del prompt
├── arquitectura_gpt.pdf
├── model.bin                # pesos (float32)
├── prompt.txt
└── prompt_ids.txt
```

## Requisitos

- Compilador con soporte de C++17 y OpenMP (`g++`)
- OpenBLAS con sus archivos de desarrollo (el código incluye `<openblas/cblas.h>`)
- Python 3 con las dependencias:

```bash
pip install datasets tokenizers numpy
```

## Uso

Todos los comandos se ejecutan desde la raíz del proyecto.

### 1. Preparar el dataset

```bash
python dataset/convert_dataset.py
```

Descarga 40.000 artículos de Wikipedia en español, entrena el tokenizador y genera `dataset/wikipedia_es.bin` (tokens `uint16`). También **sobrescribe** `dataset/tokenizer.json`.

### 2. Entrenar

```bash
g++ -O3 -march=native -fopenmp -fassociative-math -fno-signed-zeros -fno-trapping-math \
    -std=c++17 -I/usr/include/openblas src/train.cpp -o train -lopenblas && ./train
```

| Parámetro | Valor |
|---|---|
| Pasos | 10.000 |
| *Warmup* | 200 |
| Acumulación de gradiente | 4 secuencias |
| Learning rate | de 3e-4 a 3e-5 |
| Norma máxima del gradiente | 1.0 |

El modelo se guarda en `model.bin` cada 500 pasos. El entrenamiento siempre empieza desde cero, así que una nueva ejecución sobrescribe ese archivo.

### 3. Generar texto

Escribí tu texto en `prompt.txt`, tokenizalo y ejecutá el generador:

```bash
python src/encode.py
g++ -O3 -march=native -fopenmp -std=c++17 -I/usr/include/openblas src/generate.cpp -o generate -lopenblas
./generate
```

## Notas

- `model.bin` solo sirve con la misma arquitectura y el mismo `tokenizer.json` con los que se entrenó.
- `dataset/wikipedia_es.bin` no se incluye en el repositorio por su tamaño; se genera con el paso 1.

## Datos

El texto de entrenamiento proviene de [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.es`), cuyo contenido tiene licencia CC BY-SA.
