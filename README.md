# gtklip

Aplicación de escritorio para indexar videos y audios locales y buscar dentro de ellos por escena o por diálogo. Escribe un índice en SQLite y permite dos modos de búsqueda:

- **Búsqueda visual**: cada video aporta frames (el primero, uno por corte de escena y uno como máximo cada 2 segundos), convertidos en embeddings CLIP ViT-B/32 de 512 dimensiones. Una consulta en lenguaje natural —multilingüe, español incluido— o una imagen de referencia se embeben en el mismo espacio y se ordenan las escenas por similitud coseno.
- **Búsqueda de texto**: el audio de videos y grabaciones se transcribe con Whisper y se indexa con FTS5, permitiendo encontrar qué se dijo y en qué momento.

La interfaz es GTK 4 y la inferencia corre con ONNX Runtime y whisper.cpp, todo en C. Los modelos se ejecutan en CPU; no hay GPU ni entrenamiento.

## Funciones

- Indexado incremental: un archivo cuyo tamaño y fecha de modificación no cambiaron no se reprocesa; si cambiaron, se rehace solo ese archivo.
- La pestaña **Indexado** lista cada archivo con su estado (escenas, texto, duración) y un menú contextual para reindexar por modalidad, revelar en el explorador o quitar del índice.
- Búsqueda por texto con debounce, por imagen de referencia (mismo modelo de visión) y por escena: el hover muestra un GIF de 2,5 s y el click abre el archivo en el timestamp.
- Corte de clips desde un resultado de búsqueda: copia de streams sin recomprimir, con duración elegida o hasta el final.
- Poda automática de archivos que ya no existen en disco.

## Rendimiento

Mediciones sobre el Ryzen 5 5600G de desarrollo (6 núcleos, 12 hilos), con el harness `bench_index` (ver Tests).

### Indexado de frames

El indexado tiene dos fases solapadas (productor-consumidor): `ffmpeg` extrae los JPEG en un hilo mientras la inferencia CLIP + SQLite corre en el otro. El tiempo total es ~`max(extracción, inferencia)`, así que **el cuello de botella depende del video**:

**Extracción** — decode completo del video + scene detection + JPEG 224×224:

| Contenido | Duración | Frames | Extracción |
| --- | --- | --- | --- |
| `testsrc2` 320×240 sintético | 60 min | 1.800 | 1,7 s (~0,001 s/frame) |
| WebM 1920×1080 **AV1** real | 2 h 31 min | 4.860 | **9 min 56 s (~0,12 s/frame)** |

En el video real, decode puro (`ffmpeg -f null`) tarda 9 min 11 s: el costo es **decodificar el codec**, no el scene scoring ni escribir JPEG (~8% adicional). AV1 en software es el caso pesado; h264 1080p decodifica varias veces más rápido.

**Inferencia + base de datos** — lineal por frame, ~0,024 s/frame con lotes de 8:

| Video | Frames | Pipeline total |
| --- | --- | --- |
| 5 min | 150 | 4,0 s |
| 30 min | 900 | 21,7 s |
| 60 min | 1.800 | 42,4 s |

Para el webm de 2 h 31 min: extracción ~10 min vs inferencia ~1,8 min → el indexado queda dominado por la extracción y tarda ~10 min (≈15× más lento que reproducir el video). Storage: ~4,2 KB por frame en SQLite y ~12 KB de JPEG en caché.

### Búsqueda

El costo de ranking depende del tamaño del índice:

- **Por debajo de 4.096 frames** se hace un scan exacto: cargar embeddings y calcular coseno. Con ~5.000 frames son ~16 ms.
- **Por encima del umbral** se usa un índice IVF propio (k-means esférico + celdas en SQLite). La consulta solo compara contra los frames de las celdas más cercanas y reordena por coseno exacto.

| Frames en el índice | Rebuild IVF | Query ANN | Query exacto |
| --- | --- | --- | --- |
| 4.871 (base real) | ~4,1 s | ~2 ms | ~16 ms |
| 10.000 | 6,7 s | 5 ms | 44 ms |
| 50.000 | 27,7 s | 18 ms | 198 ms |

El rebuild es one-shot por cambio del índice: corre al terminar el indexado o al quitar archivos, no dentro de la búsqueda. La búsqueda por frase suma ~7 ms del forward pass del modelo de texto.

### Búsqueda de texto (FTS5)

| Segmentos | Consulta bm25 top-48 |
| --- | --- |
| 10.000 | 4 ms |
| 50.000 | 23 ms |

FTS5 no es cuello de botella a escalas de biblioteca personal (~2.000-3.000 segmentos por hora de audio).

### Notas de medición

- Los videos sintéticos del escalado de inferencia son `testsrc2` 320×240: su decode es trivial, por eso la tabla de pipeline mide casi solo inferencia + SQLite. El video real de 2 h 31 min es 1080p AV1 y muestra el caso dominado por extracción. Una película h264 1080p caería entre ambos extremos.
- La transcripción Whisper no está medida a escala: el modelo `base` en CPU corre aproximadamente a tiempo real o más lento, por lo que una película puede tardar 1-2 h la primera vez (chunked de a 10 minutos).
- La memoria residente durante inferencia es ~370 MB de sesión ONNX Runtime, plana respecto de la cantidad de frames.

## Requisitos

```sh
sudo apt install build-essential meson pkg-config libgtk-4-dev libgdk-pixbuf-2.0-dev \
  libsqlite3-0 ffmpeg curl
```

`libsqlite3-dev` es opcional: sin él, el build usa `libsqlite3.so.0` con el encabezado mínimo de `third_party/sqlite/`. ONNX Runtime no está en Debian 12; `scripts/fetch-deps.sh` descarga el paquete oficial de Linux x64.

Se necesita un reproductor externo (`mpv`, `vlc` o `xdg-open`) para abrir resultados en su timestamp.

**Hardware**: 2 núcleos x86-64 y 4 GB de RAM son el piso; 4 núcleos y 8 GB lo recomendado. Sin GPU. Los modelos ocupan ~1 GB en disco.

## Modelos

| Archivo | Origen |
| --- | --- |
| `models/clip-vision.onnx` | [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32) |
| `models/mclip-text.onnx`, `mclip-vocab.txt` | [sentence-transformers/clip-ViT-B-32-multilingual-v1](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1) |
| `models/mclip-dense.bin` | matriz `2_Dense` extraída del safetensors del modelo de texto |
| `models/ggml-base.bin` | [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) |

```sh
./scripts/fetch-deps.sh   # modelos + ONNX Runtime; verifica tamaño/SHA-256
```

## Compilar y ejecutar

```sh
meson setup build --buildtype=release
meson compile -C build
./build/gtklip
```

También compila en Windows con MSYS2 (UCRT64):

```sh
pacman -S mingw-w64-ucrt-x86_64-toolchain mingw-w64-ucrt-x86_64-meson \
  mingw-w64-ucrt-x86_64-gtk4 mingw-w64-ucrt-x86_64-libsoup3 \
  mingw-w64-ucrt-x86_64-sqlite3 mingw-w64-ucrt-x86_64-ffmpeg \
  mingw-w64-ucrt-x86_64-ntldd mingw-w64-ucrt-x86_64-curl
./scripts/fetch-deps.sh   # baja el ONNX Runtime de Windows
meson setup build --buildtype=release && meson compile -C build
```

`scripts/package-windows.sh` arma el paquete portable con DLLs y `ffmpeg.exe`/`ffprobe.exe`, y `packaging/windows/gtklip.iss` genera el instalador con Inno Setup.

Los modelos se buscan en `$GTKLIP_MODEL_DIR`, `./models`, el directorio de datos del usuario y `../models` respecto del ejecutable. Si faltan, la primera ejecución ofrece descargarlos.

La base queda en `$XDG_DATA_HOME/gtklip/index.sqlite` (o `%LOCALAPPDATA%\gtklip\` en Windows); los JPEG en `$XDG_CACHE_HOME/gtklip/`. Ambas rutas se pueden pisar con `GTKLIP_DB` y `GTKLIP_CACHE`.

## Uso

1. En la pestaña **Indexado**, elegí los archivos con **Seleccionar archivos** (videos `.mp4`/`.mkv`/`.webm` y audios `.mp3`/`.wav`/`.flac`/`.ogg`/`.opus`/`.m4a`/`.aac`/`.wma`) y la modalidad: solo frames, solo texto o ambos.
2. La búsqueda está en la pestaña **Búsqueda**: campo de texto para escenas (Frames), diálogo (Texto) o imagen de referencia (Imagen).
3. Click en un resultado abre el archivo en ese instante y el hover muestra un preview de 2,5 s; el click derecho sobre un resultado permite cortar un clip.

## Base de datos

SQLite en `$XDG_DATA_HOME/gtklip/index.sqlite`, en modo WAL. Tablas:

- `files`: una fila por archivo con su identidad en disco (`size_bytes`, `mtime_seconds`), que decide si hace falta reprocesar.
- `frames`: un frame por escena — `timestamp_seconds`, `embedding` (512 float32 L2-normalizados) y `thumbnail_path`.
- `transcript_segments` + `transcript_state`: fragmentos de Whisper con inicio/fin y la marca de estado por archivo (`ok`/`no-audio`).
- `transcript_fts`: tabla virtual FTS5 de contenido externo sobre `transcript_segments.text`, mantenida por triggers.
- `ivf_centroids` / `ivf_cells`: índice IVF aproximado para la búsqueda visual cuando `frames` supera 4.096 filas. Detalle en la sección Rendimiento.
- `meta`: pares clave-valor (`ivf_state`, umbrales ajustables).

Todo lo de un archivo se escribe en una sola transacción: no quedan filas a medias.

## Tests

```sh
meson test -C build
```

La suite cubre similitud coseno, capa de base de datos, extracción de frames, tokenizer WordPiece, un end-to-end semántico (video rojo vs azul rankeado por frase en español e inglés) y el índice IVF (`ivf`). `bench_index` es un harness de benchmark, no un test:

```sh
./build/bench_index index <dir>      # indexa un directorio y mide tiempos
./build/bench_index ivfbench <n>     # rebuild + queries ANN/exactos a escala
./build/bench_index searchbench <db> [query]  # latencias de búsqueda sobre una base real
```

## Estructura

```
src/indexer/    pipeline de indexado, frames, transcripción, base de datos, previews
src/inference/  ONNX Runtime (visión CLIP, texto multilingüe) y whisper.cpp
src/search/     coseno, índice IVF, búsqueda por embedding y FTS5
src/ui/         ventana GTK 4, pestañas Búsqueda/Indexado
```

## Fuera de alcance

Integración con el shell del escritorio (search provider), indexado masivo de bibliotecas enteras, GPU, y cuantización de modelos.
