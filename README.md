# gtklip

App de escritorio para indexar videos y audios locales y buscar escenas. De cada video guarda el primer frame, uno en cada corte de escena y otro si pasaron 2 segundos desde el último. Cada uno se convierte en un embedding CLIP (ViT-B/32). Una búsqueda por frase o por una imagen de referencia compara ese embedding contra los frames guardados. La frase puede estar en español u otros idiomas: el encoder de texto es multilingüe y vive en el mismo espacio de 512 dimensiones que la visión. El audio, de un video o de una grabación, se transcribe con Whisper y se busca por las palabras dichas.

La interfaz es GTK 4. La inferencia corre con ONNX Runtime en C. No se entrena nada.

## Dependencias

En Debian o Ubuntu:

```sh
sudo apt install build-essential meson pkg-config libgtk-4-dev libgdk-pixbuf-2.0-dev libsqlite3-0 ffmpeg curl
```

`libsqlite3-dev` es opcional. Si `pkg-config sqlite3` no está, el build usa `libsqlite3.so.0` del sistema y el encabezado mínimo de `third_party/sqlite/`.

ONNX Runtime no viene en Debian 12. El script de abajo baja el paquete oficial de Linux x64.

Hace falta un reproductor para abrir el resultado en el timestamp. Se prueba `mpv`, después `vlc`, y si ninguno está, `xdg-open` (abre el archivo desde el principio).

## Requisitos

No salen de la notación O. Buscar por frames o por imagen es una pasada de red y después un coseno por cada frame guardado: O(N) con vectores de 512 floats. Con 5 a 20 videos, N queda en cientos o unos pocos miles y ese recorrido son milisegundos. El procesador lo fija el costo de una pasada, que esa notación no dice. La RAM la fija qué modelo está cargado, no cuántos frames hay.

ONNX Runtime y Whisper usan todos los hilos lógicos. Más núcleos bajan el tiempo. No bajan la memoria.

| Uso | Qué entra en memoria | Después |
| --- | --- | --- |
| Buscar por una frase | `mclip-text.onnx`, 515 MB en disco | se queda el resto de la sesión |
| Buscar por una imagen, o indexar frames | `clip-vision.onnx`, 336 MB en disco | se queda el resto de la sesión |
| Buscar lo que se dijo | la tabla FTS, sin red | — |
| Transcribir | `ggml-base.bin`, 142 MB en disco, más un tramo de 10 minutos (~38 MB) | se cierra al terminar ese trabajo |
| Frames y texto en el mismo trabajo | la visión sigue cargada y encima entra Whisper | es el pico |

El archivo es un piso. La sesión de ONNX Runtime pesa más y en esta máquina no se midió el RSS. En disco, `models/` ocupa cerca de 1,0 GB.

**Mínimo:** 2 núcleos x86-64, 4 GB de RAM y unos 2 GB libres en disco. Alcanza para buscar o para indexar de a un modelo si el escritorio está liviano. En 2 núcleos un frame deja de ser una fracción de segundo. No está medido en un Celeron. El binario es el ONNX Runtime 1.32 oficial de Linux x64: un CPU anterior al conjunto de instrucciones de ese paquete puede fallar al armar la sesión.

**Recomendado:** 4 núcleos o más y 8 GB de RAM. Ahí el trabajo de frames y texto no compite con el escritorio, porque la visión no se descarga antes de Whisper. En el Ryzen 5 5600G de desarrollo (6 núcleos, 12 hilos, 14 GB), el test `semantic` indexó dos videos de 4 segundos, 8 frames en total, cargó el modelo y ordenó las consultas en unos 4 segundos. No hay una medición aislada por frame.

No usa GPU.

## Modelos

La visión es CLIP ViT-B/32 de [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32). El ONNX ya incluye la proyección: la salida `image_embeds` son 512 floats.

El texto es [sentence-transformers/clip-ViT-B-32-multilingual-v1](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1), un DistilBERT alineado a ese mismo espacio. El ONNX publicado es solo el transformer (`last_hidden_state`, 768). El programa hace mean pooling y multiplica por la matriz `2_Dense` (512×768, sin bias). Por eso un índice ya creado con esta visión sigue sirviendo: no hay que reindexar.

| Archivo local | Origen |
| --- | --- |
| `models/clip-vision.onnx` | https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model.onnx |
| `models/mclip-text.onnx` | https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/resolve/main/onnx/model.onnx |
| `models/mclip-vocab.txt` | https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/resolve/main/vocab.txt |
| `models/ggml-base.bin` | https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin |
| `models/mclip-dense.bin` | extraído de https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/resolve/main/2_Dense/model.safetensors |

`mclip-dense.bin` lo genera el script a partir del safetensors temporal: son los floats de `linear.weight` en el orden de PyTorch.

ONNX Runtime 1.32.0:

https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz

```sh
./scripts/fetch-deps.sh
```

El script no vuelve a bajar un archivo si el tamaño coincide con el publicado. Los `.onnx` pesan cerca de 900 MB y no se versionan.

## Compilar y correr

```sh
meson setup build
meson compile -C build
./build/gtklip
```

Para indexar más rápido:

```sh
meson setup build --buildtype=release
meson compile -C build
```

Los modelos se buscan en este orden: `$GTKLIP_MODEL_DIR`, `./models`, la carpeta de datos del usuario (`~/.local/share/gtklip/models` en Linux, `%LOCALAPPDATA%\gtklip\models` en Windows), y `../models` respecto del ejecutable (sirve cuando se corre `./build/gtklip`). Si no están en ninguna de esas rutas, la primera ejecución ofrece descargarlos sola con verificación SHA-256.

## Compilar en Windows

El mismo repo compila en Windows con MSYS2 (entorno UCRT64):

```sh
pacman -S mingw-w64-ucrt-x86_64-toolchain mingw-w64-ucrt-x86_64-meson \
  mingw-w64-ucrt-x86_64-gtk4 mingw-w64-ucrt-x86_64-libsoup3 \
  mingw-w64-ucrt-x86_64-sqlite3 mingw-w64-ucrt-x86_64-ffmpeg \
  mingw-w64-ucrt-x86_64-ntldd mingw-w64-ucrt-x86_64-curl
./scripts/fetch-deps.sh   # detecta MSYS2 y baja el ONNX Runtime de Windows
meson setup build --buildtype=release
meson compile -C build
```

`scripts/package-windows.sh` arma `dist/windows/gtklip` con `gtklip.exe`, sus DLL y `ffmpeg.exe`/`ffprobe.exe` al lado del ejecutable (GLib los busca ahí automáticamente). `packaging/windows/gtklip.iss` genera el instalador con Inno Setup, y `.github/workflows/windows.yml` compila todo esto en CI en cada push.

La base queda en `$XDG_DATA_HOME/gtklip/index.sqlite` (normalmente `~/.local/share/gtklip/`). Los JPEG de los frames van a `$XDG_CACHE_HOME/gtklip/frames/`. Se pueden pisar con `GTKLIP_DB` y `GTKLIP_CACHE`.

## Uso

1. **Seleccionar archivos**, debajo del título. El selector acepta varios archivos: videos `.mp4`, `.mkv`, `.webm` y audios `.mp3`, `.wav`, `.flac`, `.ogg`, `.opus`, `.m4a`, `.aac`, `.wma`. El botón no está en la barra de título, así los controles de la ventana quedan libres en Windows.
2. Al cerrar el selector se elige **Solo frames**, **Solo texto** o **Frames y texto**. El diálogo dice cuándo conviene cada una: frames para buscar por la imagen, texto para palabras dichas (incluso una grabación de horas) y las dos cuando importan la escena y lo que se escucha. Un audio no tiene frames: si se pide solo frames, se avisa y no se indexa. Mientras ffmpeg extrae los JPEG o convierte el audio, y durante el primer tramo de Whisper, la barra pulsa: esos pasos no tienen un porcentaje. Al calcular cada embedding, o al terminar un tramo de 10 minutos, pasa a un avance concreto.
3. Frames y texto se guardan por separado. Elegir los dos corre primero la visión y después el audio de esa misma lista. El resto del índice queda. Si el archivo ya está guardado y no cambió su tamaño ni su fecha, no se vuelve a calcular. Si cambió, se rehace solo ese archivo.
4. Cuando el índice tiene escenas, el campo de búsqueda se habilita. La búsqueda corre 700 ms después de la última tecla, o al apretar Enter. El campo sigue editable mientras busca.
5. Al lado del campo hay tres modos. **Frames** busca escenas por una frase. **Texto** busca las palabras que se dijeron. **Imagen** abre un archivo (JPEG, PNG, WebP, GIF o BMP), lo embebe una vez con el mismo modelo de visión de los frames y ordena las escenas por coseno. Escribir en el campo vuelve a Frames. Pasar el mouse sobre un resultado de video muestra 2,5 segundos desde ese instante, en un GIF de 320 px. El click abre el archivo en ese timestamp. El click derecho corta desde ese instante: una duración en segundos o minutos, o hasta el final, y guarda otro archivo copiando los streams, sin recomprimir. Puede empezar un poco antes, en el keyframe anterior. Antes de armar esa lista, cada ruta de `files` se mira en disco. Si el archivo ya no está, se borran sus frames, su transcripción, esa fila y los JPEG de la caché. Un archivo que sigue ahí no se toca, y la lista sigue teniendo como máximo 48 resultados.

Está pensado para una selección chica, del orden de 5 a 20 videos de unos minutos, o para grabaciones largas transcritas de a un archivo. En el Ryzen de desarrollo, ViT-B/32 tarda una fracción de segundo por frame. Una hora de audio con el modelo `base` lleva unos minutos. El mínimo y lo recomendado están en [Requisitos](#requisitos).

## Base de datos

El archivo es `$XDG_DATA_HOME/gtklip/index.sqlite`. Un archivo se identifica por su ruta absoluta. La tabla `files` tiene una fila por video o audio indexado; frames y transcripción repiten esa ruta en cada fila. La fila de `files` se escribe en la misma transacción que los frames o que el texto, antes de esas filas. Visión y audio no comparten el corte de tiempo. Un frame no guarda el texto dicho en ese intervalo, y un fragmento de Whisper no apunta a una fila de `frames`.

**Solo frames** borra y vuelve a calcular las filas de `frames` de los archivos elegidos, salvo que `files` diga que ese archivo no cambió. **Solo texto** hace lo mismo con la transcripción. Una grabación larga se transcribe de a 10 minutos para no cargar todo el audio en memoria.

### `files`

Un archivo, de video o de audio. El audio no se copia: el mp3 o el wav sigue en la carpeta elegida, y aquí queda su ruta. La fila guarda lo que ffprobe puede leer y la identidad del archivo en disco. `size_bytes` y `mtime_seconds` son los que deciden si hace falta reindexar. La duración y el códec no alcanzan para eso: un archivo reemplazado puede durar lo mismo.

| Columna | Tipo | Contenido |
| --- | --- | --- |
| `file_path` | TEXT PK | Ruta absoluta |
| `duration_seconds` | REAL | Duración. NULL si ffprobe no la trae |
| `width`, `height` | INTEGER | Tamaño del video. NULL en un audio |
| `video_codec` | TEXT | Códec de video, por ejemplo `h264`. NULL en un audio |
| `creation_time` | TEXT | Fecha del contenedor, si la tiene |
| `size_bytes` | INTEGER | Tamaño del archivo |
| `mtime_seconds` | INTEGER | Fecha de modificación, en segundos |

La primera vez que un archivo se indexa, la fila de `files` queda en la misma transacción que sus frames o su texto. Si después el tamaño y la fecha siguen iguales, no se rehacen. Si alguno cambia, se vuelve a generar solo ese archivo.

### `frames`

Un frame de visión.

| Columna | Tipo | Contenido |
| --- | --- | --- |
| `id` | INTEGER PK | Autoincremental |
| `file_path` | TEXT | Ruta absoluta del archivo |
| `timestamp_seconds` | REAL | Segundo del frame. El primero es 0. Después hay uno en cada corte y, como máximo, cada 2 segundos |
| `embedding` | BLOB | 512 float32, ya normalizados L2 |
| `thumbnail_path` | TEXT | JPEG en `$XDG_CACHE_HOME/gtklip/frames/` |

Frames e Imagen leen las filas y ordenan por coseno. Con suficientes frames, primero consultan el índice IVF aproximado (ver `ivf_centroids`/`ivf_cells`); si el índice no aplica o falla, caen al scan exacto. Frames embebe la frase. Imagen embebe el archivo elegido.

### `meta`

Pares sueltos. La clave `folder` guarda una carpeta si alguna vez se indexó una completa. El selector de archivos la usa solo como directorio inicial. La ventana ya no ofrece ese indexado.

| Columna | Tipo | Contenido |
| --- | --- | --- |
| `key` | TEXT PK | Nombre |
| `value` | TEXT | Valor |

### `transcript_segments`

Un fragmento de lo que Whisper escuchó. El inicio y el fin los pone el modelo, no la grilla de 2 segundos. Puede durar un segundo o varios.

| Columna | Tipo | Contenido |
| --- | --- | --- |
| `id` | INTEGER PK | Autoincremental. Es el `rowid` de FTS5 |
| `file_path` | TEXT | Ruta absoluta del archivo |
| `t0_seconds` | REAL | Inicio del fragmento |
| `t1_seconds` | REAL | Fin del fragmento |
| `text` | TEXT | Lo dicho, sin el espacio inicial que deja Whisper |
| `thumbnail_path` | TEXT | JPEG del frame en `t0`, en `$XDG_CACHE_HOME/gtklip/transcripts/`. NULL si ffmpeg no pudo sacarlo |

Cada archivo se escribe en una transacción. Si falla, se hace rollback y no queda a medias.

### `transcript_state`

Marca de que ese archivo ya se intentó. **Solo texto** y **Frames y texto** procesan los archivos elegidos y, si ya tenían marca, la reemplazan.

| Columna | Tipo | Contenido |
| --- | --- | --- |
| `file_path` | TEXT PK | Ruta absoluta del archivo |
| `status` | TEXT | `ok` si hubo segmentos, `no-audio` si el PCM duró menos de medio segundo |

Un fallo de ffmpeg o de Whisper no escribe esta fila, así que ese archivo se reintenta la próxima vez.

### `transcript_fts`

Tabla virtual FTS5, contenido externo de `transcript_segments`. Indexa solo `text`, con el tokenizador `unicode61`. Dos triggers la mantienen:

- `transcript_ai`, después de un INSERT, copia `id` y `text`.
- `transcript_ad`, después de un DELETE, borra esa fila del índice.

La consulta parte la frase en palabras y envuelve cada una en comillas, para que el texto del usuario no entre como operador de FTS. El orden es `bm25` (más bajo es mejor). El modo Texto muestra solo estos resultados, con la cita y la etiqueta “audio”. Frames e Imagen no consultan esta tabla: comparan un embedding de 512 dimensiones contra los frames guardados. Frames embebe la frase con el modelo de texto. Imagen embebe el archivo elegido con el modelo de visión, con el mismo recorte al centro de 224×224 que usa ffmpeg al indexar. El modelo de texto y el de visión se quedan en memoria después de la primera vez que cada uno corre en esa sesión.

### `ivf_centroids` y `ivf_cells`

Índice aproximado para la búsqueda por frames (ANN). Cuando `frames` supera `ivf_min_frames` (4096 por defecto, ajustable en `meta`), la primera búsqueda arma el índice: k-means esférico sobre los embeddings guarda sus centroides en `ivf_centroids` y la celda de cada frame en `ivf_cells`. Cada consulta ordena los centroides por coseno, toma las `ivf_nprobe` celdas más cercanas (⅛ de los centroides, entre 4 y 32; también ajustable en `meta`) y compara la frase o imagen solo contra los frames de esas celdas. Los candidatos se reordenan por coseno exacto antes de mostrarse.

Cada INSERT o DELETE de `frames` marca `ivf_state='dirty'` en `meta`; la próxima búsqueda reconstruye el índice dentro de una transacción. Si la reconstrucción falla o el índice no está listo, la búsqueda cae al scan exacto de siempre. Por debajo del umbral no se usa: el scan completo ya es instantáneo y exacto.

## Tests

```sh
meson test -C build
```

`cosine`, `db` y `frames` no necesitan los modelos. `tokenizer` compara los ids de `"a photo of a cat"` contra el BPE de CLIP. `mclip` comprueba el WordPiece de DistilBERT (`playa`, `hola`, `niño`). `semantic` arma un video rojo y uno azul, los indexa y comprueba que la frase en inglés y en español rankea el color correcto.

## Decisiones del MVP

- **GTK 4.8** no tiene `GtkFileDialog` (llegó en 4.10). Los archivos se eligen con `GtkFileChooserNative`. El botón está en el contenido, no en la barra de título, para no pisar minimizar, maximizar y cerrar en Windows.
- El tema claro u oscuro sale de la preferencia del sistema (`org.freedesktop.appearance` `color-scheme`). Si el portal no está, se lee `org.gnome.desktop.interface` `color-scheme`. Sin preferencia, un tema cuyo nombre termina en `-dark` deja la ventana oscura.
- La grilla es un `GtkFlowBox` de botones. Un click alcanza para abrir el video; `GtkGridView` pedía un modelo de lista para el mismo resultado.
- El indexado y la búsqueda corren en un hilo. La ventana solo pinta estado y resultados.
- Los frames salen con `ffmpeg`: el primero, cada corte (`scene` mayor que 0.3) y uno nuevo si ya pasaron 2 segundos. La imagen se escala para cubrir 224×224 y se recorta al centro. Es el preproceso de CLIP (lado corto 224 y center crop), no un letterbox. Un video ya indexado conserva el muestreo viejo hasta que se vuelven a generar sus frames.
- El texto se tokeniza con WordPiece de BERT, en C, leyendo `mclip-vocab.txt`. No hay otra librería. Respeta mayúsculas y acentos (`do_lower_case` está en falso). La secuencia es `[CLS] … [SEP]`, como máximo 128 tokens, y el padding no entra en el promedio.
- La consulta se manda tal cual. Este modelo se entrenó con texto plano, no con el prefijo inglés "a photo of".
- El BPE de CLIP sigue en el repo para el test `tokenizer`. La búsqueda no lo usa.
- Los embeddings se normalizan L2 antes de comparar. La similitud es el coseno.
- La búsqueda por frames usa un índice IVF propio (k-means + celdas en SQLite) cuando el índice crece; por debajo del umbral o si el índice falta, el coseno es exacto. No hay dependencia externa: el ANN es código C en `src/search/ivf.c`.
- Cada selección agrega o reemplaza solo esos archivos. No hay un botón que borre el índice entero.
- El audio lo transcribe whisper.cpp 1.6.2 con el modelo multilingüe `ggml-base.bin`. El idioma se detecta solo. La búsqueda de lo dicho es FTS5, no un embedding. Transcribir no recalcula los frames.

## Fuera de alcance

Search provider de GNOME Shell, Nautilus, Flatpak, un reproductor embebido, indexar miles de videos y cuantizar el modelo.
