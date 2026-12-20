# gtclip

App de escritorio para indexar una carpeta de videos locales y buscar escenas con una descripción en texto. Extrae un frame cada 2 segundos, lo convierte en un embedding CLIP (ViT-B/32) y, al buscar, compara esa frase contra todos los frames guardados. La frase puede estar en español u otros idiomas: el encoder de texto es multilingüe y vive en el mismo espacio de 512 dimensiones que la visión.

La interfaz es GTK 4. La inferencia corre con ONNX Runtime en C. No se entrena nada.

## Dependencias

En Debian o Ubuntu:

```sh
sudo apt install build-essential meson pkg-config libgtk-4-dev libgdk-pixbuf-2.0-dev libsqlite3-0 ffmpeg curl
```

`libsqlite3-dev` es opcional. Si `pkg-config sqlite3` no está, el build usa `libsqlite3.so.0` del sistema y el encabezado mínimo de `third_party/sqlite/`.

ONNX Runtime no viene en Debian 12. El script de abajo baja el paquete oficial de Linux x64.

Hace falta un reproductor para abrir el resultado en el timestamp. Se prueba `mpv`, después `vlc`, y si ninguno está, `xdg-open` (abre el archivo desde el principio).

## Modelos

La visión es CLIP ViT-B/32 de [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32). El ONNX ya incluye la proyección: la salida `image_embeds` son 512 floats.

El texto es [sentence-transformers/clip-ViT-B-32-multilingual-v1](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1), un DistilBERT alineado a ese mismo espacio. El ONNX publicado es solo el transformer (`last_hidden_state`, 768). El programa hace mean pooling y multiplica por la matriz `2_Dense` (512×768, sin bias). Por eso un índice ya creado con esta visión sigue sirviendo: no hay que reindexar.

| Archivo local | Origen |
| --- | --- |
| `models/clip-vision.onnx` | https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model.onnx |
| `models/mclip-text.onnx` | https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/resolve/main/onnx/model.onnx |
| `models/mclip-vocab.txt` | https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/resolve/main/vocab.txt |
| `models/ggml-base.bin` | https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin |
| `models/mclip-dense.safetensors` | https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/resolve/main/2_Dense/model.safetensors |
| `models/vocab.json` | https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/vocab.json |
| `models/merges.txt` | https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/merges.txt |

`mclip-dense.bin` lo genera el script a partir del safetensors: son los floats de `linear.weight` en el orden de PyTorch. `vocab.json` y `merges.txt` solo los usa el test del BPE de CLIP; la búsqueda no los carga.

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
./build/gtclip
```

Para indexar más rápido:

```sh
meson setup build --buildtype=release
meson compile -C build
```

Los modelos se buscan en este orden: `$GTCLIP_MODEL_DIR`, `./models`, y `../models` respecto del ejecutable (sirve cuando se corre `./build/gtclip`).

La base queda en `$XDG_DATA_HOME/gtclip/index.sqlite` (normalmente `~/.local/share/gtclip/`). Los JPEG de los frames van a `$XDG_CACHE_HOME/gtclip/frames/`. Se pueden pisar con `GTCLIP_DB` y `GTCLIP_CACHE`.

## Uso

1. **Elegir carpeta.** Se recorre la carpeta y sus subcarpetas, sin seguir enlaces simbólicos ni directorios ocultos. Entran `.mp4`, `.mkv` y `.webm`.
2. La app reemplaza el índice anterior. Un video que `ffmpeg` no puede leer se saltea y el resto sigue.
3. Cuando el índice tiene escenas, el campo de búsqueda se habilita. La búsqueda corre 700 ms después de la última tecla, o al apretar Enter. El campo sigue editable mientras busca. Si el índice todavía no tiene audio, **Transcribir audio** corre Whisper sobre los videos ya indexados, sin volver a calcular las imágenes.
4. Una búsqueda devuelve primero los fragmentos donde se dijeron esas palabras y después las escenas parecidas por imagen. El click abre el video en ese timestamp.

Está pensado para una carpeta chica, del orden de 5 a 20 videos de unos minutos. En CPU, ViT-B/32 tarda una fracción de segundo por frame.

## Tests

```sh
meson test -C build
```

`cosine`, `db` y `frames` no necesitan los modelos. `tokenizer` compara los ids de `"a photo of a cat"` contra el BPE de CLIP. `mclip` comprueba el WordPiece de DistilBERT (`playa`, `hola`, `niño`). `semantic` arma un video rojo y uno azul, los indexa y comprueba que la frase en inglés y en español rankea el color correcto.

## Decisiones del MVP

- **GTK 4.8** no tiene `GtkFileDialog` (llegó en 4.10). La carpeta se elige con `GtkFileChooserNative`.
- El tema claro u oscuro sale de la preferencia del sistema (`org.freedesktop.appearance` `color-scheme`). Si el portal no está, se lee `org.gnome.desktop.interface` `color-scheme`. Sin preferencia, un tema cuyo nombre termina en `-dark` deja la ventana oscura.
- La grilla es un `GtkFlowBox` de botones. Un click alcanza para abrir el video; `GtkGridView` pedía un modelo de lista para el mismo resultado.
- El indexado y la búsqueda corren en un hilo. La ventana solo pinta estado y resultados.
- Los frames salen con `ffmpeg`: `fps=0.5`, escala para cubrir 224×224 y recorte central. Es el preproceso de CLIP (lado corto 224 y center crop), no un letterbox.
- El texto se tokeniza con WordPiece de BERT, en C, leyendo `mclip-vocab.txt`. No hay otra librería. Respeta mayúsculas y acentos (`do_lower_case` está en falso). La secuencia es `[CLS] … [SEP]`, como máximo 128 tokens, y el padding no entra en el promedio.
- La consulta se manda tal cual. Este modelo se entrenó con texto plano, no con el prefijo inglés "a photo of".
- El BPE de CLIP sigue en el repo para el test `tokenizer`. La búsqueda no lo usa.
- Los embeddings se normalizan L2 antes de comparar. La similitud es el coseno.
- Elegir otra carpeta borra el índice y los thumbnails y empieza de cero. No hay indexado incremental.
- El audio lo transcribe whisper.cpp 1.6.2 con el modelo multilingüe `ggml-base.bin`. El idioma se detecta solo. La búsqueda de lo dicho es FTS5, no un embedding. Transcribir no recalcula los frames.

## Fuera de alcance

Search provider de GNOME Shell, Nautilus, Flatpak, un reproductor embebido, indexar miles de videos y cuantizar el modelo.
