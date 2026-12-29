# Cambios

## Descarga de modelos completa en el primer arranque

La asistente de primer arranque ahora descarga también `ggml-base.bin` (Whisper, ~148 MB) junto a los modelos CLIP. Antes solo bajaba los de visión/texto, así que en instalaciones sin `./models` (Flatpak, `meson install`) la transcripción fallaba con "Faltan los archivos necesarios para transcribir audio". `gtklip_models_user_dir()` se movió a `paths.c` y la transcripción busca `ggml-base.bin` también en el directorio de datos del usuario cuando el directorio de modelos resuelve a otro lado.

## Log en archivo

Los mensajes de la aplicación (dominio `gtklip`, más warnings/errors de cualquier librería) se copian además a `<cache>/logs/gtklip.log` — en Linux `~/.cache/gtklip/logs/gtklip.log` y en Flatpak `~/.var/app/io.github.anachuri.gtklip/cache/gtklip/logs/gtklip.log`. stderr/journal siguen funcionando igual. Si el archivo supera 1 MB se rota a `gtklip.log.1`.

## Apertura en reproductor externo con timestamp

Al hacer clic en un resultado se prueba una lista ordenada de reproductores con argumentos de seek verificados: mpv (`--start`), vlc (`--start-time` + `--no-one-instance` para que el seek aplique aunque VLC ya esté abierto), celluloid (`--mpv-start`), haruna (`--start`), smplayer (`-start`) y mplayer (`-ss`). Si ninguno está, se usa `xdg-open` con el media fragment `#t=` en la URI. En Flatpak los reproductores del host no son visibles dentro del sandbox, así que se intentan vía `flatpak-spawn --host` cuando el usuario habilitó `--talk-name=org.freedesktop.Flatpak` (p. ej. con `flatpak override`); si no, cae al `xdg-open` con `#t=`.

## Pestaña Indexado

La ventana ahora tiene dos pestañas: **Búsqueda** (la interfaz de siempre) e **Indexado**, que lista cada archivo con su cantidad de escenas, el estado del texto (frases transcriptas, sin audio o pendiente) y la duración. El botón "Seleccionar archivos" vive en la pestaña Indexado, que es donde se alimenta el índice. El mensaje de estado ya no solo cuenta pendientes: avisa que hay que revisar la pestaña Indexado.

Cada fila abre un menú con clic derecho: reindexar solo frames, solo texto o todo (borra las filas de esa modalidad en la base y vuelve a correr el pipeline sobre ese archivo), revelar en el explorador de archivos (vía `org.freedesktop.FileManager1.ShowItems`, con `explorer /select` en Windows y fallback a abrir la carpeta) y quitar del índice (borra sus datos y su caché, igual que la poda de archivos faltantes).

## Rendimiento del indexado

Mediciones y cambios en `OPTIMIZACION-rendimiento.md`. En el corpus de 6 videos de 60 s (180 frames), el indexado pasó de 11,5 s a 7,9 s (−32%) y el user time de 100 s a 50 s:

- ONNX Runtime intra-op pasa de todos los núcleos a `MIN(núcleos, 4)`: el modelo batch=1 no escala más allá y 4 threads es ~12% más rápido por frame.
- La extracción de frames corre en un hilo productor mientras el hilo principal embebe e indexa (productor-consumidor sobre `GAsyncQueue`). ORT `Run()` sigue siendo single-threaded.
- Los frames se embeben en lotes de 8 (`clip_vision_embed_files`): un solo `Run` por lote, ~20% más rápido que de a uno, con embeddings idénticos. Si el modelo no aceptara batch, cae a inferencia individual.
- SQLite abre en `journal_mode=WAL` con `busy_timeout`.

`ORT_ENABLE_ALL` se probó y es peor (+75% tiempo, +210 MB): se mantiene `ORT_ENABLE_EXTENDED`. No se migró a libav (spawn ~1% del total), ni a tmpfs para los JPEG (~2%, ruido), ni a float16/INT8 (documentado en el informe).

## Búsqueda aproximada (IVF)

La búsqueda por frames ya no recorre siempre toda la tabla. Cuando `frames` supera 4096 filas (ajustable con la clave `ivf_min_frames` en `meta`), la primera búsqueda arma un índice IVF en la misma base:

- `ivf_centroids` guarda los centroides de un k-means esférico sobre los embeddings (semilla fija: mismo índice para los mismos datos).
- `ivf_cells` guarda la celda de cada frame.
- La consulta ordena los centroides por coseno, toma las `ivf_nprobe` celdas más cercanas (⅛ de los centroides, entre 4 y 32; ajustable con `ivf_nprobe`) y compara solo contra los frames de esas celdas. El orden final sigue siendo coseno exacto.

Cada INSERT o DELETE de `frames` marca `ivf_state='dirty'`. La reconstrucción ya no ocurre perezosamente dentro de la búsqueda (lo que hacía esperar ~4 s en la primera consulta tras indexar): ahora corre al terminar el indexado, en el hilo del worker con aviso de progreso, y en un hilo aparte tras "Quitar del índice". La búsqueda conserva el rebuild perezoso como respaldo si el índice quedó viejo por otra vía; si falla, cae al scan exacto anterior. Por debajo del umbral el comportamiento no cambia.

El test `ivf` (`meson test -C build --suite fast`) inserta 610 embeddings en 6 clusters, reconstruye el índice y comprueba que el top-10 ANN queda en el cluster de la consulta.

## Auditoría

Revisión del código C el 22 de diciembre de 2026. Lo que se arregló:

- `clip_vision_embed_file` (`src/inference/clip_vision.c`). Si `gdk_pixbuf_scale_simple` no puede armar la imagen de 224×224, el puntero queda nulo y el preproceso lo usaba igual. Ahora la función devuelve error.
- `run_primary` (`src/inference/ort_util.c`). El producto de las dimensiones de la salida de ONNX se multiplicaba sin tope y después se copiaba esa cantidad de floats. Si una dimensión viniera mal, el tamaño desbordaba. Ahora se corta antes de copiar.
- `db_exec_path` (`src/indexer/db.c`). `sqlite3_bind_text` no se revisaba. Si el bind fallaba, igual se ejecutaba el statement. Ahora se finaliza y se devuelve el error.
- `is_video_path` (`src/ui/window.c`). Al renombrar la columna `video_path` a `file_path`, el reemplazo también le cambió el nombre a esta función, que solo acepta `.mp4`, `.mkv` y `.webm`. Volvió a llamarse `is_video_path`. Un audio no entra al indexado de frames.

Lo que se revisó y ya estaba bien:

- Las consultas SQL usan `sqlite3_prepare_v2` y `sqlite3_bind_*`. La frase de FTS5 se parte en palabras y cada una va entre comillas; el texto armado entra como un parámetro, no pegado al SQL.
- El tokenizador BPE de CLIP trunca a 77 tokens (`GTKLIP_CONTEXT_LENGTH`): inicio, como máximo 75 del texto, y fin. El resto del buffer queda en cero.
- `ffmpeg` y `ffprobe` se lanzan con `g_spawn_sync`. La extracción de frames exige salida 0. Un video que ffmpeg no lee devuelve error y no sigue a CLIP. El thumbnail de un audio puede fallar; en ese caso el segmento se guarda sin JPEG.
- Los `OrtValue` de una inferencia se liberan en el camino de error de `run_primary`. La sesión se libera en `ort_model_free`.
- El indexado, la transcripción y la búsqueda corren en `g_thread_new`. La ventana se actualiza en el hilo de GTK con un timeout de 100 ms. No se tocan widgets desde el hilo de trabajo.

## Optimización

No se cambió el camino caliente. Estas tres cosas ya estaban:

- Un archivo ya indexado se saltea si `files.size_bytes` y `files.mtime_seconds` coinciden con el archivo en disco. Si cambió, se rehace solo ese archivo.
- `clip_vision_create` y `mclip_text_create` arman la `OrtSession` una vez. El puntero vive en el estado de la ventana y las inferencias siguientes lo reutilizan.
- Los embeddings de un archivo y los segmentos de una transcripción entran en un `BEGIN` / `COMMIT`. No hay un commit por frame.

Batch de frames: el archivo `models/clip-vision.onnx` contiene el símbolo `batch_size` (buscado el 22 de diciembre de 2026 en los bytes del modelo). El export declara un batch con nombre. La app sigue mandando la forma `[1, 3, 224, 224]`, un frame por `Run`. No se pasó a batch mayor que 1: no se ejecutó una inferencia con N>1 para comprobar que el grafo lo acepta, y el test semántico cubre el camino de a un frame.

Medición del camino actual, no de un cambio: `meson test -C build semantic --suite slow` tardó 4 segundos. Indexó dos videos de 4 segundos generados con ffmpeg (rojo y azul), 4 frames en total, cargó el modelo de texto y ordenó cuatro consultas. Rojo ganó a azul en las dos frases de rojo (0.305 contra 0.253 en inglés). No hay un “después” porque esta pasada no modificó ese camino.

## Tests

Criterion y CMocka no están en el sistema (`pkg-config` no los encuentra). No se bajó ninguno. Los tests siguen siendo programas C lanzados por `meson test`.

- `meson test -C build --suite fast` corre coseno, esquema de color, base y frames. No carga ONNX.
- `--suite models` corre el tokenizador BPE y el WordPiece de mclip. Necesita los archivos del modelo. Frases fijas: vacío, espacios, “a”, “A”, “hello”, “a photo of a cat”, “Hello, world!”, “cat.”, “a photo of a dog”, un texto de 80 veces “photo ” que tiene que cerrar en el token 77, y un byte inválido que tiene que fallar.
- `--suite slow` es `test_semantic`. Genera un video rojo y uno azul, indexa y comprueba el orden. El 22 de diciembre de 2026 pasó en 4 segundos. El timeout de Meson es 900. Si faltan el modelo o ffmpeg, el programa sale 77 y Meson lo cuenta como fallo, no como skip.
