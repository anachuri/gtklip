# Investigación: extensiones con ffmpeg para gtklip

Documento de decisión. No elige qué implementar. Los datos de esta máquina se midieron el 19 de diciembre de 2026 con ffmpeg y ffprobe 5.1.9 (Debian 12), SQLite 3.40.1 y un Ryzen 5 5600G de 12 hilos, sin GPU usada para inferencia. Donde el número sale de otro lado, está citado. Donde no se pudo medir acá, está dicho.

El índice actual no tiene tabla de videos. Solo `frames` (path, timestamp, embedding de 512 floats, thumbnail) y `meta`. El muestreo de hoy es un frame cada 2 segundos (`GTKLIP_FRAME_INTERVAL` 2.0, filtro `fps=0.5`).

## 1. Transcripción con whisper.cpp

Esfuerzo: alto. Dependencias nuevas: la librería whisper.cpp (C++ por dentro, API en C) y un modelo ggml. No obliga a rehacer los embeddings de visión: la transcripción es una tabla aparte.

### Audio que hay que pasarle

La API no recibe el video ni un WAV. `whisper_full()` pide PCM mono float32 a `WHISPER_SAMPLE_RATE` (16000 Hz). El comentario del header lo llama `pcmf32`.

ffmpeg ya está en el proyecto y puede sacarlo sin archivo intermedio:

```sh
ffmpeg -nostdin -vn -i VIDEO -ac 1 -ar 16000 -f f32le -acodec pcm_f32le -
```

El ejemplo del README de whisper.cpp es otro formato, el que acepta el binario `whisper-cli`:

```sh
ffmpeg -i input.mp3 -ar 16000 -ac 1 -c:a pcm_s16le output.wav
```

Ese WAV de 16 bits lo convierte a float el propio CLI. Si se llama la librería desde gtklip, el buffer tiene que ser float. Un WAV s16 también sirve si el programa lo escala a float dividiendo por 32768. No hace falta un decodificador de audio nuevo.

### Modelos y CPU sin GPU

Tamaños publicados en el README de modelos de [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp/blob/master/models/README.md), y memoria del [README principal](https://github.com/ggml-org/whisper.cpp/blob/master/README.md):

| Modelo | Disco | RAM que declara el proyecto |
| --- | --- | --- |
| tiny / tiny.en | 75 MiB | ~273 MB |
| base / base.en | 142 MiB | ~388 MB |
| small / small.en | 466 MiB | ~852 MB |

Los `.en` solo transcriben inglés. gtklip busca en español, así que el candidato es el multilingüe (`tiny`, `base` o `small`), no `tiny.en`. Hay cuantizados más chicos en el mismo índice (`tiny-q5_1` 31 MiB, `base-q5_1` 57 MiB). No los corrí.

No medí velocidad en este Ryzen 5 5600G. No instalé whisper.cpp. Lo que sí está publicado, en otras máquinas y solo como referencia:

- CPU viejo de 24 hilos (Xeon E5-2697 v2), whisper.cpp `ca19af24`, 19 de noviembre de 2026: un audio en inglés de 161 s tardó 7,44 s con tiny (unas 22 veces más rápido que el tiempo real) y 28,06 s con small (unas 6 veces). Fuente: [measuredllm.com/models/whisper](https://measuredllm.com/models/whisper/).
- Apple M3, whisper.cpp 1.9.2, Metal apagado, 4 hilos, audio sintético en inglés de 256 s: 21 s tiny.en, 40 s base.en, 95 s small.en. Con Metal los tiempos bajan mucho. Fuente: [cstsolution.com](https://cstsolution.com/blog/whisper-model-size/).

Esas corridas no son esta notebook ni audio en español con ruido de un video. Alcanza para decir que tiny y base caben en RAM y que, en CPUs de escritorio ya medidas, un video de unos minutos no se va a la hora. El número de segundos por minuto en el 5600G hay que medirlo antes de prometerlo. tiny es el más chico razonable para probar; base es el siguiente si la transcripción en español sale pobre. small entra en memoria (~1 GB) pero el costo de indexar sube.

### Cómo se llama desde C

No hace falta un wrapper C++ propio. `include/whisper.h` es una API C: envuelve el bloque en `extern "C"`, incluye `<stdbool.h>` y el ejemplo de uso del propio header es `whisper_init_from_file_with_params`, `whisper_full`, `whisper_full_n_segments`, `whisper_full_get_segment_text`, `whisper_free`.

La implementación y los ejemplos (`cli.cpp`, la carga de audio con `std::vector`) son C++. Un `.c` de gtklip puede incluir el header y llamar esas funciones. El link tiene que arrastrar libwhisper, ggml y libstdc++. El header también incluye `ggml.h`. Un mismo `whisper_context` no se usa desde dos hilos a la vez; el header lo dice. Encaja con el hilo de indexado que ya existe, con la búsqueda en otro momento.

Flujo posible, sin escribirlo todavía: ffmpeg vuelca el PCM, se carga el modelo una vez por indexado, `whisper_full` sobre todo el audio del video, y se leen los segmentos. `whisper_full_parallel` parte el audio en bloques; el propio header advierte que la precisión puede empeorar en los bordes de cada bloque.

### Timestamps

Sí, por segmento, y vienen en la API, no solo en el texto impreso.

- `whisper_full_get_segment_t0` y `whisper_full_get_segment_t1` devuelven el inicio y el fin en **centésimas de segundo**, no en milisegundos. Lo confirmó un maintainer en el [issue 3370](https://github.com/ggml-org/whisper.cpp/issues/3370): es a propósito. Para pasar a segundos se divide por 100. `to_timestamp()` del ejemplo hace `t * 10` para obtener milisegundos y arma `HH:MM:SS.mmm`.
- El texto del segmento es `whisper_full_get_segment_text`.
- El CLI, con timestamps activos, imprime una línea por segmento: `[HH:MM:SS.mmm --> HH:MM:SS.mmm]  texto`.
- `no_timestamps` en `whisper_full_params` los apaga. El default de la herramienta los genera.
- Hay timestamps por token, marcados como experimentales (`token_timestamps`, y en el CLI `-ml 1`). Para alinear una frase con el video alcanzan los de segmento.

Un segmento puede ser unas palabras, una oración o un párrafo. El largo no es fijo.

### Dónde guardarlo

No hay tabla de videos. Conviene no meter el texto dentro de `frames`. Propuesta:

```sql
CREATE TABLE transcript_segments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path    TEXT NOT NULL,
    t0_seconds    REAL NOT NULL,
    t1_seconds    REAL NOT NULL,
    text          TEXT NOT NULL
);
```

SQLite 3.40.1 de esta máquina tiene FTS5: `CREATE VIRTUAL TABLE ... USING fts5` funcionó en memoria. Un índice de texto, con la tabla de arriba como contenido externo:

```sql
CREATE VIRTUAL TABLE transcript_fts USING fts5(
    text,
    content='transcript_segments',
    content_rowid='id',
    tokenize='unicode61'
);
```

`unicode61` parte por unicode. No es un stemmer de español. Una búsqueda de "hablando" no encuentra "hablar" salvo que el texto traiga esa forma.

### Cómo buscar: texto literal o embedding

Las dos sirven para cosas distintas. Se pueden dejar las dos; no hace falta elegir para siempre.

La coincidencia literal (substring o FTS5) encuentra lo que se dijo, con esas palabras. Es barata, no carga otro modelo y el resultado tiene un timestamp para abrir el video. Falla cuando la consulta es una paráfrasis. FTS5 es la opción mejor de las dos literales: el substring recorre toda la tabla.

El embedding de texto, con el mismo encoder multilingüe que ya usa la búsqueda, mete el segmento en el espacio de 512 dimensiones. Una frase dicha puede rankear junto a los frames aunque no comparta palabras. El costo por segmento es una pasada de texto, mucho más chica que ViT. El límite es de CLIP, no del tokenizador: el modelo alinea descripciones de imágenes, no transcripciones. Una frase hablada corta puede quedar lejos de lo que el usuario escribe. Guardaría el embedding en otra columna o en otra tabla, para poder borrar los vectores sin retranscribir si el encoder de texto cambia.

Para "que diga esta frase", FTS5. Para "una escena sobre esto", el embedding, mezclado con los frames que ya existen. Un hit de audio y un hit de frame no son el mismo objeto: el de audio no tiene thumbnail hasta que se saque un frame en `t0_seconds`.

### Tamaño de lo nuevo

El peso grande es el modelo: 75 MiB (tiny), 142 MiB (base) o 466 MiB (small), más la RAM de la tabla de arriba. El tamaño del `.so` o del `.a` de whisper.cpp en esta máquina no lo medí. Frente al modelo, la librería no es lo que mueve el disco.

## 2. Frames por cambio de escena

Esfuerzo: medio. No agrega dependencias. Sí obliga a reindexar: cambian los timestamps y los embeddings guardados dejan de ser el muestreo del programa.

En este ffmpeg 5.1.9 están los dos filtros. No miden lo mismo.

`select` mira una variable `scene` entre 0 y 1. La documentación de ffmpeg dice que comparar contra 0.3–0.5 es un punto de partida sano. Para quedarse solo con esos frames:

```sh
ffmpeg -i VIDEO -vf "select='gt(scene,0.4)'" -fps_mode vfr frame_%06d.jpg
```

En 5.1 hace falta `-fps_mode vfr` (o el `-vsync vfr` viejo). Si no, el muxer puede repetir frames para mantener un fps constante.

`scdet` usa una escala de 0 a 100. El default es 10. La documentación dice que un buen rango es 8–14. Con `sc_pass=1` deja pasar solo los frames que superan el umbral:

```sh
ffmpeg -i VIDEO -vf "scdet=threshold=10:sc_pass=1" -fps_mode vfr frame_%06d.jpg
```

Cada frame lleva metadata `lavfi.scd.score` y, si pasó el umbral, `lavfi.scd.time`. Un 0.4 de `select` no es un 40 de `scdet`. Hay que calibrarlos por separado.

### Qué pasó en un video de prueba

Generé en `/tmp` un mp4 de 60 s, 640×360, 30 fps, sin audio: 15 s de color rojo, 8 s de azul, 12 s de `testsrc2` (movimiento), 15 s de verde y 10 s de `testsrc`. Los cortes duros caen en 15, 23, 35 y 50 s. Hay tramos quietos largos y tramos con movimiento continuo.

| Muestreo | Frames |
| --- | --- |
| `fps=1` (1 por segundo) | 60 |
| `fps=0.5` (lo que hace gtklip hoy) | 30 |
| `select` con umbral 0.4, 0.3, 0.2 y 0.1 | 4 en los cuatro |
| `scdet` umbral 10 con `sc_pass=1` | 4 |

Los 4 son exactamente los cortes: 15, 23, 35 y 50 s. Ni el movimiento de `testsrc2` ni los 15 s de un plano quieto produjeron un frame extra, ni bajando `select` hasta 0.1. En este clip el cambio de escena y el muestreo fijo no se parecen: uno se queda con los cortes y el otro cubre el tiempo.

Es un video sintético, de cortes duros y patrones de prueba. En un plano con alguien caminando, o en un fundido, el conteo va a ser otro. Los fundidos son el caso débil conocido de los dos filtros: el cambio está repartido en muchos frames y ninguno pasa el umbral. No lo medí en material real.

### Reemplazar o combinar

Reemplazar el `fps=0.5` por solo cortes pierde los planos largos y quietos. En la prueba, 15 segundos de un color quedan en un único frame, el del corte. Combinarlos cubre las dos cosas: un frame en cada corte y, si pasó más de N segundos desde el último frame guardado, uno igual. N puede seguir siendo 2, que es el intervalo actual. El índice crece respecto de solo-cortes y, en un video con muchos cortes, también respecto del muestreo fijo. Cuánto, en videos reales, no está medido.

## 3. Metadata con ffprobe

Esfuerzo: bajo. ffprobe ya viene con el ffmpeg del sistema. No toca los embeddings.

Este comando devuelve duración, códec, resolución y, si el contenedor la tiene, la fecha:

```sh
ffprobe -v quiet -print_format json -show_format -show_streams VIDEO
```

En el mp4 de prueba el JSON trajo `format.duration` = 60, `streams[0].codec_name` = h264, `width` 640, `height` 360. `format.tags` tenía marca y encoder, y **no** tenía `creation_time`. Esa fecha solo aparece cuando el archivo la guardó. Hay que tratarla como opcional.

json-glib no está instalado en esta máquina (`pkg-config json-glib-1.0` no lo encuentra). GTK no lo deja disponible solo por depender de gtk4. Parsear el JSON suma esa librería, o un lector chico de JSON. La misma información sale en líneas `clave=valor`, sin librería nueva:

```sh
ffprobe -v error -of default=noprint_wrappers=1 \
  -show_entries format=duration:format_tags=creation_time:stream=codec_type,codec_name,width,height \
  VIDEO
```

No existe una tabla de videos donde agregar columnas. `frames.file_path` es la única referencia. Una tabla nueva evita repetir la metadata en cada frame:

```sql
CREATE TABLE videos (
    file_path        TEXT PRIMARY KEY,
    duration_seconds  REAL,
    width             INTEGER,
    height            INTEGER,
    video_codec       TEXT,
    creation_time     TEXT
);
```

`creation_time` queda NULL cuando ffprobe no la trae. El códec de audio no está en esta propuesta; el JSON sí lo trae en otro stream si hace falta después.

## 4. Clips de preview

Esfuerzo: medio. Generar el archivo no pide dependencias nuevas: este ffmpeg tiene libwebp, gif y libvpx. No reindexa. El clip se puede armar al abrir un resultado, a partir del timestamp que ya está en `frames`.

Para un recorte de 2,5 s empezando en el segundo 22 del video de prueba, ancho 320, 8 fps:

```sh
ffmpeg -ss 22 -t 2.5 -i VIDEO \
  -vf "fps=8,scale=320:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" \
  -loop 0 clip.gif

ffmpeg -ss 22 -t 2.5 -i VIDEO \
  -vf "fps=8,scale=320:-1:flags=lanczos" \
  -c:v libwebp -quality 70 -loop 0 clip.webp
```

| Archivo | Bytes |
| --- | --- |
| GIF con paleta | 115892 |
| WebP animado, calidad 70 | 40548 |
| WebM VP9, CRF 36, sin audio, mismos 2,5 s | 124026 |

En este único clip, con movimiento de patrón de prueba, el WebP pesó cerca de un tercio del GIF. No comparé la calidad a ojo ni con otra métrica. Un plano quieto va a achicar los tres. No tomaría el WebM de esta corrida como techo: el CRF 36 no es el mismo ajuste que la calidad 70 del WebP.

El formato liviano y la UI de GTK 4.8 no coinciden. Los headers de GTK 4.8 no tienen `gtk_image_new_from_animation`. `GtkVideo` está, pero en esta máquina `gtk_video_new_for_filename` responde «GTK could not find a media module»: no está instalado el paquete del backend GStreamer de GTK 4. El loader de GIF de gdk-pixbuf sí está, y también el de WebP (ese loader no se usó para animación).

Implementado el 22 de diciembre de 2026: al pasar el mouse sobre un resultado de video, ffmpeg corta 2,5 s desde ese timestamp a un GIF de 320 px y 8 fps, con paleta. La grilla avanza los cuadros con `GdkPixbufAnimation`. El click sigue abriendo mpv, vlc o `xdg-open`. Un audio no genera clip. El archivo queda en la caché y se borra junto con el resto cuando el video ya no está.

## 5. OCR con Tesseract

Esfuerzo: medio. Probable candidato a quedar afuera. No reindexa la visión si se corre sobre los JPEG que ya se guardan. Si el muestreo de frames cambia, el OCR cambia con él.

La API de C existe y es la oficial: [`include/tesseract/capi.h`](https://github.com/tesseract-ocr/tesseract/blob/main/include/tesseract/capi.h). El ciclo es `TessBaseAPICreate`, `TessBaseAPIInit3(handle, datapath, "eng")` (o `"spa"`), `TessBaseAPISetImage` / `SetImage2` con un `Pix` de Leptonica, `TessBaseAPIGetUTF8Text`, `TessDeleteText`, `TessBaseAPIDelete`. Desde C no hace falta envolver el C++. Suma Leptonica, que Tesseract ya usa, y un `traineddata` por idioma.

Tamaños publicados del archivo de inglés en el tag 4.1.0, según la página del blob en GitHub (no los bajé):

| Conjunto | `eng.traineddata` |
| --- | --- |
| [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast/blob/4.1.0/eng.traineddata) | 5478066 bytes |
| [tessdata_best](https://github.com/tesseract-ocr/tessdata_best/blob/4.1.0/eng.traineddata) | 25823179 bytes |

Español es otro archivo del mismo orden. No confirmé el byte size de `spa.traineddata`.

La precisión sobre video es peor que sobre un documento escaneado, y hay mediciones:

- Tesseract está pensado para texto impreso y escaneado, en general a 300 dpi, tinta oscura sobre fondo claro. La [guía de calidad](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html) recomienda reescalar cuando la imagen está por debajo de eso, y avisa que un fondo irregular o invertido (Tesseract 4.x quiere texto oscuro sobre claro) baja el resultado.
- En *A Study on the Accuracy of OCR Engines for Source Code Transcription from Programming Screencasts* (MSR 2020), sobre frames de screencasts de código, Tesseract quedó en una accuracy de 57 % por distancia de Levenshtein normalizada. Sobre screenshots, 60 %. Google Drive API, en el mismo estudio, 95 % y 94 %. Los frames de video salieron peor que las capturas quietas. [PDF](https://dl.acm.org/doi/pdf/10.1145/3379597.3387468).
- stb-tester, midiendo texto de interfaz en pantalla y no un paper, describe el desajuste: fuente con antialias, color sobre color, compresión. En su corpus, escalar 3× bajó el error de 8,33 % a 1,24 %. Es otra colección, no frames de gtklip. [Nota](https://stb-tester.com/blog/2014/04/14/improving-ocr-accuracy).
- Un paper de 2024 sobre código en videos de programación dice que Tesseract cae cuando baja la resolución, con el peor tramo en 360p, y que otros motores aguantan mejor el ruido. No copié las cifras de sus tablas. [MDPI](https://www.mdpi.com/2227-7390/12/7/1036).

No corrí Tesseract sobre un frame de este proyecto. Para slides nítidas a 1080p, con texto oscuro y grande, puede alcanzar para una búsqueda literal. Para código chico, subtítulos comprimidos o texto sobre una imagen, el estudio de screencasts es la evidencia de que va a equivocar una fracción grande de los caracteres. Eso ensucia un FTS: una búsqueda de una palabra que el OCR partió no da hit.

## Comparación

Impacto es el efecto sobre lo que se puede encontrar. Esfuerzo es el trabajo de meterlo en el programa actual, no el de entrenar nada.

| Opción | Impacto | Esfuerzo | Dependencias nuevas | ¿Reindexa la visión? |
| --- | --- | --- | --- | --- |
| Transcripción whisper.cpp | Alto: aparece lo que se dice, con timestamp | Alto | Librería C++ con API C, más un ggml de 75, 142 o 466 MiB | No |
| Cortes de escena | Alto en videos con planos largos o muchos cortes; en la prueba sintética el corte solo dejó 4 frames de 60 s | Medio | Ninguna | Sí |
| Metadata ffprobe | Medio: duración, tamaño y códec, no mejora la búsqueda | Bajo | Ninguna si se parsea la salida `clave=valor`. json-glib no está instalado | No |
| Clip de preview | Medio-bajo: se ve el momento sin abrir el reproductor | Medio | Ninguna para generarlo. En esta GTK 4.8 el reproductor es `GtkVideo`, no un GIF | No |
| OCR Tesseract | Bajo para el uso típico, y con error medido en frames de video | Medio | Tesseract, Leptonica y un traineddata de unos 5 MB (fast) o 25 MB (best) por idioma | No, si usa los frames ya guardados |
