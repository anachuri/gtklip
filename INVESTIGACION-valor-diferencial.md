# Valor diferencial

Investigación, no un plan de implementación. Leída el 22 de diciembre de 2026. No repite [INVESTIGACION-ffmpeg.md](INVESTIGACION-ffmpeg.md): transcripción, cortes de escena, metadata de ffprobe, clips de preview y OCR ya están ahí. Whisper, los cortes y la metadata ya están en la app. Los clips y el OCR no.

Las páginas que se leyeron, y nada más que esas:

- [VideoSeek](https://github.com/6v17/VideoSeek), release 1.0.95, y [la arquitectura](https://github.com/6v17/VideoSeek/blob/master/docs/architecture.md). Windows, PySide6, ONNX, Lance, FFmpeg. Texto, imagen de referencia, OCR de subtítulos quemados, varias bibliotecas, preview, exportar MP4 y timelines de edición, API local y MCP. El resumen de un video es una página aparte y opcional. Whisper de diálogos figura como no publicado.
- [Cinestar](https://cinestar.sourceforge.io/) y [la nota de diseño](https://ikouchiha47.github.io/2025/10/02/media-search.html). Docker, BGE, Moondream, Whisper y Llama. Transcribe, embebe frames, captiona y reconstruye la escena. La búsqueda mezcla modalidades y pondera el puntaje según el tipo de consulta.
- [clipdex 0.2.0](https://github.com/Obrais-cloud/clipdex). CLI. Keyframes, un modelo de visión por Ollama, SQLite. Primero palabras, y si no hay hits pide al modelo que reordene. El reindexado usa un hash parcial del archivo.
- [rclip](https://github.com/yurijmikhalevich/rclip). Terminal, solo imágenes, OpenCLIP. No indexa video.
- [Omoide](https://github.com/EinAeffchen/Omoide). Escritorio Linux con GTK 3 y WebKitGTK, no GTK 4. OpenCLIP sobre fotos y escenas de video, personas y tags. El orden cronológico que documenta es el de la biblioteca de medios, con `--since` / `--until` en otras herramientas, no una lista única de hits de audio y de imagen.
- [video-grep](https://github.com/madhusoodhans/video-grep). Terminal. EmbeddingGemma sobre tramos de 6 segundos. Filtro por fecha de modificación del archivo (`--after`, `--before`).
- [vgrep](https://github.com/dadwritestech/video-grep). Whisper, OCR y captions en un FTS5. Junta hits a menos de 5 segundos y marca la señal (`[speech]`, `[ocr+speech]`, `[scene]`).
- [VidXP](https://github.com/grayhatdevelopers/vidxp/blob/main/README.md). Comandos separados: `search speech`, `search scene`, `search action`, `search sound`.
- [immich-moments](https://github.com/Booyaka101/immich-moments). Escenas CLIP del servidor Immich, caras ya nombradas, Whisper. Una caja. El hit muestra el puntaje, el segundo y, si hubo habla, la frase. Depende de Immich.
- [distributed-video-search](https://github.com/tanay13/distributed-video-search). CLIP y Whisper por segmento, puntajes fusionados (0.8 visual, 0.2 habla). Si la consulta trae varios hechos, un reranker exige que ocurran en orden en el mismo video.

No se pudo abrir cada repositorio línea por línea. Lo que sigue sale de esas páginas. Si una función existe y la página no la menciona, acá no aparece.

## 1. Qué tienen ellos y gtklip no

| Función | Dónde está | Dificultad en este proyecto |
| --- | --- | --- |
| Buscar con una imagen de referencia, no solo con texto | VideoSeek, rclip, Omoide | Media. El modelo de visión ya embebe un JPEG. Falta la UI para elegir la imagen y comparar ese vector con los frames. |
| OCR de texto en pantalla | VideoSeek, vgrep, la nota de Cinestar | Alta, y ya está medida en INVESTIGACION-ffmpeg.md. No se reabre acá. |
| Exportar el tramo a un timeline de edición | VideoSeek | Alta para XML de Premiere o DaVinci. El corte a otro archivo, copiando streams con ffmpeg desde el click derecho, ya está en la app. El clip de preview sigue siendo el GIF del otro documento. |
| Caption de cada frame con un modelo de visión generativo | clipdex, Cinestar, vgrep | Alta. Es otro modelo, no el CLIP de 512 dimensiones que ya corre. |
| Varias bibliotecas, presets y una ventana de tiempo absoluta repetida en cada video | VideoSeek | Media. Hoy el índice es una sola base y la búsqueda no filtra por hora del archivo. |
| Caras y personas ya etiquetadas | Omoide, immich-moments | Alta. Hace falta un detector y una galería de identidades. No hay nada de eso en el código. |
| Hechos que tienen que ocurrir en orden dentro del mismo video | distributed-video-search | Alta. Hay que partir la consulta en eventos y recorrer candidatos con un orden temporal. |
| API local o MCP para que otro programa busque | VideoSeek | Media. El núcleo de búsqueda ya está en C. Falta el proceso que escucha. |
| GPU | VideoSeek con DirectML | Alta en este árbol. ONNX Runtime está enlazado en CPU. |

El reindexado si el archivo no cambió ya está: tamaño y fecha, no un hash del contenido. clipdex hashea un trozo del archivo. No es la misma prueba. Un archivo reemplazado con el mismo tamaño y la misma fecha no se reharía.

GNOME Shell y Nautilus ya figuran como fuera de alcance en el README. No se rediseñan acá.

## 2. Un hueco que esas páginas no cubren

Una app GTK 4, sin Python ni Docker, que indexe el archivo donde está: un video o un audio de horas solo. Una caja. Primero las frases de Whisper, con su propio cupo. Después los frames por coseno, con el cupo que sobra. Los dos puntajes no se suman.

Eso no está en las páginas de arriba.

- VideoSeek busca texto e imagen de referencia en la biblioteca de video, y el OCR va en otra pestaña. El README no dice que un mp3 suelto entre al mismo índice, ni que el rango de la frase y el coseno del frame se listen sin mezclarse.
- Cinestar y distributed-video-search juntan habla y imagen en un puntaje.
- VidXP separa habla y escena en comandos distintos, no en una sola lista con dos tramos.
- vgrep mete habla, OCR y escena en un solo FTS y fusiona los hits cercanos.
- immich-moments muestra la frase al lado del hit de escena, pero el orden lo decide un puntaje y el programa vive dentro de Immich.
- rclip no tiene audio. clipdex no describe un audio sin imagen. Omoide es GTK 3 con WebKit, no esta ventana. video-grep filtra por fecha del archivo y no transcribe.

La búsqueda fue “local video search said while scene”, “VideoSeek Cinestar clipdex transcript and image”, y “chronological GTK Linux”. No apareció una página que describa esa caja única, con audio suelto y con los dos rankings separados.

El costo de hacerlo en este código es bajo en lo que ya existe: la caja, FTS5 y CLIP ya están, y el audio suelto también. Lo que no está es mostrar, en cada hit de texto, que la frase y el frame cercano no se usaron para fabricar un solo número. Eso ya es el comportamiento actual. El hueco de producto es decirlo y sostenerlo, no agregarlo.
