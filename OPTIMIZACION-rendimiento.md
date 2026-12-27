# Optimización de rendimiento — gtklip

Fecha: 27 de diciembre de 2026. Hardware de medición: Ryzen de desarrollo
(12 hilos lógicos, 14 GB RAM), Linux, ffmpeg del sistema, ONNX Runtime 1.32.0
CPU, build `meson setup build` (debug) salvo indicación contraria.

## Corpus y herramientas

Corpus fijo en `benchdata/` (generado con ffmpeg, en `.gitignore`): 6 videos
`testsrc2` 1280x720@30 de 60 s con audio AAC → **180 frames** (30 por video:
1 inicial + uno cada 2 s; testsrc2 no produce cortes de escena). Regenerable
con, por cada `i` en 0..5:

```
ffmpeg -f lavfi -i "testsrc2=size=1280x720:rate=30:duration=60" \
       -f lavfi -i "sine=frequency=$((440+i*110)):duration=60" \
       -c:v libx264 -preset fast -pix_fmt yuv420p -c:a aac -shortest \
       benchdata/clip$i.mp4
```

Harness nuevo `bench_index` (`tests/bench_index.c`, target de Meson, **no** es
test): modos `index`, `extract`, `infer`, `inferbatch`. Cada corrida usa un
`work_dir` nuevo (SQLite + caché JPEG) para que la indexación sea completa.

Herramientas usadas:

- `time` del shell + `getrusage` dentro de `bench_index` (no hay `/usr/bin/time`
  ni `perf` en el sistema): wall, user, sys y maxrss.
- `valgrind --tool=massif` para el perfil de memoria.
- `callgrind`/`gprof` no se usaron: `perf` no está instalado y callgrind sobre
  el indexado completo (~10 s) hubiera sido demasiado lento para iterar; la
  descomposición por fases con `bench_index extract|infer` cumplió el mismo
  rol de perfil.

## Línea base

```
bench_index index benchdata  →  180 frames en 11.51 s wall
                               user 100.1 s, sys 1.6 s, maxrss ~607 MB
```

Descomposición por video (30 frames):

| Fase | Tiempo | Detalle |
| --- | --- | --- |
| ffprobe | ~0.06 s | un spawn por video |
| ffmpeg extrae 30 JPEG | 0.67 s | decode 720p + escala/crop + JPEG |
| inferencia 30 frames | 0.97 s | 0.032 s/frame (JPEG→pixbuf→preproceso→ORT) |
| carga del modelo | ~1.5 s | una vez por indexado |

user/wall ≈ 8.7 → ORT ya paralelizaba bien pero no saturaba los 12 hilos.

## 1. Overhead de invocar ffmpeg como proceso externo

**Medición.** `time ffmpeg -version` = 56 ms; `ffprobe` = 60 ms (incluye
linkeo dinámico). Por video hay 2 spawns ≈ 0.12 s contra 0.67 s de extracción
real → **~18% de la fase de extracción, ~1% del indexado total**. El costo es
arranque de proceso, no decode.

**Decisión: no migrar a libav.** El overhead es irrelevante y libav agregaría
dependencias, threading propio y rebuild del filtro `select=scene` en C.
Documentado, sin cambios.

## 2. Configuración de ONNX Runtime

Estado previo: `SetIntraOpNumThreads(núcleos)` + `ORT_ENABLE_EXTENDED`, sin
`SetInterOpNumThreads` (default).

| Variante | s/frame (30 JPEG) | maxrss infer |
| --- | --- | --- |
| 12 threads, EXTENDED (base) | 0.032 | ~400 MB |
| 12 threads, **ORT_ENABLE_ALL** | 0.056 | ~610 MB |
| 6 threads, EXTENDED | 0.032 | — |
| 8 threads, EXTENDED | 0.029 | — |
| **4 threads, EXTENDED** | **0.028–0.029** | — |
| 2 threads, EXTENDED | 0.046 | — |

**Hallazgos:**

- `ORT_ENABLE_ALL` es **peor** en tiempo (+75%) y en memoria (+210 MB): el
  grafo optimizado agresivamente no conviene a este modelo. Se mantiene
  `ORT_ENABLE_EXTENDED`.
- El modelo batch=1 **no escala más allá de ~4 threads intra-op**: 4 threads es
  ~12% más rápido que 12 y libera 8 hilos para ffmpeg/otros. Cambiado a
  `MIN(núcleos, 4)` en `ort_model_load` (afecta también a mclip-text, donde es
  igual de válido: una pasada por búsqueda).
- Inter-op threads: no se tocó; con un solo op pesado por Run no hay ganancia.

**Cuantización INT8:** evaluada, **no aplicada**. Requeriría `onnxruntime`
(python) + `onnx` para generar un `clip-vision-int8.onnx` nuevo (~dependencia
de toolchain y un segundo artefacto de modelo que `fetch-deps.sh` tendría que
bajar y verificar). La ganancia típica en CPU es 1.5–2× en la pasada, pero
introduce drift en los embeddings que hay que medir contra búsquedas reales
(la suite `semantic` solo cubre 2 consultas). Queda como trabajo futuro
explicitado; el batch (ver §5) ya captura parte de la eficiencia sin tocar el
modelo.

## 3. Patrones de memoria

**Medición (massif, `infer` sobre 30 JPEG).** Heap plano en ~368 MB durante
toda la inferencia: el pico es la sesión ORT + arena, no nuestro código. Los
buffers por frame (pixbuf ~150 KB, input float 601 KB, salida 2 KB) se allocan
y liberan por frame sin crecimiento. Sin leaks ni picos evitables.

En `index` el maxrss propio fue ~607 MB (sesión ORT ~400 MB + buffers +
embeddings); `ffmpeg` hijo ~140 MB pico.

**Embeddings en SQLite:** blobs float32 de 512 dims = 2 KB/fila. La base de
180 frames pesa 808 KB (~4,5 KB/fila con paths y metadatos). float16
reduciría el blob a 1 KB (~22% de la base, ~200 MB por cada 100k frames), pero:

- exige migración de formato del blob + decode en lectura (db.c, search.c, ivf.c);
- pierde ~3 dígitos decimales → puede invertir rankings de resultados casi
  empatados y degradar el recall del IVF;
- a la escala objetivo del MVP (miles de frames → pocos MB) el ahorro es
  irrelevante; en búsqueda, los embeddings se cargan a RAM de todos modos.

**Decisión: no aplicar.** Documentado con números; si la biblioteca crece a
cientos de miles de frames, reevaluar junto con el índice ANN.

## 4. Patrones de I/O de frames

**Medición.** Los JPEG se escriben a `~/.cache/gtklip/frames/` y se releen para
pixbuf→ORT (1,5 MB totales en el corpus). A/B con el workdir en `/dev/shm`
(tmpfs) vs `/tmp` (ext4): **10.28 s vs 10.52 s (~2%, dentro del ruido)**.

**Decisión: no mover a tmpfs.** El I/O de JPEGs es despreciable a esta escala;
mover la caché a RAM agregaría complejidad (limpieza, /dev/shm con límite) sin
beneficio medible.

## 5. Paralelización del pipeline de indexado

Estado previo: estrictamente secuencial por video — ffprobe → ffmpeg extrae
**todos** los JPEG → infiere uno por uno → commit. Nada se solapaba.

**Diseño implementado (productor-consumidor):**

- `pipeline.c` ahora tiene dos fases. Fase 1 (hilo principal): valida cada
  video (ffprobe, skip por size/mtime, borrado de transcripción vieja) y arma
  la cola de pendientes — el worker nunca decodifica archivos que se van a
  saltear.
- Fase 2: un `GThread` productor corre `frame_extractor_extract` por adelantado
  y publica resultados en un `GAsyncQueue`; el hilo principal consume en orden,
  embebe y escribe en SQLite. La extracción de los videos siguientes ocurre
  mientras se infiere el actual.
- **ORT sigue siendo single-threaded en `Run()`**: solo el hilo principal llama
  a `clip_vision_embed_file(s)`, así que no hay pregunta de thread-safety de
  sesión ni doble memoria de modelo. SQLite sigue con un único escritor
  (transacción por video), por eso no hizo falta más que `busy_timeout`.
- Cancelación: el productor revisa `GCancellable` entre videos; el consumidor
  usa `g_async_queue_timeout_pop` (100 ms) para no quedar bloqueado si el
  productor se detuvo. Todos los caminos de salida hacen join + drenaje.

**Batch de inferencia (mismo cambio de fase).** `clip-vision.onnx` acepta batch
dinámico (verificado): nuevo `clip_vision_embed_files()` corre un solo `Run`
para N imágenes. Con `CLIP_EMBED_BATCH=8`:

| Config | s/frame | vs single |
| --- | --- | --- |
| batch=1 | 0.028 | — |
| batch=4 | 0.024–0.027 | ~5-15% |
| **batch=8** | **0.022–0.023** | **~20%** |
| batch=16 | 0.023 | igual que 8 |

Embeddings por lote **idénticos** a los individuales (coseno = 1.000000 medido).
Si un modelo sin eje batch dinámico apareciera, el pipeline cae a
`embed_file` por imagen. En el indexado real se usa batch=8.

**Resultado final del indexado completo:**

| Build | wall | user | maxrss |
| --- | --- | --- | --- |
| Baseline | 11.51 s | 100.1 s | ~607 MB |
| +4 threads ORT | 10.45 s | 48.8 s | — |
| +WAL | 10.11 s | 49.5 s | — |
| +pipeline solapado +batch8 | **7.87 s** | **50.0 s** | ~620 MB |

**−32% de tiempo, −50% de CPU de usuario**, memoria igual. La mejora es menor
que el teórico (~50%) porque ffmpeg decode y ORT compiten por los mismos cores
aunque haya holgura; aun así el solape recupera la mayor parte de la fase de
extracción.

## 6. SQLite — journal_mode

**Medición.** No había `PRAGMA` alguno: journal rollback por defecto.
`PRAGMA journal_mode=WAL` + `busy_timeout=5000` en `db_init`: **10.11 s vs
10.52 s** (~4%, leve pero consistente) y habilita lectores concurrentes y el
`busy_timeout` que el productor-consumidor podría necesitar en el futuro.
Con WAL la base genera `-wal`/`-shm` siblings — comportamiento estándar,
sin impacto en la app.

**Decisión: aplicado** (una línea, bajo riesgo, beneficio pequeño pero real).

## Resumen

| Área | Cambio | Tiempo | Memoria | Riesgo/complejidad |
| --- | --- | --- | --- | --- |
| 1. spawn ffmpeg | ninguno (medido: ~1% del total) | 0% | 0 | — |
| 2a. ORT threads | `MIN(cores,4)` + se mantiene EXTENDED | −12% inferencia | −210 MB vs ALL | bajo |
| 2b. INT8 quantize | no aplicado (toolchain + drift) | potencial ~1.5-2× inferencia | menor modelo | medio — documentado |
| 3. memoria | massif: sin picos evitables | 0% | 0 | — |
| 3b. float16 embeddings | no aplicado (formato + precisión) | 0% | −22% tamaño DB | medio — documentado |
| 4. I/O JPEG | no aplicado (tmpfs ≈ disco, ~2%) | ~0% | 0 | — |
| 5. pipeline | productor-consumidor + batch=8 | **−13% adicional** | +~15 MB buffers | medio — revisado |
| 6. SQLite | WAL + busy_timeout | ~−4% | 0 | bajo |
| **Total indexado** | | **11.51 → 7.87 s (−32%)** | ≈ igual | |

## Archivos tocados

- `src/inference/ort_util.c` — intra-op threads cap a 4.
- `src/inference/clip_vision.{c,h}` — `load_preprocessed` compartido +
  `clip_vision_embed_files` (batch).
- `src/indexer/pipeline.c` — dos fases + hilo productor de extracción +
  inferencia por lotes de 8 con fallback individual.
- `src/indexer/db.c` — `PRAGMA journal_mode=WAL; busy_timeout=5000`.
- `tests/bench_index.c`, `meson.build` — harness de benchmark (no es test).

Tests: `meson test -C build` → 11/11 OK antes y después (incluye `semantic`
end-to-end con modelos reales, que ejerce el camino batch por `index_folder`).
Reindex incremental verificado: 0 frames sin cambios, 30 frames solo del
archivo tocado.
