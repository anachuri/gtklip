#define G_LOG_DOMAIN "gtklip"
#include "indexer/pipeline.h"

#include "indexer/frame_extractor.h"
#include "indexer/media_info.h"
#include "indexer/transcribe.h"
#include "paths.h"

#include <glib/gstdio.h>
#include <string.h>

#define CLIP_EMBED_BATCH 8

static void report(IndexRequest *request, const char *status, double fraction) {
    if (request->progress != NULL) {
        request->progress(status, fraction, request->progress_data);
    }
}

static gboolean cancelled(IndexRequest *request) {
    return request->cancellable != NULL && g_cancellable_is_cancelled(request->cancellable);
}

static void rm_rf(const char *path) {
    if (!g_file_test(path, G_FILE_TEST_EXISTS)) {
        return;
    }
    if (g_file_test(path, G_FILE_TEST_IS_DIR) && !g_file_test(path, G_FILE_TEST_IS_SYMLINK)) {
        GDir *dir = g_dir_open(path, 0, NULL);
        if (dir != NULL) {
            const char *name = NULL;
            while ((name = g_dir_read_name(dir)) != NULL) {
                g_autofree char *child = g_build_filename(path, name, NULL);
                rm_rf(child);
            }
            g_dir_close(dir);
        }
        g_rmdir(path);
    } else {
        g_unlink(path);
    }
}

static gboolean is_video_name(const char *name) {
    const char *dot = strrchr(name, '.');
    if (dot == NULL) {
        return FALSE;
    }
    return g_ascii_strcasecmp(dot, ".mp4") == 0 || g_ascii_strcasecmp(dot, ".mkv") == 0 ||
           g_ascii_strcasecmp(dot, ".webm") == 0;
}

static void scan_dir(const char *dir, GPtrArray *videos) {
    GDir *handle = g_dir_open(dir, 0, NULL);
    if (handle == NULL) {
        return;
    }
    const char *name = NULL;
    while ((name = g_dir_read_name(handle)) != NULL) {
        if (name[0] == '.') {
            continue;
        }
        char *path = g_build_filename(dir, name, NULL);
        if (g_file_test(path, G_FILE_TEST_IS_SYMLINK)) {
            g_free(path);
            continue;
        }
        if (g_file_test(path, G_FILE_TEST_IS_DIR)) {
            scan_dir(path, videos);
            g_free(path);
        } else if (is_video_name(name) && g_file_test(path, G_FILE_TEST_IS_REGULAR)) {
            g_ptr_array_add(videos, path);
        } else {
            g_free(path);
        }
    }
    g_dir_close(handle);
}

static int cmp_path(gconstpointer a, gconstpointer b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return g_strcmp0(sa, sb);
}

static char *frame_dir_for(const char *cache_dir, const char *file_path) {
    return gtklip_frame_cache_dir(cache_dir, file_path);
}

static gboolean load_vision(IndexRequest *request, GError **error) {
    if (request->models_dir == NULL) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODELS_MISSING,
                    "No están los modelos CLIP. Ejecutá scripts/fetch-deps.sh o definí GTKLIP_MODEL_DIR.");
        return FALSE;
    }
    g_autofree char *model_path = g_build_filename(request->models_dir, "clip-vision.onnx", NULL);
    if (!g_file_test(model_path, G_FILE_TEST_IS_REGULAR)) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODELS_MISSING, "No se encontró el modelo de visión en %s",
                    model_path);
        return FALSE;
    }
    report(request, "Cargando modelo de visión…", 0.02);
    if (*request->vision == NULL) {
        *request->vision = clip_vision_create(model_path, error);
        if (*request->vision == NULL) {
            return FALSE;
        }
    }
    return TRUE;
}

typedef struct {
    guint video_index;
    char *video;
    char *base;
    GtklipMediaInfo info;
} PendingVideo;

static void pending_video_free(gpointer data) {
    PendingVideo *pending = data;
    g_free(pending->video);
    g_free(pending->base);
    gtklip_media_info_clear(&pending->info);
    g_free(pending);
}

typedef struct {
    guint video_index;
    GPtrArray *frames;
    char *error;
} ExtractResult;

static void extract_result_free(gpointer data) {
    ExtractResult *result = data;
    if (result->frames != NULL) {
        g_ptr_array_free(result->frames, TRUE);
    }
    g_free(result->error);
    g_free(result);
}

typedef struct {
    IndexRequest *request;
    GPtrArray *pending;
    gboolean replace;
    GAsyncQueue *results;
    gint stop;
} ExtractJob;

/* Producer: runs ffmpeg ahead of the consumer so decode overlaps inference.
   Pushes one ExtractResult per pending video, in order. */
static gpointer extract_worker(gpointer data) {
    ExtractJob *job = data;
    for (guint i = 0; i < job->pending->len; i++) {
        if (g_atomic_int_get(&job->stop) || cancelled(job->request)) {
            break;
        }
        PendingVideo *pending = job->pending->pdata[i];
        g_autofree char *frame_dir = frame_dir_for(job->request->cache_dir, pending->video);
        g_autofree char *extract_dir =
            job->replace ? g_strdup_printf("%s.tmp", frame_dir) : g_strdup(frame_dir);
        if (job->replace) {
            rm_rf(extract_dir);
        }
        GPtrArray *frames = NULL;
        GError *local = NULL;
        gboolean ok = frame_extractor_extract(pending->video, extract_dir, GTKLIP_FRAME_INTERVAL, &frames, &local);
        ExtractResult *result = g_new0(ExtractResult, 1);
        result->video_index = pending->video_index;
        if (ok) {
            result->frames = frames;
        } else {
            result->error = g_strdup(local != NULL ? local->message : "error de extracción");
        }
        g_clear_error(&local);
        g_async_queue_push(job->results, result);
    }
    return NULL;
}

static void extract_job_stop(ExtractJob *job, GThread *thread) {
    g_atomic_int_set(&job->stop, 1);
    if (thread != NULL) {
        g_thread_join(thread);
    }
    gpointer item;
    while ((item = g_async_queue_try_pop(job->results)) != NULL) {
        extract_result_free(item);
    }
}

/* replace keeps the rest of the index: new frames land in a temp dir and the old rows
 * are swapped only after the embeddings succeed. */
static gboolean index_video_list(IndexRequest *request, GPtrArray *videos, gboolean replace, GError **error) {
    g_autofree char *first_error = NULL;
    guint total = videos->len;

    /* Phase 1: validate every video and collect the ones that need work, so the
     * extraction thread never decodes a file that will be skipped anyway. */
    GPtrArray *pending = g_ptr_array_new_with_free_func(pending_video_free);
    for (guint v = 0; v < total; v++) {
        if (cancelled(request)) {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Indexado cancelado");
            g_ptr_array_free(pending, TRUE);
            return FALSE;
        }
        const char *video = videos->pdata[v];
        g_autofree char *base = g_path_get_basename(video);
        if (!is_video_name(base) || !g_file_test(video, G_FILE_TEST_IS_REGULAR)) {
            if (first_error == NULL) {
                first_error = g_strdup_printf("No es un video .mp4, .mkv o .webm: %s", video);
            }
            request->videos_failed++;
            continue;
        }
        GtklipMediaInfo info;
        GError *info_error = NULL;
        if (!gtklip_media_info_read(video, &info, &info_error)) {
            if (first_error == NULL) {
                first_error = g_strdup(info_error->message);
            }
            g_clear_error(&info_error);
            request->videos_failed++;
            continue;
        }
        GtklipFileId stored;
        if (!db_file_id(request->db, video, &stored, &info_error)) {
            gtklip_media_info_clear(&info);
            g_propagate_error(error, info_error);
            g_ptr_array_free(pending, TRUE);
            return FALSE;
        }
        int already = db_frame_count_for(request->db, video);
        gboolean known = stored.present && stored.fingerprinted;
        gboolean same = known && stored.size_bytes == info.size_bytes && stored.mtime_seconds == info.mtime_seconds;
        if (already > 0 && (!known || same)) {
            if (!known &&
                !db_file_remember(request->db, video, info.duration_seconds, info.width, info.height,
                                  info.video_codec, info.creation_time, info.size_bytes, info.mtime_seconds,
                                  &info_error)) {
                gtklip_media_info_clear(&info);
                g_propagate_error(error, info_error);
                g_ptr_array_free(pending, TRUE);
                return FALSE;
            }
            gtklip_media_info_clear(&info);
            g_autofree char *kept = g_strdup_printf("Sin cambios (%u/%u): %s", v + 1, total, base);
            report(request, kept, (double)(v + 1) / (double)total);
            request->videos_ok++;
            continue;
        }
        if (stored.present && !same && !db_delete_file_transcript(request->db, video, &info_error)) {
            gtklip_media_info_clear(&info);
            g_propagate_error(error, info_error);
            g_ptr_array_free(pending, TRUE);
            return FALSE;
        }

        PendingVideo *item = g_new0(PendingVideo, 1);
        item->video_index = v;
        item->video = g_strdup(video);
        item->base = g_steal_pointer(&base);
        item->info = info;
        g_ptr_array_add(pending, item);
    }

    if (pending->len == 0) {
        g_ptr_array_free(pending, TRUE);
        if (request->videos_ok == 0) {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_VIDEO_READ, "No se pudo indexar ningún video. %s",
                        first_error != NULL ? first_error : "");
            return FALSE;
        }
        return TRUE;
    }

    /* Phase 2: the worker decodes ahead while this thread embeds and writes. */
    ExtractJob job;
    memset(&job, 0, sizeof(job));
    job.request = request;
    job.pending = pending;
    job.replace = replace;
    job.results = g_async_queue_new();
    GThread *extract_thread = g_thread_new("gtklip-extract", extract_worker, &job);

    gboolean failed = FALSE;
    GError *local = NULL;
    for (guint i = 0; i < pending->len && !failed; i++) {
        /* Pop with a timeout so cancellation is noticed even when the worker
         * already stopped pushing results. */
        ExtractResult *result = NULL;
        while (result == NULL) {
            if (g_atomic_int_get(&job.stop) || cancelled(request)) {
                break;
            }
            result = g_async_queue_timeout_pop(job.results, 100000);
        }
        if (result == NULL) {
            break;
        }
        PendingVideo *item = pending->pdata[i];
        guint v = item->video_index;

        if (result->error != NULL) {
            if (first_error == NULL) {
                first_error = g_strdup(result->error);
            }
            request->videos_failed++;
            extract_result_free(result);
            if (replace) {
                g_autofree char *frame_dir = frame_dir_for(request->cache_dir, item->video);
                g_autofree char *extract_dir = g_strdup_printf("%s.tmp", frame_dir);
                rm_rf(extract_dir);
            }
            continue;
        }
        GPtrArray *frames = result->frames;
        g_free(result);

        g_autofree char *status =
            g_strdup_printf("Indexando %s (%u/%u)", item->base, v + 1, total);
        report(request, status, -1.0);

        if (cancelled(request)) {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Indexado cancelado");
            g_ptr_array_free(frames, TRUE);
            failed = TRUE;
            break;
        }

        if (!db_begin(request->db, &local)) {
            gtklip_media_info_clear(&item->info);
            g_propagate_error(error, local);
            g_ptr_array_free(frames, TRUE);
            failed = TRUE;
            break;
        }
        if ((replace && !db_delete_file_frames(request->db, item->video, &local)) ||
            !db_file_remember(request->db, item->video, item->info.duration_seconds, item->info.width,
                              item->info.height, item->info.video_codec, item->info.creation_time,
                              item->info.size_bytes, item->info.mtime_seconds, &local)) {
            db_rollback(request->db, NULL);
            g_propagate_error(error, local);
            g_ptr_array_free(frames, TRUE);
            failed = TRUE;
            break;
        }

        gboolean video_ok = TRUE;
        /* Frames go through the vision model in batches: one ONNX Run per
         * CLIP_BATCH images is ~20% faster than one Run per frame. */
        for (guint f0 = 0; f0 < frames->len && video_ok; f0 += CLIP_EMBED_BATCH) {
            if (cancelled(request)) {
                db_rollback(request->db, NULL);
                g_ptr_array_free(frames, TRUE);
                g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Indexado cancelado");
                failed = TRUE;
                break;
            }
            guint n = frames->len - f0 < CLIP_EMBED_BATCH ? frames->len - f0 : CLIP_EMBED_BATCH;
            const char **paths = g_new(const char *, n);
            for (guint j = 0; j < n; j++) {
                paths[j] = ((GtklipFrame *)frames->pdata[f0 + j])->image_path;
            }
            g_autofree float *embeddings = g_new(float, (size_t)n * GTKLIP_EMBED_DIM);
            if (!clip_vision_embed_files(*request->vision, paths, (int)n, embeddings, &local)) {
                g_clear_error(&local);
                /* A model without a dynamic batch axis falls back to singles. */
                for (guint j = 0; j < n && local == NULL; j++) {
                    if (!clip_vision_embed_file(*request->vision, paths[j],
                                                embeddings + (size_t)j * GTKLIP_EMBED_DIM, &local)) {
                        break;
                    }
                }
            }
            g_free(paths);
            if (local != NULL) {
                if (first_error == NULL) {
                    first_error = g_strdup(local->message);
                }
                g_clear_error(&local);
                db_rollback(request->db, NULL);
                video_ok = FALSE;
                request->videos_failed++;
                break;
            }
            for (guint j = 0; j < n; j++) {
                GtklipFrame *frame = frames->pdata[f0 + j];
                g_autofree char *frame_status = g_strdup_printf("Indexando %s (%u/%u), frame %u/%u",
                                                               item->base, v + 1, total, f0 + j + 1,
                                                               frames->len);
                double fraction =
                    ((double)v + (double)(f0 + j + 1) / (double)frames->len) / (double)total;
                report(request, frame_status, fraction);

                g_autofree char *frame_base = g_path_get_basename(frame->image_path);
                g_autofree char *frame_dir = frame_dir_for(request->cache_dir, item->video);
                g_autofree char *thumb_path = g_build_filename(frame_dir, frame_base, NULL);
                if (!db_insert_embedding(request->db, item->video, frame->timestamp_seconds,
                                         embeddings + (size_t)j * GTKLIP_EMBED_DIM, GTKLIP_EMBED_DIM,
                                         thumb_path, &local)) {
                    if (first_error == NULL) {
                        first_error = g_strdup(local != NULL ? local->message : "error de frame");
                    }
                    g_clear_error(&local);
                    db_rollback(request->db, NULL);
                    video_ok = FALSE;
                    request->videos_failed++;
                    break;
                }
                request->frames_indexed++;
            }
        }
        g_ptr_array_free(frames, TRUE);
        if (failed) {
            break;
        }
        if (!video_ok) {
            if (replace) {
                g_autofree char *frame_dir = frame_dir_for(request->cache_dir, item->video);
                g_autofree char *extract_dir = g_strdup_printf("%s.tmp", frame_dir);
                rm_rf(extract_dir);
            }
            continue;
        }
        if (!db_commit(request->db, &local)) {
            g_propagate_error(error, local);
            failed = TRUE;
            break;
        }
        if (replace) {
            g_autofree char *frame_dir = frame_dir_for(request->cache_dir, item->video);
            g_autofree char *extract_dir = g_strdup_printf("%s.tmp", frame_dir);
            rm_rf(frame_dir);
            if (g_rename(extract_dir, frame_dir) != 0) {
                if (first_error == NULL) {
                    first_error = g_strdup_printf("No se pudieron guardar las miniaturas de %s", item->base);
                }
            }
        }
        request->videos_ok++;
    }

    extract_job_stop(&job, extract_thread);
    g_async_queue_unref(job.results);
    g_ptr_array_free(pending, TRUE);

    if (failed) {
        return FALSE;
    }
    if (request->videos_ok == 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_VIDEO_READ, "No se pudo indexar ningún video. %s",
                    first_error != NULL ? first_error : "");
        return FALSE;
    }
    return TRUE;
}

gboolean index_folder(IndexRequest *request, GError **error) {
    request->videos_ok = 0;
    request->videos_failed = 0;
    request->frames_indexed = 0;

    if (!g_file_test(request->folder, G_FILE_TEST_IS_DIR)) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "La carpeta no existe: %s", request->folder);
        return FALSE;
    }

    GPtrArray *videos = g_ptr_array_new_with_free_func(g_free);
    scan_dir(request->folder, videos);
    g_ptr_array_sort(videos, cmp_path);
    if (videos->len == 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_USER, "No hay videos .mp4, .mkv o .webm en la carpeta elegida.");
        g_ptr_array_free(videos, TRUE);
        return FALSE;
    }
    if (!load_vision(request, error)) {
        g_ptr_array_free(videos, TRUE);
        return FALSE;
    }
    if (cancelled(request)) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Indexado cancelado");
        g_ptr_array_free(videos, TRUE);
        return FALSE;
    }

    g_autofree char *frames_root = g_build_filename(request->cache_dir, "frames", NULL);
    rm_rf(frames_root);
    if (g_mkdir_with_parents(request->cache_dir, 0700) != 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo crear la caché %s", request->cache_dir);
        g_ptr_array_free(videos, TRUE);
        return FALSE;
    }
    if (!db_clear(request->db, error)) {
        g_ptr_array_free(videos, TRUE);
        return FALSE;
    }
    if (!index_video_list(request, videos, FALSE, error)) {
        g_ptr_array_free(videos, TRUE);
        return FALSE;
    }
    g_ptr_array_free(videos, TRUE);

    if (!db_meta_set(request->db, "folder", request->folder, error)) {
        return FALSE;
    }
    TranscribeRequest transcribe = {
        .db = request->db,
        .models_dir = request->models_dir,
        .cache_dir = request->cache_dir,
        .cancellable = request->cancellable,
        .progress = request->progress,
        .progress_data = request->progress_data,
    };
    GError *transcribe_error = NULL;
    if (!transcribe_indexed(&transcribe, &transcribe_error)) {
        report(request, gtklip_ui_error("transcribe", transcribe_error, "No se pudo transcribir el audio."), 1.0);
        g_clear_error(&transcribe_error);
        return TRUE;
    }
    return TRUE;
}

gboolean index_videos(IndexRequest *request, GPtrArray *videos, GError **error) {
    request->videos_ok = 0;
    request->videos_failed = 0;
    request->frames_indexed = 0;
    if (videos == NULL || videos->len == 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_USER, "No elegiste videos para indexar.");
        return FALSE;
    }
    if (g_mkdir_with_parents(request->cache_dir, 0700) != 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo crear la caché %s", request->cache_dir);
        return FALSE;
    }
    if (!load_vision(request, error)) {
        return FALSE;
    }
    if (cancelled(request)) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Indexado cancelado");
        return FALSE;
    }
    return index_video_list(request, videos, TRUE, error);
}
