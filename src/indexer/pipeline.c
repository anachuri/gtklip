#define G_LOG_DOMAIN "gtklip"
#include "indexer/pipeline.h"

#include "indexer/frame_extractor.h"
#include "indexer/media_info.h"
#include "indexer/transcribe.h"

#include <glib/gstdio.h>
#include <string.h>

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

static char *frame_dir_for(const char *cache_dir, const char *video_path) {
    g_autofree char *base = g_path_get_basename(video_path);
    for (char *p = base; *p != '\0'; p++) {
        if (*p == '/' || *p == '\\') {
            *p = '_';
        }
    }
    g_autofree char *name = g_strdup_printf("%08x_%s", g_str_hash(video_path), base);
    return g_build_filename(cache_dir, "frames", name, NULL);
}

static gboolean load_vision(IndexRequest *request, GError **error) {
    if (request->models_dir == NULL) {
        g_set_error(error, GTKLIP_ERROR, 1,
                    "No están los modelos CLIP. Ejecutá scripts/fetch-deps.sh o definí GTKLIP_MODEL_DIR.");
        return FALSE;
    }
    g_autofree char *model_path = g_build_filename(request->models_dir, "clip-vision.onnx", NULL);
    if (!g_file_test(model_path, G_FILE_TEST_IS_REGULAR)) {
        g_set_error(error, GTKLIP_ERROR, 1, "No se encontró el modelo de visión en %s", model_path);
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

/* replace keeps the rest of the index: new frames land in a temp dir and the old rows
 * are swapped only after the embeddings succeed. */
static gboolean index_video_list(IndexRequest *request, GPtrArray *videos, gboolean replace, GError **error) {
    g_autofree char *first_error = NULL;
    guint total = videos->len;
    for (guint v = 0; v < total; v++) {
        if (cancelled(request)) {
            g_set_error(error, GTKLIP_ERROR, 1, "Indexado cancelado");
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
        GtklipVideoId stored;
        if (!db_video_id(request->db, video, &stored, &info_error)) {
            gtklip_media_info_clear(&info);
            g_propagate_error(error, info_error);
            return FALSE;
        }
        int already = db_frame_count_for(request->db, video);
        gboolean same = stored.present && stored.size_bytes == info.size_bytes &&
                        stored.mtime_seconds == info.mtime_seconds;
        if (already > 0 && (!stored.present || same)) {
            if (!stored.present &&
                !db_video_remember(request->db, video, info.duration_seconds, info.width, info.height, info.video_codec,
                                   info.creation_time, info.size_bytes, info.mtime_seconds, &info_error)) {
                gtklip_media_info_clear(&info);
                g_propagate_error(error, info_error);
                return FALSE;
            }
            gtklip_media_info_clear(&info);
            g_autofree char *kept = g_strdup_printf("Sin cambios (%u/%u): %s", v + 1, total, base);
            report(request, kept, (double)(v + 1) / (double)total);
            request->videos_ok++;
            continue;
        }
        if (stored.present && !same && !db_delete_video_transcript(request->db, video, &info_error)) {
            gtklip_media_info_clear(&info);
            g_propagate_error(error, info_error);
            return FALSE;
        }

        g_autofree char *status = g_strdup_printf("Extrayendo frames (%u/%u): %s", v + 1, total, base);
        report(request, status, -1.0);

        g_autofree char *frame_dir = frame_dir_for(request->cache_dir, video);
        g_autofree char *extract_dir = replace ? g_strdup_printf("%s.tmp", frame_dir) : g_strdup(frame_dir);
        if (replace) {
            rm_rf(extract_dir);
        }
        GPtrArray *frames = NULL;
        GError *local = NULL;
        if (!frame_extractor_extract(video, extract_dir, GTKLIP_FRAME_INTERVAL, &frames, &local)) {
            if (first_error == NULL) {
                first_error = g_strdup(local->message);
            }
            g_clear_error(&local);
            if (replace) {
                rm_rf(extract_dir);
            }
            gtklip_media_info_clear(&info);
            request->videos_failed++;
            continue;
        }

        if (!db_begin(request->db, &local)) {
            gtklip_media_info_clear(&info);
            g_propagate_error(error, local);
            g_ptr_array_free(frames, TRUE);
            if (replace) {
                rm_rf(extract_dir);
            }
            return FALSE;
        }
        if (replace && !db_delete_video_frames(request->db, video, &local)) {
            gtklip_media_info_clear(&info);
            db_rollback(request->db, NULL);
            g_propagate_error(error, local);
            g_ptr_array_free(frames, TRUE);
            rm_rf(extract_dir);
            return FALSE;
        }

        gboolean video_ok = TRUE;
        for (guint f = 0; f < frames->len; f++) {
            if (cancelled(request)) {
                gtklip_media_info_clear(&info);
                db_rollback(request->db, NULL);
                g_ptr_array_free(frames, TRUE);
                if (replace) {
                    rm_rf(extract_dir);
                }
                g_set_error(error, GTKLIP_ERROR, 1, "Indexado cancelado");
                return FALSE;
            }
            GtklipFrame *frame = frames->pdata[f];
            g_autofree char *frame_status =
                g_strdup_printf("Indexando %s (%u/%u), frame %u/%u", base, v + 1, total, f + 1, frames->len);
            double fraction = ((double)v + (double)(f + 1) / (double)frames->len) / (double)total;
            report(request, frame_status, fraction);

            g_autofree char *frame_base = g_path_get_basename(frame->image_path);
            g_autofree char *stored_path = g_build_filename(frame_dir, frame_base, NULL);
            float embedding[GTKLIP_EMBED_DIM];
            if (!clip_vision_embed_file(*request->vision, frame->image_path, embedding, &local) ||
                !db_insert_embedding(request->db, video, frame->timestamp_seconds, embedding, GTKLIP_EMBED_DIM,
                                     stored_path, &local)) {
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
        g_ptr_array_free(frames, TRUE);
        if (!video_ok) {
            gtklip_media_info_clear(&info);
            if (replace) {
                rm_rf(extract_dir);
            }
            continue;
        }
        if (!db_commit(request->db, &local)) {
            gtklip_media_info_clear(&info);
            g_propagate_error(error, local);
            if (replace) {
                rm_rf(extract_dir);
            }
            return FALSE;
        }
        if (replace) {
            rm_rf(frame_dir);
            if (g_rename(extract_dir, frame_dir) != 0) {
                if (first_error == NULL) {
                    first_error = g_strdup_printf("No se pudieron guardar las miniaturas de %s", base);
                }
            }
        }
        if (!db_video_remember(request->db, video, info.duration_seconds, info.width, info.height, info.video_codec,
                               info.creation_time, info.size_bytes, info.mtime_seconds, &local)) {
            gtklip_media_info_clear(&info);
            g_propagate_error(error, local);
            return FALSE;
        }
        gtklip_media_info_clear(&info);
        request->videos_ok++;
    }

    if (request->videos_ok == 0) {
        g_set_error(error, GTKLIP_ERROR, 1, "No se pudo indexar ningún video. %s",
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
        g_set_error(error, GTKLIP_ERROR, 1, "La carpeta no existe: %s", request->folder);
        return FALSE;
    }

    GPtrArray *videos = g_ptr_array_new_with_free_func(g_free);
    scan_dir(request->folder, videos);
    g_ptr_array_sort(videos, cmp_path);
    if (videos->len == 0) {
        g_set_error(error, GTKLIP_ERROR, 1, "No hay videos .mp4, .mkv o .webm en %s", request->folder);
        g_ptr_array_free(videos, TRUE);
        return FALSE;
    }
    if (!load_vision(request, error)) {
        g_ptr_array_free(videos, TRUE);
        return FALSE;
    }
    if (cancelled(request)) {
        g_set_error(error, GTKLIP_ERROR, 1, "Indexado cancelado");
        g_ptr_array_free(videos, TRUE);
        return FALSE;
    }

    g_autofree char *frames_root = g_build_filename(request->cache_dir, "frames", NULL);
    rm_rf(frames_root);
    if (g_mkdir_with_parents(request->cache_dir, 0700) != 0) {
        g_set_error(error, GTKLIP_ERROR, 1, "No se pudo crear la caché %s", request->cache_dir);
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
        report(request, transcribe_error != NULL ? transcribe_error->message : "No se pudo transcribir el audio.", 1.0);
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
        g_set_error(error, GTKLIP_ERROR, 1, "No elegiste videos para indexar.");
        return FALSE;
    }
    if (g_mkdir_with_parents(request->cache_dir, 0700) != 0) {
        g_set_error(error, GTKLIP_ERROR, 1, "No se pudo crear la caché %s", request->cache_dir);
        return FALSE;
    }
    if (!load_vision(request, error)) {
        return FALSE;
    }
    if (cancelled(request)) {
        g_set_error(error, GTKLIP_ERROR, 1, "Indexado cancelado");
        return FALSE;
    }
    return index_video_list(request, videos, TRUE, error);
}
