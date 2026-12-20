#define G_LOG_DOMAIN "gtclip"
#include "indexer/transcribe.h"

#include "inference/whisper_rt.h"

#include <glib/gstdio.h>
#include <string.h>

static void report(TranscribeRequest *request, const char *status, double fraction) {
    if (request->progress != NULL) {
        request->progress(status, fraction, request->progress_data);
    }
}

static gboolean cancelled(TranscribeRequest *request) {
    return request->cancellable != NULL && g_cancellable_is_cancelled(request->cancellable);
}

static char *pcm_path_for(const char *cache_dir, const char *video_path) {
    g_autofree char *base = g_path_get_basename(video_path);
    g_autofree char *name = g_strdup_printf("%08x_%s.f32", g_str_hash(video_path), base);
    g_autofree char *dir = g_build_filename(cache_dir, "audio", NULL);
    g_mkdir_with_parents(dir, 0700);
    return g_build_filename(dir, name, NULL);
}

static char *thumb_dir_for(const char *cache_dir, const char *video_path) {
    g_autofree char *base = g_path_get_basename(video_path);
    g_autofree char *name = g_strdup_printf("%08x_%s", g_str_hash(video_path), base);
    return g_build_filename(cache_dir, "transcripts", name, NULL);
}

/* TRUE and *n_samples == 0 when the file has no usable audio. */
static gboolean extract_pcm(const char *video_path, const char *pcm_path, float **samples, int *n_samples,
                            GError **error) {
    *samples = NULL;
    *n_samples = 0;
    char *argv[] = {"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-vn", "-i",
                    (char *)video_path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-acodec", "pcm_f32le",
                    (char *)pcm_path, NULL};
    int status = 0;
    if (!g_spawn_sync(NULL, argv, NULL, G_SPAWN_SEARCH_PATH | G_SPAWN_STDOUT_TO_DEV_NULL, NULL, NULL, NULL, NULL,
                      &status, error)) {
        return FALSE;
    }
    if (!g_spawn_check_wait_status(status, NULL)) {
        g_unlink(pcm_path);
        return TRUE;
    }
    gchar *contents = NULL;
    gsize length = 0;
    if (!g_file_get_contents(pcm_path, &contents, &length, error)) {
        return FALSE;
    }
    g_unlink(pcm_path);
    if (length < sizeof(float) || length % sizeof(float) != 0) {
        g_free(contents);
        return TRUE;
    }
    *n_samples = (int)(length / sizeof(float));
    *samples = (float *)contents;
    return TRUE;
}

static gboolean grab_thumb(const char *video_path, double seconds, const char *jpg_path) {
    g_autofree char *ss = g_strdup_printf("%.3f", seconds);
    char *argv[] = {"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-ss", ss, "-i",
                    (char *)video_path, "-frames:v", "1", "-q:v", "3", (char *)jpg_path, NULL};
    int status = 0;
    if (!g_spawn_sync(NULL, argv, NULL, G_SPAWN_SEARCH_PATH | G_SPAWN_STDOUT_TO_DEV_NULL, NULL, NULL, NULL, NULL,
                      &status, NULL)) {
        return FALSE;
    }
    return g_spawn_check_wait_status(status, NULL) && g_file_test(jpg_path, G_FILE_TEST_IS_REGULAR);
}

gboolean transcribe_indexed(TranscribeRequest *request, GError **error) {
    request->videos_ok = 0;
    request->videos_failed = 0;
    request->segments = 0;
    request->model_missing = FALSE;

    GPtrArray *videos = db_videos_pending_transcript(request->db, error);
    if (videos == NULL) {
        return FALSE;
    }
    if (videos->len == 0) {
        g_ptr_array_free(videos, TRUE);
        report(request, "El audio de estos videos ya estaba transcrito.", 1.0);
        return TRUE;
    }

    g_autofree char *model_path = g_build_filename(request->models_dir, "ggml-base.bin", NULL);
    if (!g_file_test(model_path, G_FILE_TEST_IS_REGULAR)) {
        request->model_missing = TRUE;
        g_set_error(error, GTCLIP_ERROR, 1,
                    "Falta models/ggml-base.bin. Ejecutá scripts/fetch-deps.sh y después Transcribir audio.");
        g_ptr_array_free(videos, TRUE);
        return FALSE;
    }

    report(request, "Cargando modelo de voz…", 0.02);
    WhisperRt *model = whisper_rt_open(model_path, error);
    if (model == NULL) {
        g_ptr_array_free(videos, TRUE);
        return FALSE;
    }

    guint total = videos->len;
    g_autofree char *first_error = NULL;
    for (guint v = 0; v < total; v++) {
        if (cancelled(request)) {
            whisper_rt_close(model);
            g_ptr_array_free(videos, TRUE);
            g_set_error(error, GTCLIP_ERROR, 1, "Transcripción cancelada");
            return FALSE;
        }
        const char *video = videos->pdata[v];
        g_autofree char *base = g_path_get_basename(video);
        g_autofree char *status = g_strdup_printf("Transcribiendo (%u/%u): %s", v + 1, total, base);
        report(request, status, (double)v / (double)total);

        g_autofree char *pcm_path = pcm_path_for(request->cache_dir, video);
        float *samples = NULL;
        int n_samples = 0;
        GError *local = NULL;
        if (!extract_pcm(video, pcm_path, &samples, &n_samples, &local)) {
            if (first_error == NULL) {
                first_error = g_strdup(local->message);
            }
            g_clear_error(&local);
            request->videos_failed++;
            continue;
        }
        if (n_samples < 8000) {
            g_free(samples);
            if (!db_transcript_mark(request->db, video, "no-audio", &local)) {
                g_propagate_error(error, local);
                whisper_rt_close(model);
                g_ptr_array_free(videos, TRUE);
                return FALSE;
            }
            request->videos_ok++;
            continue;
        }

        GPtrArray *segments = NULL;
        if (!whisper_rt_transcribe(model, samples, n_samples, &segments, request->cancellable, &local)) {
            g_free(samples);
            if (segments != NULL) {
                g_ptr_array_free(segments, TRUE);
            }
            if (cancelled(request)) {
                whisper_rt_close(model);
                g_ptr_array_free(videos, TRUE);
                g_propagate_error(error, local);
                return FALSE;
            }
            if (first_error == NULL) {
                first_error = g_strdup(local != NULL ? local->message : "error de transcripción");
            }
            g_clear_error(&local);
            request->videos_failed++;
            continue;
        }
        g_free(samples);

        g_autofree char *thumb_dir = thumb_dir_for(request->cache_dir, video);
        g_mkdir_with_parents(thumb_dir, 0700);
        if (!db_begin(request->db, &local)) {
            g_ptr_array_free(segments, TRUE);
            g_propagate_error(error, local);
            whisper_rt_close(model);
            g_ptr_array_free(videos, TRUE);
            return FALSE;
        }
        gboolean stored = TRUE;
        for (guint s = 0; s < segments->len; s++) {
            WhisperSegment *segment = segments->pdata[s];
            g_autofree char *jpg = g_strdup_printf("%s/%06u.jpg", thumb_dir, s + 1);
            const char *thumb = NULL;
            if (grab_thumb(video, segment->t0_seconds, jpg)) {
                thumb = jpg;
            }
            if (!db_insert_transcript(request->db, video, segment->t0_seconds, segment->t1_seconds, segment->text,
                                      thumb, &local)) {
                stored = FALSE;
                break;
            }
            request->segments++;
        }
        g_ptr_array_free(segments, TRUE);
        if (!stored || !db_transcript_mark(request->db, video, "ok", &local) || !db_commit(request->db, &local)) {
            db_rollback(request->db, NULL);
            if (first_error == NULL && local != NULL) {
                first_error = g_strdup(local->message);
            }
            g_clear_error(&local);
            request->videos_failed++;
            continue;
        }
        request->videos_ok++;
    }

    whisper_rt_close(model);
    g_ptr_array_free(videos, TRUE);
    if (request->videos_ok == 0 && request->videos_failed > 0) {
        g_set_error(error, GTCLIP_ERROR, 1, "No se pudo transcribir ningún video. %s",
                    first_error != NULL ? first_error : "");
        return FALSE;
    }
    g_autofree char *done =
        g_strdup_printf("Audio listo: %d video%s, %d fragmentos. %d omitido%s.", request->videos_ok,
                        request->videos_ok == 1 ? "" : "s", request->segments, request->videos_failed,
                        request->videos_failed == 1 ? "" : "s");
    report(request, done, 1.0);
    return TRUE;
}
