#define G_LOG_DOMAIN "gtklip"
#include "indexer/transcribe.h"

#include "indexer/media_info.h"
#include "inference/whisper_rt.h"
#include "paths.h"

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

static char *pcm_path_for(const char *cache_dir, const char *file_path) {
    char *path = gtklip_pcm_cache_path(cache_dir, file_path);
    g_autofree char *dir = g_path_get_dirname(path);
    g_mkdir_with_parents(dir, 0700);
    return path;
}

static char *thumb_dir_for(const char *cache_dir, const char *file_path) {
    return gtklip_transcript_cache_dir(cache_dir, file_path);
}

/* Ten minutes of 16 kHz audio, with five seconds repeated so a word is not cut in half. */
#define GTKLIP_PCM_RATE 16000
#define GTKLIP_CHUNK_SAMPLES ((gint64)GTKLIP_PCM_RATE * 600)
#define GTKLIP_OVERLAP_SAMPLES ((gint64)GTKLIP_PCM_RATE * 5)

static void whisper_segment_free(gpointer data) {
    WhisperSegment *segment = data;
    if (segment == NULL) {
        return;
    }
    g_free(segment->text);
    g_free(segment);
}

/* TRUE and *n_samples == 0 when the file has no usable audio. The PCM file stays on disk. */
static gboolean extract_pcm_file(const char *media_path, const char *pcm_path, gint64 *n_samples, GError **error) {
    *n_samples = 0;
    char *argv[] = {"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-vn", "-i",
                    (char *)media_path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-acodec", "pcm_f32le",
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
    GStatBuf st;
    if (g_stat(pcm_path, &st) != 0 || st.st_size < (goffset)sizeof(float) || st.st_size % (goffset)sizeof(float) != 0) {
        g_unlink(pcm_path);
        return TRUE;
    }
    *n_samples = (gint64)(st.st_size / (goffset)sizeof(float));
    return TRUE;
}

static gboolean transcribe_pcm_chunks(WhisperRt *model, TranscribeRequest *request, const char *pcm_path, gint64 n_samples,
                                      double fraction_base, double fraction_span, GPtrArray **out_segments,
                                      GError **error) {
    GFile *file = g_file_new_for_path(pcm_path);
    GFileInputStream *input = g_file_read(file, request->cancellable, error);
    g_object_unref(file);
    if (input == NULL) {
        return FALSE;
    }
    GPtrArray *all = g_ptr_array_new_with_free_func(whisper_segment_free);
    gint64 cursor = 0;
    while (cursor < n_samples) {
        if (cancelled(request)) {
            g_object_unref(input);
            g_ptr_array_free(all, TRUE);
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Transcripción cancelada");
            return FALSE;
        }
        gint64 start = cursor == 0 ? 0 : cursor - GTKLIP_OVERLAP_SAMPLES;
        if (start < 0) {
            start = 0;
        }
        gint64 count = cursor + GTKLIP_CHUNK_SAMPLES - start;
        if (start + count > n_samples) {
            count = n_samples - start;
        }
        float *buffer = g_new(float, (gsize)count);
        GError *local = NULL;
        if (!g_seekable_seek(G_SEEKABLE(input), start * (goffset)sizeof(float), G_SEEK_SET, request->cancellable,
                             &local)) {
            g_free(buffer);
            g_object_unref(input);
            g_ptr_array_free(all, TRUE);
            g_propagate_error(error, local);
            return FALSE;
        }
        gsize got = 0;
        if (!g_input_stream_read_all(G_INPUT_STREAM(input), buffer, (gsize)count * sizeof(float), &got,
                                     request->cancellable, &local) ||
            got != (gsize)count * sizeof(float)) {
            g_free(buffer);
            g_object_unref(input);
            g_ptr_array_free(all, TRUE);
            if (local != NULL) {
                g_propagate_error(error, local);
            } else {
                g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_AUDIO_TRANSCRIBE, "El audio quedó incompleto al leerlo");
            }
            return FALSE;
        }
        if (cursor == 0) {
            report(request, "Transcribiendo audio…", -1.0);
        }
        GPtrArray *part = NULL;
        gboolean spoke = whisper_rt_transcribe(model, buffer, (int)count, &part, request->cancellable, &local);
        g_free(buffer);
        if (!spoke) {
            if (part != NULL) {
                g_ptr_array_free(part, TRUE);
            }
            g_object_unref(input);
            g_ptr_array_free(all, TRUE);
            g_propagate_error(error, local);
            return FALSE;
        }
        double origin = (double)start / (double)GTKLIP_PCM_RATE;
        double keep_from = (double)cursor / (double)GTKLIP_PCM_RATE;
        for (guint s = 0; s < part->len; s++) {
            WhisperSegment *segment = part->pdata[s];
            double t0 = origin + segment->t0_seconds;
            if (t0 + 0.05 < keep_from) {
                continue;
            }
            WhisperSegment *copy = g_new0(WhisperSegment, 1);
            copy->t0_seconds = t0;
            copy->t1_seconds = origin + segment->t1_seconds;
            copy->text = g_strdup(segment->text);
            g_ptr_array_add(all, copy);
        }
        g_ptr_array_free(part, TRUE);
        cursor += GTKLIP_CHUNK_SAMPLES;
        double along = (double)cursor / (double)n_samples;
        if (along > 1.0) {
            along = 1.0;
        }
        report(request, "Transcribiendo audio largo…", fraction_base + fraction_span * along);
    }
    g_object_unref(input);
    *out_segments = all;
    return TRUE;
}

static gboolean grab_thumb(const char *file_path, double seconds, const char *jpg_path) {
    g_autofree char *ss = g_strdup_printf("%.3f", seconds);
    char *argv[] = {"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-ss", ss, "-i",
                    (char *)file_path, "-frames:v", "1", "-q:v", "3", (char *)jpg_path, NULL};
    int status = 0;
    if (!g_spawn_sync(NULL, argv, NULL, G_SPAWN_SEARCH_PATH | G_SPAWN_STDOUT_TO_DEV_NULL, NULL, NULL, NULL, NULL,
                      &status, NULL)) {
        return FALSE;
    }
    return g_spawn_check_wait_status(status, NULL) && g_file_test(jpg_path, G_FILE_TEST_IS_REGULAR);
}

static gboolean transcribe_list(TranscribeRequest *request, GPtrArray *videos, GError **error) {
    if (request->models_dir == NULL) {
        request->model_missing = TRUE;
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_VOICE_MISSING,
                    "Falta models/ggml-base.bin (GTKLIP_MODEL_DIR no encontrado).");
        return FALSE;
    }
    g_autofree char *model_path = g_build_filename(request->models_dir, "ggml-base.bin", NULL);
    if (!g_file_test(model_path, G_FILE_TEST_IS_REGULAR)) {
        request->model_missing = TRUE;
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_VOICE_MISSING,
                    "Falta models/ggml-base.bin en %s. Ejecutá scripts/fetch-deps.sh.", request->models_dir);
        return FALSE;
    }

    report(request, "Cargando modelo de voz…", -1.0);
    WhisperRt *model = whisper_rt_open(model_path, error);
    if (model == NULL) {
        return FALSE;
    }

    guint total = videos->len;
    g_autofree char *first_error = NULL;
    for (guint v = 0; v < total; v++) {
        if (cancelled(request)) {
            whisper_rt_close(model);
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Transcripción cancelada");
            return FALSE;
        }
        const char *video = videos->pdata[v];
        g_autofree char *base = g_path_get_basename(video);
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
            whisper_rt_close(model);
            return FALSE;
        }
        gboolean known = stored.present && stored.fingerprinted;
        gboolean same = known && stored.size_bytes == info.size_bytes && stored.mtime_seconds == info.mtime_seconds;
        if (db_transcript_is_done(request->db, video) && (!known || same)) {
            if (!known &&
                !db_file_remember(request->db, video, info.duration_seconds, info.width, info.height, info.video_codec,
                                  info.creation_time, info.size_bytes, info.mtime_seconds, &info_error)) {
                gtklip_media_info_clear(&info);
                g_propagate_error(error, info_error);
                whisper_rt_close(model);
                return FALSE;
            }
            gtklip_media_info_clear(&info);
            g_autofree char *kept = g_strdup_printf("Audio sin cambios (%u/%u): %s", v + 1, total, base);
            report(request, kept, (double)(v + 1) / (double)total);
            request->videos_ok++;
            continue;
        }
        g_autofree char *status = g_strdup_printf("Transcribiendo (%u/%u): %s", v + 1, total, base);
        report(request, status, -1.0);

        g_autofree char *pcm_path = pcm_path_for(request->cache_dir, video);
        gint64 n_samples = 0;
        GError *local = NULL;
        if (!extract_pcm_file(video, pcm_path, &n_samples, &local)) {
            gtklip_media_info_clear(&info);
            if (first_error == NULL) {
                first_error = g_strdup(local->message);
            }
            g_clear_error(&local);
            request->videos_failed++;
            continue;
        }
        if (n_samples < 8000) {
            g_unlink(pcm_path);
            if (!db_begin(request->db, &local) || !db_delete_file_transcript(request->db, video, &local) ||
                !db_file_remember(request->db, video, info.duration_seconds, info.width, info.height, info.video_codec,
                                  info.creation_time, info.size_bytes, info.mtime_seconds, &local) ||
                !db_transcript_mark(request->db, video, "no-audio", &local) || !db_commit(request->db, &local)) {
                gtklip_media_info_clear(&info);
                db_rollback(request->db, NULL);
                g_propagate_error(error, local);
                whisper_rt_close(model);
                return FALSE;
            }
            gtklip_media_info_clear(&info);
            request->videos_ok++;
            continue;
        }

        GPtrArray *segments = NULL;
        double fraction_base = (double)v / (double)total;
        if (!transcribe_pcm_chunks(model, request, pcm_path, n_samples, fraction_base, 1.0 / (double)total, &segments,
                                   &local)) {
            g_unlink(pcm_path);
            gtklip_media_info_clear(&info);
            if (segments != NULL) {
                g_ptr_array_free(segments, TRUE);
            }
            if (cancelled(request)) {
                whisper_rt_close(model);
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
        g_unlink(pcm_path);

        g_autofree char *thumb_dir = thumb_dir_for(request->cache_dir, video);
        g_mkdir_with_parents(thumb_dir, 0700);
        if (!db_begin(request->db, &local) || !db_delete_file_transcript(request->db, video, &local) ||
            !db_file_remember(request->db, video, info.duration_seconds, info.width, info.height, info.video_codec,
                              info.creation_time, info.size_bytes, info.mtime_seconds, &local)) {
            gtklip_media_info_clear(&info);
            db_rollback(request->db, NULL);
            g_ptr_array_free(segments, TRUE);
            g_propagate_error(error, local);
            whisper_rt_close(model);
            return FALSE;
        }
        gboolean stored_ok = TRUE;
        for (guint s = 0; s < segments->len; s++) {
            WhisperSegment *segment = segments->pdata[s];
            g_autofree char *jpg = g_strdup_printf("%s/%06u.jpg", thumb_dir, s + 1);
            const char *thumb = NULL;
            if (grab_thumb(video, segment->t0_seconds, jpg)) {
                thumb = jpg;
            }
            if (!db_insert_transcript(request->db, video, segment->t0_seconds, segment->t1_seconds, segment->text,
                                      thumb, &local)) {
                stored_ok = FALSE;
                break;
            }
            request->segments++;
        }
        g_ptr_array_free(segments, TRUE);
        if (!stored_ok || !db_transcript_mark(request->db, video, "ok", &local) || !db_commit(request->db, &local)) {
            gtklip_media_info_clear(&info);
            db_rollback(request->db, NULL);
            if (first_error == NULL && local != NULL) {
                first_error = g_strdup(local->message);
            }
            g_clear_error(&local);
            request->videos_failed++;
            continue;
        }
        gtklip_media_info_clear(&info);
        request->videos_ok++;
    }

    whisper_rt_close(model);
    if (request->videos_ok == 0 && request->videos_failed > 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_AUDIO_TRANSCRIBE, "No se pudo transcribir ningún archivo. %s",
                    first_error != NULL ? first_error : "");
        return FALSE;
    }
    g_autofree char *done =
        g_strdup_printf("Audio listo: %d archivo%s, %d fragmentos. %d omitido%s.", request->videos_ok,
                        request->videos_ok == 1 ? "" : "s", request->segments, request->videos_failed,
                        request->videos_failed == 1 ? "" : "s");
    report(request, done, 1.0);
    return TRUE;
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
    gboolean ok = transcribe_list(request, videos, error);
    g_ptr_array_free(videos, TRUE);
    return ok;
}

gboolean transcribe_videos(TranscribeRequest *request, GPtrArray *videos, GError **error) {
    request->videos_ok = 0;
    request->videos_failed = 0;
    request->segments = 0;
    request->model_missing = FALSE;
    if (videos == NULL || videos->len == 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_USER, "No elegiste archivos para transcribir.");
        return FALSE;
    }
    return transcribe_list(request, videos, error);
}
