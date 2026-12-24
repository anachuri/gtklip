#define G_LOG_DOMAIN "gtklip"
#include "inference/whisper_rt.h"

#include <whisper.h>

#include <string.h>

struct WhisperRt {
    struct whisper_context *ctx;
    GCancellable *cancel;
};

static void segment_free(gpointer data) {
    WhisperSegment *segment = data;
    if (segment == NULL) {
        return;
    }
    g_free(segment->text);
    g_free(segment);
}

static void whisper_log(enum ggml_log_level level, const char *text, void *user_data) {
    (void)user_data;
    if (level <= GGML_LOG_LEVEL_WARN && text != NULL) {
        g_printerr("%s", text);
    }
}

static bool encoder_begin(struct whisper_context *ctx, struct whisper_state *state, void *user_data) {
    (void)ctx;
    (void)state;
    WhisperRt *rt = user_data;
    return rt->cancel == NULL || !g_cancellable_is_cancelled(rt->cancel);
}

WhisperRt *whisper_rt_open(const char *model_path, GError **error) {
    if (!g_file_test(model_path, G_FILE_TEST_IS_REGULAR)) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_VOICE_MISSING, "No se encontró el modelo Whisper en %s",
                    model_path);
        return NULL;
    }
    whisper_log_set(whisper_log, NULL);
    struct whisper_context_params cparams = whisper_context_default_params();
    struct whisper_context *ctx = whisper_init_from_file_with_params(model_path, cparams);
    if (ctx == NULL) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "No se pudo cargar %s", model_path);
        return NULL;
    }
    WhisperRt *rt = g_new0(WhisperRt, 1);
    rt->ctx = ctx;
    return rt;
}

void whisper_rt_close(WhisperRt *rt) {
    if (rt == NULL) {
        return;
    }
    whisper_free(rt->ctx);
    g_free(rt);
}

gboolean whisper_rt_transcribe(WhisperRt *rt, const float *samples, int n_samples, GPtrArray **out_segments,
                               GCancellable *cancel, GError **error) {
    GPtrArray *segments = g_ptr_array_new_with_free_func(segment_free);
    *out_segments = segments;
    if (n_samples < WHISPER_SAMPLE_RATE / 2) {
        return TRUE;
    }
    if (cancel != NULL && g_cancellable_is_cancelled(cancel)) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Transcripción cancelada");
        return FALSE;
    }

    struct whisper_full_params params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    int threads = (int)g_get_num_processors();
    if (threads < 1) {
        threads = 1;
    }
    params.n_threads = threads;
    params.print_progress = false;
    params.print_realtime = false;
    params.print_timestamps = false;
    params.print_special = false;
    params.language = "auto";
    params.detect_language = false;
    rt->cancel = cancel;
    params.encoder_begin_callback = encoder_begin;
    params.encoder_begin_callback_user_data = rt;

    int rc = whisper_full(rt->ctx, params, samples, n_samples);
    rt->cancel = NULL;
    if (rc != 0) {
        if (cancel != NULL && g_cancellable_is_cancelled(cancel)) {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Transcripción cancelada");
        } else {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_AUDIO_TRANSCRIBE, "whisper.cpp no pudo transcribir el audio");
        }
        return FALSE;
    }

    int n = whisper_full_n_segments(rt->ctx);
    for (int i = 0; i < n; i++) {
        const char *text = whisper_full_get_segment_text(rt->ctx, i);
        if (text == NULL) {
            continue;
        }
        while (*text == ' ' || *text == '\t' || *text == '\n') {
            text++;
        }
        if (*text == '\0') {
            continue;
        }
        WhisperSegment *segment = g_new0(WhisperSegment, 1);
        segment->t0_seconds = (double)whisper_full_get_segment_t0(rt->ctx, i) / 100.0;
        segment->t1_seconds = (double)whisper_full_get_segment_t1(rt->ctx, i) / 100.0;
        if (segment->t1_seconds < segment->t0_seconds) {
            double swap = segment->t0_seconds;
            segment->t0_seconds = segment->t1_seconds;
            segment->t1_seconds = swap;
        }
        segment->text = g_strdup(text);
        g_ptr_array_add(segments, segment);
    }
    return TRUE;
}
