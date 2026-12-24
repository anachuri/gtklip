#define G_LOG_DOMAIN "gtklip-test"
#include "common.h"

#include <stdio.h>
#include <string.h>

static int failed = 0;

static void check(int cond, const char *label) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", label);
        failed = 1;
    }
}

static int has_jargon(const char *msg) {
    const char *forbidden[] = {
        "ffmpeg", "ffprobe", "SQLite", "ONNX", "whisper", "fetch-deps", "GTKLIP_MODEL_DIR",
        "RGB", "canales", "input_ids", "attention_mask", "float32", "embedding",
    };
    g_autofree char *lower = g_ascii_strdown(msg, -1);
    for (gsize i = 0; i < G_N_ELEMENTS(forbidden); i++) {
        g_autofree char *needle = g_ascii_strdown(forbidden[i], -1);
        if (strstr(lower, needle) != NULL) {
            fprintf(stderr, "FAIL: UI message contains jargon '%s': %s\n", forbidden[i], msg);
            return 1;
        }
    }
    return 0;
}

int main(void) {
    const GtklipErrorCode codes[] = {
        GTKLIP_ERR_GENERIC,
        GTKLIP_ERR_MODELS_MISSING,
        GTKLIP_ERR_VOICE_MISSING,
        GTKLIP_ERR_MODEL_RUNTIME,
        GTKLIP_ERR_DB,
        GTKLIP_ERR_VIDEO_READ,
        GTKLIP_ERR_AUDIO_TRANSCRIBE,
        GTKLIP_ERR_IMAGE_READ,
        GTKLIP_ERR_PREVIEW,
        GTKLIP_ERR_CUT,
        GTKLIP_ERR_STORAGE,
        GTKLIP_ERR_SEARCH,
    };

    for (gsize i = 0; i < G_N_ELEMENTS(codes); i++) {
        GError *err = g_error_new(GTKLIP_ERROR, codes[i],
                                  "ffmpeg SQLite ONNX whisper.cpp fetch-deps.sh GTKLIP_MODEL_DIR RGB 8 bits canales");
        const char *ui = gtklip_error_user_message(err, "Error genérico.");
        check(ui != NULL && ui[0] != '\0', "non-empty UI message");
        check(!has_jargon(ui), "no technical jargon in UI message");
        g_error_free(err);
    }

    GError *user_err = g_error_new(GTKLIP_ERROR, GTKLIP_ERR_USER, "Elegí al menos un video.");
    check(g_strcmp0(gtklip_error_user_message(user_err, "fallback"), "Elegí al menos un video.") == 0,
          "user error passes through");
    g_error_free(user_err);

    GError *cancel_err = g_error_new(GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Indexado cancelado");
    check(g_strcmp0(gtklip_error_user_message(cancel_err, "fallback"), "Indexado cancelado") == 0,
          "cancelled error passes through");
    g_error_free(cancel_err);

    GError *foreign = g_error_new(G_FILE_ERROR, G_FILE_ERROR_NOENT, "No such file or directory: /tmp/foo");
    check(g_strcmp0(gtklip_error_user_message(foreign, "No se pudo usar esa imagen."), "No se pudo usar esa imagen.") == 0,
          "foreign GError uses fallback");
    g_error_free(foreign);

    check(g_strcmp0(gtklip_error_user_message(NULL, "Fallback seguro."), "Fallback seguro.") == 0,
          "NULL GError uses fallback");

    return failed;
}
