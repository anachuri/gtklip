#pragma once

#ifndef G_LOG_DOMAIN
#define G_LOG_DOMAIN "gtklip"
#endif

#include <glib.h>

#define GTKLIP_EMBED_DIM 512
#define GTKLIP_CONTEXT_LENGTH 77
/* One frame every two seconds. Enough for short clips without hours of inference. */
#define GTKLIP_FRAME_INTERVAL 2.0

GQuark gtklip_error_quark(void);
#define GTKLIP_ERROR (gtklip_error_quark())

typedef enum {
    GTKLIP_ERR_GENERIC = 1,
    GTKLIP_ERR_CANCELLED,
    GTKLIP_ERR_USER,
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
} GtklipErrorCode;

const char *gtklip_error_user_message(const GError *error, const char *fallback);
const char *gtklip_ui_error(const char *context, const GError *error, const char *fallback);

void gtklip_l2_normalize(float *v, int n);
