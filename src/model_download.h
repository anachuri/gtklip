#pragma once

#include "common.h"

typedef enum {
    MODELS_VISION_TEXT,
    MODELS_VOICE,
} GtklipModelKind;

/* User-writable directory where first-run models are downloaded. */
char *gtklip_models_user_dir(void);

/* TRUE when every file needed for kind already exists in user_dir (or anywhere
 * gtklip_models_dir() can find them). */
gboolean gtklip_models_ready(const char *models_dir, GtklipModelKind kind);

typedef void (*GtklipDownloadProgress)(const char *label, double fraction, gpointer user_data);
typedef void (*GtklipDownloadDone)(gboolean ok, const char *error_message, gpointer user_data);

/* Starts a background download of every missing file for kind into user_dir.
 * progress and done run on the main loop. The downloader frees itself when done fires;
 * cancel stops it and the thread is joined on free. */
typedef struct GtklipModelDownload GtklipModelDownload;

GtklipModelDownload *gtklip_model_download_start(const char *user_dir, GtklipModelKind kind,
                                                 GtklipDownloadProgress progress, GtklipDownloadDone done,
                                                 gpointer user_data);
void gtklip_model_download_cancel(GtklipModelDownload *download);
void gtklip_model_download_free(GtklipModelDownload *download);
