#pragma once

#include "common.h"
#include "indexer/db.h"
#include "indexer/pipeline.h"

typedef struct {
    GtclipDb *db;
    const char *models_dir;
    const char *cache_dir;
    GCancellable *cancellable;
    IndexProgressFunc progress;
    gpointer progress_data;
    int videos_ok;
    int videos_failed;
    int segments;
    gboolean model_missing;
} TranscribeRequest;

/* Transcribes indexed videos that do not have a transcript yet. Does not touch frame embeddings. */
gboolean transcribe_indexed(TranscribeRequest *request, GError **error);
/* Transcribes exactly these videos and replaces any previous transcript. Does not touch frames. */
gboolean transcribe_videos(TranscribeRequest *request, GPtrArray *videos, GError **error);
