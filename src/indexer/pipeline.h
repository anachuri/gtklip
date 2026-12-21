#pragma once

#include "common.h"
#include "indexer/db.h"
#include "inference/clip_vision.h"

#include <gio/gio.h>

typedef void (*IndexProgressFunc)(const char *status, double fraction, gpointer user_data);

typedef struct {
    GtclipDb *db;
    ClipVision **vision;
    const char *models_dir;
    const char *folder;
    const char *cache_dir;
    GCancellable *cancellable;
    IndexProgressFunc progress;
    gpointer progress_data;
    int videos_ok;
    int videos_failed;
    int frames_indexed;
} IndexRequest;

gboolean index_folder(IndexRequest *request, GError **error);
/* Adds or replaces vision rows for these paths. Leaves every other video and all transcripts in place. */
gboolean index_videos(IndexRequest *request, GPtrArray *videos, GError **error);
