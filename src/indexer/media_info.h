#pragma once

#include "common.h"

typedef struct {
    gint64 size_bytes;
    gint64 mtime_seconds;
    double duration_seconds;
    int width;
    int height;
    char *video_codec;
    char *creation_time;
} GtklipMediaInfo;

void gtklip_media_info_clear(GtklipMediaInfo *info);

/* Stat plus ffprobe. Duration, size and codec stay empty when ffprobe cannot read them. */
gboolean gtklip_media_info_read(const char *path, GtklipMediaInfo *info, GError **error);
