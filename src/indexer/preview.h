#pragma once

#include <glib.h>

/* 2.5 s starting at timestamp_seconds, 320 px wide, 8 fps, no audio, looping GIF.
 * The path is under cache_dir and is stable for the same file and timestamp. */
char *gtklip_preview_path(const char *cache_dir, const char *file_path, double timestamp_seconds);

/* Returns that path, creating the GIF when it is missing. A failed ffmpeg does not leave a partial file. */
char *gtklip_preview_ensure(const char *cache_dir, const char *file_path, double timestamp_seconds, GError **error);
