#pragma once

#include <gio/gio.h>

/* Copies the source streams from start_seconds into dest, without re-encoding.
   until_end ignores duration_seconds and keeps everything after the start.
   A failed ffmpeg does not leave the destination in place. */
gboolean gtklip_cut_copy(const char *source, const char *dest, double start_seconds, double duration_seconds,
                         gboolean until_end, GCancellable *cancel, GError **error);
