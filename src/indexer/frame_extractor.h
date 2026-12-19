#pragma once

#include "common.h"

typedef struct {
    char *image_path;
    double timestamp_seconds;
} GtclipFrame;

void gtclip_frame_free(GtclipFrame *frame);

/* Extract one JPEG every interval_seconds. Images are scaled so the short side
 * covers 224px and then center-cropped to 224x224 (CLIP ViT-B/32 preprocessing).
 * out_frames is a GPtrArray of GtclipFrame. */
gboolean frame_extractor_extract(const char *video_path, const char *out_dir, double interval_seconds,
                                 GPtrArray **out_frames, GError **error);
