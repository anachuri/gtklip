#pragma once

#include "common.h"

typedef struct {
    char *image_path;
    double timestamp_seconds;
} GtklipFrame;

void gtklip_frame_free(GtklipFrame *frame);

/* Keep the first frame, each scene cut, and another frame when the previous
 * kept one is already interval_seconds old. Images are scaled so the short side
 * covers 224px and then center-cropped to 224x224 (CLIP ViT-B/32 preprocessing).
 * out_frames is a GPtrArray of GtklipFrame. */
gboolean frame_extractor_extract(const char *video_path, const char *out_dir, double interval_seconds,
                                 GPtrArray **out_frames, GError **error);
