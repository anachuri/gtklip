#pragma once

#include "common.h"

typedef struct ClipVision ClipVision;

ClipVision *clip_vision_create(const char *model_path, GError **error);
void clip_vision_free(ClipVision *vision);

/* Image file -> L2-normalized embedding of GTKLIP_EMBED_DIM floats. */
gboolean clip_vision_embed_file(ClipVision *vision, const char *image_path, float *out_embed, GError **error);
