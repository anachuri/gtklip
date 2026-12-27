#pragma once

#include "common.h"

typedef struct ClipVision ClipVision;

ClipVision *clip_vision_create(const char *model_path, GError **error);
void clip_vision_free(ClipVision *vision);

/* Image file -> L2-normalized embedding of GTKLIP_EMBED_DIM floats. */
gboolean clip_vision_embed_file(ClipVision *vision, const char *image_path, float *out_embed, GError **error);

/* Embeds n image files with a single ONNX Run when the model accepts a batch
   dimension. out_embed must hold n * GTKLIP_EMBED_DIM floats, one normalized
   embedding per input, in order. Falls back is the caller's job: this returns
   FALSE if the session rejects the batch shape. */
gboolean clip_vision_embed_files(ClipVision *vision, const char **image_paths, int n, float *out_embed,
                                 GError **error);
