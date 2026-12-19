#pragma once

#include "common.h"

#include <onnxruntime_c_api.h>
#include <stddef.h>
#include <stdint.h>

typedef struct OrtModel OrtModel;

typedef struct {
    const char *name;
    void *data;
    size_t nbytes;
    int64_t shape[4];
    size_t rank;
    ONNXTensorElementDataType type;
} OrtFeed;

OrtModel *ort_model_load(const char *path, GError **error);
void ort_model_free(OrtModel *model);

size_t ort_model_input_count(const OrtModel *model);
const char *ort_model_input_name(const OrtModel *model, size_t index);
gboolean ort_model_has_input(const OrtModel *model, const char *name);

/* Static dims are positive. A dynamic axis is -1. */
gboolean ort_model_input_shape(const OrtModel *model, const char *name, int64_t dims[4], size_t *rank,
                               GError **error);

/* Runs the session and copies the projected embedding (512 floats). */
gboolean ort_model_embed(OrtModel *model, const OrtFeed *feeds, size_t n_feeds, float *out_embed,
                         GError **error);

/* Copies the primary float output, whatever its shape (caller frees *out_data). */
gboolean ort_model_run_primary(OrtModel *model, const OrtFeed *feeds, size_t n_feeds, float **out_data,
                               int64_t dims[4], size_t *rank, GError **error);
