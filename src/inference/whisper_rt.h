#pragma once

#include "common.h"

#include <gio/gio.h>

typedef struct WhisperRt WhisperRt;

typedef struct {
    double t0_seconds;
    double t1_seconds;
    char *text;
} WhisperSegment;

WhisperRt *whisper_rt_open(const char *model_path, GError **error);
void whisper_rt_close(WhisperRt *rt);

/* out_segments is a GPtrArray of WhisperSegment. Empty audio yields an empty array. */
gboolean whisper_rt_transcribe(WhisperRt *rt, const float *samples, int n_samples, GPtrArray **out_segments,
                               GCancellable *cancel, GError **error);
