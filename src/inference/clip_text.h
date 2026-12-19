#pragma once

#include "common.h"

#include <stdint.h>

typedef struct ClipTokenizer ClipTokenizer;
typedef struct ClipText ClipText;

ClipTokenizer *clip_tokenizer_create(const char *vocab_path, const char *merges_path, GError **error);
void clip_tokenizer_free(ClipTokenizer *tokenizer);

/* Writes context-length ids. Padding positions are 0 so ArgMax finds the single EOT. */
gboolean clip_tokenizer_encode(ClipTokenizer *tokenizer, const char *text, int64_t *ids, int64_t *attention_mask,
                               GError **error);

ClipText *clip_text_create(const char *model_path, const char *vocab_path, const char *merges_path, GError **error);
void clip_text_free(ClipText *text);
gboolean clip_text_embed(ClipText *text, const char *query, float *out_embed, GError **error);
