#pragma once

#include "common.h"

#include <stdint.h>

/* Multilingual text tower aligned to OpenAI CLIP ViT-B/32.
 * DistilBERT WordPiece + mean pooling + a 768→512 projection.
 * Queries are encoded as written: no lowercasing and no "a photo of" wrapper. */

#define MCLIP_MAX_LEN 128
#define MCLIP_HIDDEN 768

typedef struct MclipVocab MclipVocab;
typedef struct MclipText MclipText;

MclipVocab *mclip_vocab_load(const char *vocab_path, GError **error);
void mclip_vocab_free(MclipVocab *vocab);

/* Writes exactly MCLIP_MAX_LEN ids and mask values. Real tokens are [CLS] … [SEP]; the rest is pad. */
gboolean mclip_vocab_encode(MclipVocab *vocab, const char *text, int64_t *ids, int64_t *mask, GError **error);

MclipText *mclip_text_create(const char *model_path, const char *vocab_path, const char *dense_path, GError **error);
void mclip_text_free(MclipText *text);
gboolean mclip_text_embed(MclipText *text, const char *query, float *out_embed, GError **error);
