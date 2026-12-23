#pragma once

#include "common.h"
#include "indexer/db.h"
#include "inference/mclip_text.h"

typedef struct {
    char *file_path;
    double timestamp_seconds;
    char *thumbnail_path;
    char *quote;
    float score;
} SearchHit;

void search_hit_free(SearchHit *hit);

/* Hits are ordered by descending cosine similarity. The array does not own them. */
GPtrArray *search_by_embedding(const float *query_embed, GtklipDb *db, int limit, GError **error);
GPtrArray *search_query(MclipText *text, GtklipDb *db, const char *query, int limit, GError **error);

/* Spoken words only, ordered by FTS5 rank. */
GPtrArray *search_transcript(GtklipDb *db, const char *query, int limit, GError **error);

/* Transcript matches first, then visual matches. text may be NULL to search only the transcript. */
GPtrArray *search_all(MclipText *text, GtklipDb *db, const char *query, int limit, GError **error);
