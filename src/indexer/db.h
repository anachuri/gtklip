#pragma once

#include "common.h"

typedef struct GtclipDb GtclipDb;

typedef struct {
    char *video_path;
    double timestamp_seconds;
    float *embedding;
    int embedding_dim;
    char *thumbnail_path;
} GtclipEmbedding;

GtclipDb *db_init(const char *path, GError **error);
void db_close(GtclipDb *db);

gboolean db_clear(GtclipDb *db, GError **error);
gboolean db_begin(GtclipDb *db, GError **error);
gboolean db_commit(GtclipDb *db, GError **error);
gboolean db_rollback(GtclipDb *db, GError **error);

gboolean db_insert_embedding(GtclipDb *db, const char *video_path, double timestamp_seconds,
                             const float *embedding, int embedding_dim, const char *thumbnail_path,
                             GError **error);

/* Caller owns the array and each GtclipEmbedding (free with gtclip_embedding_free). */
GPtrArray *db_get_all_embeddings(GtclipDb *db, GError **error);
void gtclip_embedding_free(GtclipEmbedding *row);

int db_frame_count(GtclipDb *db);
gboolean db_meta_set(GtclipDb *db, const char *key, const char *value, GError **error);
/* NULL if the key is missing. */
char *db_meta_get(GtclipDb *db, const char *key);
