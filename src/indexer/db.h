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
/* Drops every vision row of one video. Other videos stay. */
gboolean db_delete_video_frames(GtclipDb *db, const char *video_path, GError **error);
/* Drops transcript segments, the FTS rows and transcript_state for one video. */
gboolean db_delete_video_transcript(GtclipDb *db, const char *video_path, GError **error);

/* Caller owns the array and each GtclipEmbedding (free with gtclip_embedding_free). */
GPtrArray *db_get_all_embeddings(GtclipDb *db, GError **error);
void gtclip_embedding_free(GtclipEmbedding *row);

int db_frame_count(GtclipDb *db);

typedef struct {
    char *video_path;
    double t0_seconds;
    double t1_seconds;
    char *text;
    char *thumbnail_path;
    float rank;
} GtclipTranscriptHit;

void gtclip_transcript_hit_free(GtclipTranscriptHit *hit);

gboolean db_insert_transcript(GtclipDb *db, const char *video_path, double t0_seconds, double t1_seconds,
                              const char *text, const char *thumbnail_path, GError **error);
gboolean db_transcript_mark(GtclipDb *db, const char *video_path, const char *status, GError **error);
gboolean db_transcript_is_done(GtclipDb *db, const char *video_path);
/* Distinct indexed videos that have no transcript_state row yet. Caller frees the strings and the array. */
GPtrArray *db_videos_pending_transcript(GtclipDb *db, GError **error);
int db_transcript_pending_count(GtclipDb *db);
GPtrArray *db_search_transcripts(GtclipDb *db, const char *query, int limit, GError **error);

gboolean db_meta_set(GtclipDb *db, const char *key, const char *value, GError **error);
/* NULL if the key is missing. */
char *db_meta_get(GtclipDb *db, const char *key);
