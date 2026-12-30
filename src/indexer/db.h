#pragma once

#include "common.h"

typedef struct GtklipDb GtklipDb;
typedef struct sqlite3 sqlite3;

typedef struct {
    char *file_path;
    double timestamp_seconds;
    float *embedding;
    int embedding_dim;
    char *thumbnail_path;
} GtklipEmbedding;

GtklipDb *db_init(const char *path, GError **error);
void db_close(GtklipDb *db);
/* Raw handle for index maintenance modules. The caller must not close it. */
sqlite3 *db_handle(GtklipDb *db);

gboolean db_clear(GtklipDb *db, GError **error);
gboolean db_begin(GtklipDb *db, GError **error);
gboolean db_commit(GtklipDb *db, GError **error);
gboolean db_rollback(GtklipDb *db, GError **error);

gboolean db_insert_embedding(GtklipDb *db, const char *file_path, double timestamp_seconds,
                             const float *embedding, int embedding_dim, const char *thumbnail_path,
                             GError **error);
/* Drops every vision row of one file. Other files stay. */
gboolean db_delete_file_frames(GtklipDb *db, const char *file_path, GError **error);
/* Drops transcript segments, the FTS rows and transcript_state for one file. */
gboolean db_delete_file_transcript(GtklipDb *db, const char *file_path, GError **error);
/* Drops frames, transcript and the files row of one path. */
gboolean db_delete_file(GtklipDb *db, const char *file_path, GError **error);
/* Paths in files. One row per indexed video or audio. Caller frees the strings and the array. */
GPtrArray *db_indexed_paths(GtklipDb *db, GError **error);

typedef struct {
    char *file_path;
    double duration_seconds;
    int width;
    int height;
    int frame_count;
    /* "ok", "no-audio" or NULL when the file was never transcribed. */
    char *transcript_status;
    int segment_count;
} GtklipIndexRow;

void gtklip_index_row_free(GtklipIndexRow *row);
/* One row per files entry with its frame and transcript counts, for the index browser. */
GPtrArray *db_index_report(GtklipDb *db, GError **error);

/* Caller owns the array and each GtklipEmbedding (free with gtklip_embedding_free). */
GPtrArray *db_get_all_embeddings(GtklipDb *db, GError **error);
void gtklip_embedding_free(GtklipEmbedding *row);

int db_frame_count(GtklipDb *db);
int db_transcript_count(GtklipDb *db);
int db_frame_count_for(GtklipDb *db, const char *file_path);
int db_file_count(GtklipDb *db);

typedef struct {
    gboolean present;
    gboolean fingerprinted;
    gint64 size_bytes;
    gint64 mtime_seconds;
} GtklipFileId;

/* present is FALSE when the path has no files row. fingerprinted is FALSE until size and mtime are stored. */
gboolean db_file_id(GtklipDb *db, const char *file_path, GtklipFileId *out, GError **error);
gboolean db_file_remember(GtklipDb *db, const char *file_path, double duration_seconds, int width, int height,
                          const char *video_codec, const char *creation_time, gint64 size_bytes,
                          gint64 mtime_seconds, GError **error);

typedef struct {
    char *file_path;
    double t0_seconds;
    double t1_seconds;
    char *text;
    char *thumbnail_path;
    float rank;
} GtklipTranscriptHit;

void gtklip_transcript_hit_free(GtklipTranscriptHit *hit);

gboolean db_insert_transcript(GtklipDb *db, const char *file_path, double t0_seconds, double t1_seconds,
                              const char *text, const char *thumbnail_path, GError **error);
gboolean db_transcript_mark(GtklipDb *db, const char *file_path, const char *status, GError **error);
gboolean db_transcript_is_done(GtklipDb *db, const char *file_path);
/* Distinct indexed videos that have no transcript_state row yet. Caller frees the strings and the array. */
GPtrArray *db_videos_pending_transcript(GtklipDb *db, GError **error);
int db_transcript_pending_count(GtklipDb *db);
GPtrArray *db_search_transcripts(GtklipDb *db, const char *query, int limit, GError **error);

gboolean db_meta_set(GtklipDb *db, const char *key, const char *value, GError **error);
/* NULL if the key is missing. */
char *db_meta_get(GtklipDb *db, const char *key);
