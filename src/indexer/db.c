#define G_LOG_DOMAIN "gtklip"
#include "indexer/db.h"

#include <sqlite3.h>
#include <string.h>

struct GtklipDb {
    sqlite3 *db;
    sqlite3_stmt *insert_stmt;
    sqlite3_stmt *insert_transcript_stmt;
    sqlite3_stmt *ivf_dirty_stmt;
};

static const char *ivf_dirty_sql =
    "INSERT INTO meta (key, value) VALUES ('ivf_state', 'dirty') "
    "ON CONFLICT(key) DO UPDATE SET value = 'dirty'";

static gboolean db_fail(GtklipDb *db, int rc, GError **error) {
    g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_DB, "SQLite (%d): %s", rc, sqlite3_errmsg(db->db));
    return FALSE;
}

static gboolean db_exec(GtklipDb *db, const char *sql, GError **error) {
    char *errmsg = NULL;
    int rc = sqlite3_exec(db->db, sql, NULL, NULL, &errmsg);
    if (rc != SQLITE_OK) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_DB, "SQLite (%d): %s", rc,
                    errmsg != NULL ? errmsg : sqlite3_errmsg(db->db));
        sqlite3_free(errmsg);
        return FALSE;
    }
    return TRUE;
}

static gboolean db_ivf_mark_dirty(GtklipDb *db, GError **error) {
    return db_exec(db, ivf_dirty_sql, error);
}

GtklipDb *db_init(const char *path, GError **error) {
    g_autofree char *parent = g_path_get_dirname(path);
    if (g_mkdir_with_parents(parent, 0700) != 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo crear el directorio de datos %s", parent);
        return NULL;
    }

    GtklipDb *db = g_new0(GtklipDb, 1);
    int flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX;
    int rc = sqlite3_open_v2(path, &db->db, flags, NULL);
    if (rc != SQLITE_OK) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_DB, "No se pudo abrir %s (%d): %s", path, rc,
                    db->db != NULL ? sqlite3_errmsg(db->db) : "sqlite3_open_v2");
        db_close(db);
        return NULL;
    }

    if (!db_exec(db, "PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;", error)) {
        db_close(db);
        return NULL;
    }

    const char *schema =
        "CREATE TABLE IF NOT EXISTS frames ("
        "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "  file_path TEXT NOT NULL,"
        "  timestamp_seconds REAL NOT NULL,"
        "  embedding BLOB NOT NULL,"
        "  thumbnail_path TEXT NOT NULL"
        ");"
        "CREATE TABLE IF NOT EXISTS meta ("
        "  key TEXT PRIMARY KEY,"
        "  value TEXT NOT NULL"
        ");"
        "CREATE TABLE IF NOT EXISTS files ("
        "  file_path TEXT PRIMARY KEY,"
        "  duration_seconds REAL,"
        "  width INTEGER,"
        "  height INTEGER,"
        "  video_codec TEXT,"
        "  creation_time TEXT,"
        "  size_bytes INTEGER,"
        "  mtime_seconds INTEGER"
        ");"
        "CREATE TABLE IF NOT EXISTS transcript_segments ("
        "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "  file_path TEXT NOT NULL,"
        "  t0_seconds REAL NOT NULL,"
        "  t1_seconds REAL NOT NULL,"
        "  text TEXT NOT NULL,"
        "  thumbnail_path TEXT"
        ");"
        "CREATE TABLE IF NOT EXISTS transcript_state ("
        "  file_path TEXT PRIMARY KEY,"
        "  status TEXT NOT NULL"
        ");"
        "CREATE VIRTUAL TABLE IF NOT EXISTS transcript_fts USING fts5("
        "  text,"
        "  content='transcript_segments',"
        "  content_rowid='id',"
        "  tokenize='unicode61'"
        ");"
        "CREATE TRIGGER IF NOT EXISTS transcript_ai AFTER INSERT ON transcript_segments BEGIN"
        "  INSERT INTO transcript_fts(rowid, text) VALUES (new.id, new.text);"
        "END;"
        "CREATE TRIGGER IF NOT EXISTS transcript_ad AFTER DELETE ON transcript_segments BEGIN"
        "  INSERT INTO transcript_fts(transcript_fts, rowid, text) VALUES ('delete', old.id, old.text);"
        "END;"
        "CREATE INDEX IF NOT EXISTS idx_frames_file_path ON frames(file_path);"
        "CREATE INDEX IF NOT EXISTS idx_transcript_segments_file_path ON transcript_segments(file_path);"
        "CREATE TABLE IF NOT EXISTS ivf_centroids ("
        "  id INTEGER PRIMARY KEY,"
        "  vector BLOB NOT NULL"
        ");"
        "CREATE TABLE IF NOT EXISTS ivf_cells ("
        "  frame_id INTEGER PRIMARY KEY,"
        "  cell INTEGER NOT NULL"
        ");"
        "CREATE INDEX IF NOT EXISTS idx_ivf_cells_cell ON ivf_cells(cell);";
    if (!db_exec(db, schema, error)) {
        db_close(db);
        return NULL;
    }

    const char *insert_sql =
        "INSERT INTO frames (file_path, timestamp_seconds, embedding, thumbnail_path) "
        "VALUES (?, ?, ?, ?)";
    rc = sqlite3_prepare_v2(db->db, insert_sql, -1, &db->insert_stmt, NULL);
    if (rc != SQLITE_OK) {
        db_fail(db, rc, error);
        db_close(db);
        return NULL;
    }

    const char *insert_transcript_sql =
        "INSERT INTO transcript_segments (file_path, t0_seconds, t1_seconds, text, thumbnail_path) "
        "VALUES (?, ?, ?, ?, ?)";
    rc = sqlite3_prepare_v2(db->db, insert_transcript_sql, -1, &db->insert_transcript_stmt, NULL);
    if (rc != SQLITE_OK) {
        db_fail(db, rc, error);
        db_close(db);
        return NULL;
    }

    rc = sqlite3_prepare_v2(db->db, ivf_dirty_sql, -1, &db->ivf_dirty_stmt, NULL);
    if (rc != SQLITE_OK) {
        db_fail(db, rc, error);
        db_close(db);
        return NULL;
    }
    return db;
}

sqlite3 *db_handle(GtklipDb *db) {
    return db != NULL ? db->db : NULL;
}

void db_close(GtklipDb *db) {
    if (db == NULL) {
        return;
    }
    if (db->insert_stmt != NULL) {
        sqlite3_finalize(db->insert_stmt);
    }
    if (db->insert_transcript_stmt != NULL) {
        sqlite3_finalize(db->insert_transcript_stmt);
    }
    if (db->ivf_dirty_stmt != NULL) {
        sqlite3_finalize(db->ivf_dirty_stmt);
    }
    if (db->db != NULL) {
        sqlite3_close(db->db);
    }
    g_free(db);
}

gboolean db_clear(GtklipDb *db, GError **error) {
    return db_exec(db,
                   "DELETE FROM transcript_segments;"
                   "INSERT INTO transcript_fts(transcript_fts) VALUES('rebuild');"
                   "DELETE FROM transcript_state;"
                   "DELETE FROM frames;"
                   "DELETE FROM ivf_cells;"
                   "DELETE FROM ivf_centroids;"
                   "INSERT OR REPLACE INTO meta (key, value) VALUES ('ivf_state', 'dirty');"
                   "DELETE FROM files;",
                   error);
}

gboolean db_begin(GtklipDb *db, GError **error) {
    return db_exec(db, "BEGIN IMMEDIATE;", error);
}

gboolean db_commit(GtklipDb *db, GError **error) {
    return db_exec(db, "COMMIT;", error);
}

gboolean db_rollback(GtklipDb *db, GError **error) {
    return db_exec(db, "ROLLBACK;", error);
}

gboolean db_insert_embedding(GtklipDb *db, const char *file_path, double timestamp_seconds,
                             const float *embedding, int embedding_dim, const char *thumbnail_path,
                             GError **error) {
    sqlite3_reset(db->insert_stmt);
    int rc = sqlite3_bind_text(db->insert_stmt, 1, file_path, -1, SQLITE_TRANSIENT);
    if (rc == SQLITE_OK) {
        rc = sqlite3_bind_double(db->insert_stmt, 2, timestamp_seconds);
    }
    if (rc == SQLITE_OK) {
        rc = sqlite3_bind_blob(db->insert_stmt, 3, embedding, (int)(sizeof(float) * (size_t)embedding_dim),
                               SQLITE_TRANSIENT);
    }
    if (rc == SQLITE_OK) {
        rc = sqlite3_bind_text(db->insert_stmt, 4, thumbnail_path, -1, SQLITE_TRANSIENT);
    }
    if (rc != SQLITE_OK) {
        return db_fail(db, rc, error);
    }
    rc = sqlite3_step(db->insert_stmt);
    if (rc != SQLITE_DONE) {
        return db_fail(db, rc, error);
    }
    sqlite3_reset(db->ivf_dirty_stmt);
    rc = sqlite3_step(db->ivf_dirty_stmt);
    if (rc != SQLITE_DONE) {
        return db_fail(db, rc, error);
    }
    return TRUE;
}

static gboolean db_exec_path(GtklipDb *db, const char *sql, const char *file_path, GError **error) {
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db->db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        return db_fail(db, rc, error);
    }
    rc = sqlite3_bind_text(stmt, 1, file_path, -1, SQLITE_TRANSIENT);
    if (rc != SQLITE_OK) {
        sqlite3_finalize(stmt);
        return db_fail(db, rc, error);
    }
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != SQLITE_DONE) {
        return db_fail(db, rc, error);
    }
    return TRUE;
}

gboolean db_delete_file_frames(GtklipDb *db, const char *file_path, GError **error) {
    if (!db_exec_path(db, "DELETE FROM frames WHERE file_path = ?", file_path, error)) {
        return FALSE;
    }
    return db_ivf_mark_dirty(db, error);
}

gboolean db_delete_file_transcript(GtklipDb *db, const char *file_path, GError **error) {
    if (!db_exec_path(db, "DELETE FROM transcript_segments WHERE file_path = ?", file_path, error)) {
        return FALSE;
    }
    return db_exec_path(db, "DELETE FROM transcript_state WHERE file_path = ?", file_path, error);
}

gboolean db_delete_file(GtklipDb *db, const char *file_path, GError **error) {
    if (!db_delete_file_frames(db, file_path, error) || !db_delete_file_transcript(db, file_path, error)) {
        return FALSE;
    }
    return db_exec_path(db, "DELETE FROM files WHERE file_path = ?", file_path, error);
}

GPtrArray *db_indexed_paths(GtklipDb *db, GError **error) {
    sqlite3_stmt *stmt = NULL;
    const char *sql = "SELECT file_path FROM files";
    int rc = sqlite3_prepare_v2(db->db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        db_fail(db, rc, error);
        return NULL;
    }
    GPtrArray *paths = g_ptr_array_new_with_free_func(g_free);
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        const char *path = (const char *)sqlite3_column_text(stmt, 0);
        if (path != NULL && path[0] != '\0') {
            g_ptr_array_add(paths, g_strdup(path));
        }
    }
    sqlite3_finalize(stmt);
    if (rc != SQLITE_DONE) {
        db_fail(db, rc, error);
        g_ptr_array_free(paths, TRUE);
        return NULL;
    }
    return paths;
}

void gtklip_index_row_free(GtklipIndexRow *row) {
    if (row == NULL) {
        return;
    }
    g_free(row->file_path);
    g_free(row->transcript_status);
    g_free(row);
}

GPtrArray *db_index_report(GtklipDb *db, GError **error) {
    sqlite3_stmt *stmt = NULL;
    const char *sql =
        "SELECT f.file_path, COALESCE(f.duration_seconds, 0), COALESCE(f.width, 0), COALESCE(f.height, 0),"
        " (SELECT COUNT(*) FROM frames fr WHERE fr.file_path = f.file_path),"
        " ts.status,"
        " (SELECT COUNT(*) FROM transcript_segments s WHERE s.file_path = f.file_path)"
        " FROM files f LEFT JOIN transcript_state ts ON ts.file_path = f.file_path"
        " ORDER BY f.file_path";
    int rc = sqlite3_prepare_v2(db->db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        db_fail(db, rc, error);
        return NULL;
    }
    GPtrArray *rows = g_ptr_array_new_with_free_func((GDestroyNotify)gtklip_index_row_free);
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        GtklipIndexRow *row = g_new0(GtklipIndexRow, 1);
        const char *path = (const char *)sqlite3_column_text(stmt, 0);
        row->file_path = g_strdup(path != NULL ? path : "");
        row->duration_seconds = sqlite3_column_double(stmt, 1);
        row->width = sqlite3_column_int(stmt, 2);
        row->height = sqlite3_column_int(stmt, 3);
        row->frame_count = sqlite3_column_int(stmt, 4);
        const char *status = (const char *)sqlite3_column_text(stmt, 5);
        row->transcript_status = status != NULL ? g_strdup(status) : NULL;
        row->segment_count = sqlite3_column_int(stmt, 6);
        g_ptr_array_add(rows, row);
    }
    sqlite3_finalize(stmt);
    if (rc != SQLITE_DONE) {
        db_fail(db, rc, error);
        g_ptr_array_free(rows, TRUE);
        return NULL;
    }
    return rows;
}

void gtklip_embedding_free(GtklipEmbedding *row) {
    if (row == NULL) {
        return;
    }
    g_free(row->file_path);
    g_free(row->embedding);
    g_free(row->thumbnail_path);
    g_free(row);
}

GPtrArray *db_get_all_embeddings(GtklipDb *db, GError **error) {
    sqlite3_stmt *stmt = NULL;
    const char *sql = "SELECT file_path, timestamp_seconds, embedding, thumbnail_path FROM frames";
    int rc = sqlite3_prepare_v2(db->db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        db_fail(db, rc, error);
        return NULL;
    }

    GPtrArray *rows = g_ptr_array_new();
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        const char *video = (const char *)sqlite3_column_text(stmt, 0);
        const char *thumb = (const char *)sqlite3_column_text(stmt, 3);
        const void *blob = sqlite3_column_blob(stmt, 2);
        int nbytes = sqlite3_column_bytes(stmt, 2);
        if (video == NULL || thumb == NULL || blob == NULL || nbytes <= 0 ||
            (nbytes % (int)sizeof(float)) != 0) {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_DB, "Fila de embedding inválida en la base");
            sqlite3_finalize(stmt);
            for (guint i = 0; i < rows->len; i++) {
                gtklip_embedding_free(rows->pdata[i]);
            }
            g_ptr_array_free(rows, TRUE);
            return NULL;
        }

        GtklipEmbedding *row = g_new0(GtklipEmbedding, 1);
        row->file_path = g_strdup(video);
        row->timestamp_seconds = sqlite3_column_double(stmt, 1);
        row->embedding_dim = nbytes / (int)sizeof(float);
        row->embedding = g_memdup2(blob, (gsize)nbytes);
        row->thumbnail_path = g_strdup(thumb);
        g_ptr_array_add(rows, row);
    }

    sqlite3_finalize(stmt);
    if (rc != SQLITE_DONE) {
        db_fail(db, rc, error);
        for (guint i = 0; i < rows->len; i++) {
            gtklip_embedding_free(rows->pdata[i]);
        }
        g_ptr_array_free(rows, TRUE);
        return NULL;
    }
    return rows;
}

int db_transcript_count(GtklipDb *db) {
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db->db, "SELECT COUNT(*) FROM transcript_segments", -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        return 0;
    }
    int count = 0;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        count = sqlite3_column_int(stmt, 0);
    }
    sqlite3_finalize(stmt);
    return count;
}

int db_frame_count(GtklipDb *db) {
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db->db, "SELECT COUNT(*) FROM frames", -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        return 0;
    }
    int count = 0;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        count = sqlite3_column_int(stmt, 0);
    }
    sqlite3_finalize(stmt);
    return count;
}

int db_file_count(GtklipDb *db) {
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db->db, "SELECT COUNT(*) FROM files", -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        return 0;
    }
    int count = 0;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        count = sqlite3_column_int(stmt, 0);
    }
    sqlite3_finalize(stmt);
    return count;
}

gboolean db_meta_set(GtklipDb *db, const char *key, const char *value, GError **error) {
    sqlite3_stmt *stmt = NULL;
    const char *sql = "INSERT INTO meta (key, value) VALUES (?, ?) "
                      "ON CONFLICT(key) DO UPDATE SET value = excluded.value";
    int rc = sqlite3_prepare_v2(db->db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        return db_fail(db, rc, error);
    }
    sqlite3_bind_text(stmt, 1, key, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, value, -1, SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != SQLITE_DONE) {
        return db_fail(db, rc, error);
    }
    return TRUE;
}

char *db_meta_get(GtklipDb *db, const char *key) {
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db->db, "SELECT value FROM meta WHERE key = ?", -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        return NULL;
    }
    sqlite3_bind_text(stmt, 1, key, -1, SQLITE_TRANSIENT);
    char *value = NULL;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        const char *text = (const char *)sqlite3_column_text(stmt, 0);
        if (text != NULL) {
            value = g_strdup(text);
        }
    }
    sqlite3_finalize(stmt);
    return value;
}

void gtklip_transcript_hit_free(GtklipTranscriptHit *hit) {
    if (hit == NULL) {
        return;
    }
    g_free(hit->file_path);
    g_free(hit->text);
    g_free(hit->thumbnail_path);
    g_free(hit);
}

static char *fts_match_query(const char *query) {
    GString *out = g_string_new(NULL);
    GString *token = g_string_new(NULL);
    const char *p = query != NULL ? query : "";
    while (*p != '\0') {
        gunichar cp = g_utf8_get_char_validated(p, -1);
        if (cp == (gunichar)-1 || cp == (gunichar)-2) {
            p++;
            continue;
        }
        const char *next = g_utf8_next_char(p);
        if (g_unichar_isalnum(cp)) {
            g_string_append_len(token, p, (gssize)(next - p));
        } else if (token->len > 0) {
            if (out->len > 0) {
                g_string_append_c(out, ' ');
            }
            g_string_append_c(out, '"');
            g_string_append_len(out, token->str, (gssize)token->len);
            g_string_append_c(out, '"');
            g_string_truncate(token, 0);
        }
        p = next;
    }
    if (token->len > 0) {
        if (out->len > 0) {
            g_string_append_c(out, ' ');
        }
        g_string_append_c(out, '"');
        g_string_append_len(out, token->str, (gssize)token->len);
        g_string_append_c(out, '"');
    }
    g_string_free(token, TRUE);
    if (out->len == 0) {
        g_string_free(out, TRUE);
        return NULL;
    }
    return g_string_free(out, FALSE);
}

gboolean db_insert_transcript(GtklipDb *db, const char *file_path, double t0_seconds, double t1_seconds,
                              const char *text, const char *thumbnail_path, GError **error) {
    sqlite3_stmt *stmt = db->insert_transcript_stmt;
    sqlite3_reset(stmt);
    sqlite3_clear_bindings(stmt);
    int rc = sqlite3_bind_text(stmt, 1, file_path, -1, SQLITE_TRANSIENT);
    if (rc == SQLITE_OK) {
        rc = sqlite3_bind_double(stmt, 2, t0_seconds);
    }
    if (rc == SQLITE_OK) {
        rc = sqlite3_bind_double(stmt, 3, t1_seconds);
    }
    if (rc == SQLITE_OK) {
        rc = sqlite3_bind_text(stmt, 4, text, -1, SQLITE_TRANSIENT);
    }
    if (rc == SQLITE_OK) {
        if (thumbnail_path != NULL) {
            rc = sqlite3_bind_text(stmt, 5, thumbnail_path, -1, SQLITE_TRANSIENT);
        } else {
            rc = sqlite3_bind_null(stmt, 5);
        }
    }
    if (rc != SQLITE_OK) {
        return db_fail(db, rc, error);
    }
    rc = sqlite3_step(stmt);
    if (rc != SQLITE_DONE) {
        return db_fail(db, rc, error);
    }
    return TRUE;
}

gboolean db_transcript_mark(GtklipDb *db, const char *file_path, const char *status, GError **error) {
    sqlite3_stmt *stmt = NULL;
    const char *sql = "INSERT INTO transcript_state (file_path, status) VALUES (?, ?) "
                      "ON CONFLICT(file_path) DO UPDATE SET status = excluded.status";
    int rc = sqlite3_prepare_v2(db->db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        return db_fail(db, rc, error);
    }
    sqlite3_bind_text(stmt, 1, file_path, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, status, -1, SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != SQLITE_DONE) {
        return db_fail(db, rc, error);
    }
    return TRUE;
}

gboolean db_transcript_is_done(GtklipDb *db, const char *file_path) {
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db->db, "SELECT 1 FROM transcript_state WHERE file_path = ?", -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        return FALSE;
    }
    sqlite3_bind_text(stmt, 1, file_path, -1, SQLITE_TRANSIENT);
    gboolean done = sqlite3_step(stmt) == SQLITE_ROW;
    sqlite3_finalize(stmt);
    return done;
}

GPtrArray *db_videos_pending_transcript(GtklipDb *db, GError **error) {
    sqlite3_stmt *stmt = NULL;
    const char *sql = "SELECT DISTINCT file_path FROM frames "
                      "WHERE file_path NOT IN (SELECT file_path FROM transcript_state) "
                      "ORDER BY file_path";
    int rc = sqlite3_prepare_v2(db->db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        db_fail(db, rc, error);
        return NULL;
    }
    GPtrArray *paths = g_ptr_array_new_with_free_func(g_free);
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        const char *path = (const char *)sqlite3_column_text(stmt, 0);
        if (path != NULL) {
            g_ptr_array_add(paths, g_strdup(path));
        }
    }
    sqlite3_finalize(stmt);
    if (rc != SQLITE_DONE) {
        db_fail(db, rc, error);
        g_ptr_array_free(paths, TRUE);
        return NULL;
    }
    return paths;
}

int db_transcript_pending_count(GtklipDb *db) {
    sqlite3_stmt *stmt = NULL;
    const char *sql = "SELECT COUNT(*) FROM (SELECT DISTINCT file_path FROM frames "
                      "WHERE file_path NOT IN (SELECT file_path FROM transcript_state))";
    int rc = sqlite3_prepare_v2(db->db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        return 0;
    }
    int count = 0;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        count = sqlite3_column_int(stmt, 0);
    }
    sqlite3_finalize(stmt);
    return count;
}

GPtrArray *db_search_transcripts(GtklipDb *db, const char *query, int limit, GError **error) {
    GPtrArray *hits = g_ptr_array_new_with_free_func((GDestroyNotify)gtklip_transcript_hit_free);
    g_autofree char *match = fts_match_query(query);
    if (match == NULL) {
        return hits;
    }
    if (limit <= 0) {
        limit = 24;
    }
    sqlite3_stmt *stmt = NULL;
    const char *sql = "SELECT s.file_path, s.t0_seconds, s.t1_seconds, s.text, s.thumbnail_path, "
                      "bm25(transcript_fts) "
                      "FROM transcript_fts JOIN transcript_segments s ON s.id = transcript_fts.rowid "
                      "WHERE transcript_fts MATCH ? "
                      "ORDER BY bm25(transcript_fts) "
                      "LIMIT ?";
    int rc = sqlite3_prepare_v2(db->db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        db_fail(db, rc, error);
        g_ptr_array_free(hits, TRUE);
        return NULL;
    }
    sqlite3_bind_text(stmt, 1, match, -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 2, limit);
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        GtklipTranscriptHit *hit = g_new0(GtklipTranscriptHit, 1);
        const char *path = (const char *)sqlite3_column_text(stmt, 0);
        const char *text = (const char *)sqlite3_column_text(stmt, 3);
        const char *thumb = (const char *)sqlite3_column_text(stmt, 4);
        hit->file_path = g_strdup(path != NULL ? path : "");
        hit->t0_seconds = sqlite3_column_double(stmt, 1);
        hit->t1_seconds = sqlite3_column_double(stmt, 2);
        hit->text = g_strdup(text != NULL ? text : "");
        hit->thumbnail_path = thumb != NULL ? g_strdup(thumb) : NULL;
        hit->rank = (float)(-sqlite3_column_double(stmt, 5));
        g_ptr_array_add(hits, hit);
    }
    sqlite3_finalize(stmt);
    if (rc != SQLITE_DONE) {
        db_fail(db, rc, error);
        g_ptr_array_free(hits, TRUE);
        return NULL;
    }
    return hits;
}

int db_frame_count_for(GtklipDb *db, const char *file_path) {
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db->db, "SELECT COUNT(*) FROM frames WHERE file_path = ?", -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        return 0;
    }
    sqlite3_bind_text(stmt, 1, file_path, -1, SQLITE_TRANSIENT);
    int count = 0;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        count = sqlite3_column_int(stmt, 0);
    }
    sqlite3_finalize(stmt);
    return count;
}

gboolean db_file_id(GtklipDb *db, const char *file_path, GtklipFileId *out, GError **error) {
    out->present = FALSE;
    out->fingerprinted = FALSE;
    out->size_bytes = 0;
    out->mtime_seconds = 0;
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db->db, "SELECT size_bytes, mtime_seconds FROM files WHERE file_path = ?", -1, &stmt,
                                NULL);
    if (rc != SQLITE_OK) {
        return db_fail(db, rc, error);
    }
    sqlite3_bind_text(stmt, 1, file_path, -1, SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    if (rc == SQLITE_ROW) {
        out->present = TRUE;
        if (sqlite3_column_type(stmt, 0) != SQLITE_NULL && sqlite3_column_type(stmt, 1) != SQLITE_NULL) {
            out->fingerprinted = TRUE;
            out->size_bytes = sqlite3_column_int64(stmt, 0);
            out->mtime_seconds = sqlite3_column_int64(stmt, 1);
        }
        rc = SQLITE_DONE;
    }
    sqlite3_finalize(stmt);
    if (rc != SQLITE_DONE) {
        return db_fail(db, rc, error);
    }
    return TRUE;
}

gboolean db_file_remember(GtklipDb *db, const char *file_path, double duration_seconds, int width, int height,
                            const char *video_codec, const char *creation_time, gint64 size_bytes, gint64 mtime_seconds,
                            GError **error) {
    sqlite3_stmt *stmt = NULL;
    const char *sql = "INSERT INTO files (file_path, duration_seconds, width, height, video_codec, creation_time, "
                      "size_bytes, mtime_seconds) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                      "ON CONFLICT(file_path) DO UPDATE SET duration_seconds = excluded.duration_seconds, "
                      "width = excluded.width, height = excluded.height, video_codec = excluded.video_codec, "
                      "creation_time = excluded.creation_time, size_bytes = excluded.size_bytes, "
                      "mtime_seconds = excluded.mtime_seconds";
    int rc = sqlite3_prepare_v2(db->db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        return db_fail(db, rc, error);
    }
    sqlite3_bind_text(stmt, 1, file_path, -1, SQLITE_TRANSIENT);
    if (duration_seconds >= 0.0) {
        sqlite3_bind_double(stmt, 2, duration_seconds);
    } else {
        sqlite3_bind_null(stmt, 2);
    }
    if (width > 0) {
        sqlite3_bind_int(stmt, 3, width);
    } else {
        sqlite3_bind_null(stmt, 3);
    }
    if (height > 0) {
        sqlite3_bind_int(stmt, 4, height);
    } else {
        sqlite3_bind_null(stmt, 4);
    }
    if (video_codec != NULL) {
        sqlite3_bind_text(stmt, 5, video_codec, -1, SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 5);
    }
    if (creation_time != NULL) {
        sqlite3_bind_text(stmt, 6, creation_time, -1, SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 6);
    }
    sqlite3_bind_int64(stmt, 7, (sqlite3_int64)size_bytes);
    sqlite3_bind_int64(stmt, 8, (sqlite3_int64)mtime_seconds);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != SQLITE_DONE) {
        return db_fail(db, rc, error);
    }
    return TRUE;
}
