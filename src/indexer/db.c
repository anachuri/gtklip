#define G_LOG_DOMAIN "gtclip"
#include "indexer/db.h"

#include <sqlite3.h>
#include <string.h>

struct GtclipDb {
    sqlite3 *db;
    sqlite3_stmt *insert_stmt;
};

static gboolean db_fail(GtclipDb *db, int rc, GError **error) {
    g_set_error(error, GTCLIP_ERROR, rc, "SQLite: %s", sqlite3_errmsg(db->db));
    return FALSE;
}

static gboolean db_exec(GtclipDb *db, const char *sql, GError **error) {
    char *errmsg = NULL;
    int rc = sqlite3_exec(db->db, sql, NULL, NULL, &errmsg);
    if (rc != SQLITE_OK) {
        g_set_error(error, GTCLIP_ERROR, rc, "SQLite: %s", errmsg != NULL ? errmsg : sqlite3_errmsg(db->db));
        sqlite3_free(errmsg);
        return FALSE;
    }
    return TRUE;
}

GtclipDb *db_init(const char *path, GError **error) {
    g_autofree char *parent = g_path_get_dirname(path);
    if (g_mkdir_with_parents(parent, 0700) != 0) {
        g_set_error(error, GTCLIP_ERROR, 1, "No se pudo crear el directorio de datos %s", parent);
        return NULL;
    }

    GtclipDb *db = g_new0(GtclipDb, 1);
    int flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX;
    int rc = sqlite3_open_v2(path, &db->db, flags, NULL);
    if (rc != SQLITE_OK) {
        g_set_error(error, GTCLIP_ERROR, rc, "No se pudo abrir %s: %s", path,
                    db->db != NULL ? sqlite3_errmsg(db->db) : "sqlite3_open_v2");
        db_close(db);
        return NULL;
    }

    const char *schema =
        "CREATE TABLE IF NOT EXISTS frames ("
        "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "  video_path TEXT NOT NULL,"
        "  timestamp_seconds REAL NOT NULL,"
        "  embedding BLOB NOT NULL,"
        "  thumbnail_path TEXT NOT NULL"
        ");"
        "CREATE TABLE IF NOT EXISTS meta ("
        "  key TEXT PRIMARY KEY,"
        "  value TEXT NOT NULL"
        ");";
    if (!db_exec(db, schema, error)) {
        db_close(db);
        return NULL;
    }

    const char *insert_sql =
        "INSERT INTO frames (video_path, timestamp_seconds, embedding, thumbnail_path) "
        "VALUES (?, ?, ?, ?)";
    rc = sqlite3_prepare_v2(db->db, insert_sql, -1, &db->insert_stmt, NULL);
    if (rc != SQLITE_OK) {
        db_fail(db, rc, error);
        db_close(db);
        return NULL;
    }
    return db;
}

void db_close(GtclipDb *db) {
    if (db == NULL) {
        return;
    }
    if (db->insert_stmt != NULL) {
        sqlite3_finalize(db->insert_stmt);
    }
    if (db->db != NULL) {
        sqlite3_close(db->db);
    }
    g_free(db);
}

gboolean db_clear(GtclipDb *db, GError **error) {
    return db_exec(db, "DELETE FROM frames;", error);
}

gboolean db_begin(GtclipDb *db, GError **error) {
    return db_exec(db, "BEGIN IMMEDIATE;", error);
}

gboolean db_commit(GtclipDb *db, GError **error) {
    return db_exec(db, "COMMIT;", error);
}

gboolean db_rollback(GtclipDb *db, GError **error) {
    return db_exec(db, "ROLLBACK;", error);
}

gboolean db_insert_embedding(GtclipDb *db, const char *video_path, double timestamp_seconds,
                             const float *embedding, int embedding_dim, const char *thumbnail_path,
                             GError **error) {
    sqlite3_reset(db->insert_stmt);
    int rc = sqlite3_bind_text(db->insert_stmt, 1, video_path, -1, SQLITE_TRANSIENT);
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
    return TRUE;
}

void gtclip_embedding_free(GtclipEmbedding *row) {
    if (row == NULL) {
        return;
    }
    g_free(row->video_path);
    g_free(row->embedding);
    g_free(row->thumbnail_path);
    g_free(row);
}

GPtrArray *db_get_all_embeddings(GtclipDb *db, GError **error) {
    sqlite3_stmt *stmt = NULL;
    const char *sql = "SELECT video_path, timestamp_seconds, embedding, thumbnail_path FROM frames";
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
            g_set_error(error, GTCLIP_ERROR, 1, "Fila de embedding inválida en la base");
            sqlite3_finalize(stmt);
            for (guint i = 0; i < rows->len; i++) {
                gtclip_embedding_free(rows->pdata[i]);
            }
            g_ptr_array_free(rows, TRUE);
            return NULL;
        }

        GtclipEmbedding *row = g_new0(GtclipEmbedding, 1);
        row->video_path = g_strdup(video);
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
            gtclip_embedding_free(rows->pdata[i]);
        }
        g_ptr_array_free(rows, TRUE);
        return NULL;
    }
    return rows;
}

int db_frame_count(GtclipDb *db) {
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

gboolean db_meta_set(GtclipDb *db, const char *key, const char *value, GError **error) {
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

char *db_meta_get(GtclipDb *db, const char *key) {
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
