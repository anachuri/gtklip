#include "indexer/db.h"

#include <glib/gstdio.h>
#include <stdio.h>

static int fails = 0;

static void check(int cond, const char *message) {
    if (!cond) {
        fprintf(stderr, "FAIL %s\n", message);
        fails++;
    }
}

int main(void) {
    g_autofree char *dir = g_dir_make_tmp("gtclip-db-XXXXXX", NULL);
    check(dir != NULL, "temp dir");
    if (dir == NULL) {
        return 1;
    }
    g_autofree char *path = g_build_filename(dir, "index.sqlite", NULL);
    GError *error = NULL;
    GtclipDb *db = db_init(path, &error);
    check(db != NULL, error != NULL ? error->message : "db_init");
    if (db == NULL) {
        return 1;
    }

    float a[4] = {1.f, 0.f, 0.f, 0.5f};
    float b[4] = {0.f, 1.f, 0.f, -0.25f};
    check(db_insert_embedding(db, "/tmp/a.mp4", 1.5, a, 4, "/tmp/a.jpg", &error), "insert a");
    check(db_insert_embedding(db, "/tmp/b.mp4", 8.0, b, 4, "/tmp/b.jpg", &error), "insert b");
    check(db_frame_count(db) == 2, "count");
    check(db_meta_set(db, "folder", "/videos", &error), "meta set");
    g_autofree char *folder = db_meta_get(db, "folder");
    check(g_strcmp0(folder, "/videos") == 0, "meta get");

    GPtrArray *rows = db_get_all_embeddings(db, &error);
    check(rows != NULL && rows->len == 2, "get all");
    if (rows != NULL && rows->len == 2) {
        GtclipEmbedding *row = rows->pdata[0];
        check(g_strcmp0(row->video_path, "/tmp/a.mp4") == 0, "path");
        check(row->timestamp_seconds == 1.5, "timestamp");
        check(row->embedding_dim == 4, "dim");
        check(row->embedding[0] == 1.f && row->embedding[3] == 0.5f, "values");
        check(g_strcmp0(row->thumbnail_path, "/tmp/a.jpg") == 0, "thumb");
        for (guint i = 0; i < rows->len; i++) {
            gtclip_embedding_free(rows->pdata[i]);
        }
        g_ptr_array_free(rows, TRUE);
    }

    check(db_clear(db, &error), "clear");
    check(db_frame_count(db) == 0, "count after clear");
    db_close(db);
    g_unlink(path);
    g_rmdir(dir);
    if (error != NULL) {
        fprintf(stderr, "error: %s\n", error->message);
        g_error_free(error);
        return 1;
    }
    if (fails != 0) {
        return 1;
    }
    printf("db ok\n");
    return 0;
}
