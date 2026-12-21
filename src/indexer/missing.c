#define G_LOG_DOMAIN "gtklip"
#include "indexer/missing.h"

#include "paths.h"

gboolean index_drop_missing(GtklipDb *db, const char *cache_dir, GError **error) {
    GPtrArray *paths = db_indexed_paths(db, error);
    if (paths == NULL) {
        return FALSE;
    }

    GPtrArray *gone = g_ptr_array_new();
    for (guint i = 0; i < paths->len; i++) {
        const char *path = paths->pdata[i];
        if (!g_file_test(path, G_FILE_TEST_IS_REGULAR)) {
            g_ptr_array_add(gone, (gpointer)path);
        }
    }
    if (gone->len == 0) {
        g_ptr_array_free(gone, TRUE);
        g_ptr_array_free(paths, TRUE);
        return TRUE;
    }

    if (!db_begin(db, error)) {
        g_ptr_array_free(gone, TRUE);
        g_ptr_array_free(paths, TRUE);
        return FALSE;
    }
    for (guint i = 0; i < gone->len; i++) {
        if (!db_delete_video(db, gone->pdata[i], error)) {
            GError *rollback_error = NULL;
            db_rollback(db, &rollback_error);
            g_clear_error(&rollback_error);
            g_ptr_array_free(gone, TRUE);
            g_ptr_array_free(paths, TRUE);
            return FALSE;
        }
    }
    if (!db_commit(db, error)) {
        g_ptr_array_free(gone, TRUE);
        g_ptr_array_free(paths, TRUE);
        return FALSE;
    }
    for (guint i = 0; i < gone->len; i++) {
        gtklip_cache_forget_video(cache_dir, gone->pdata[i]);
    }
    g_ptr_array_free(gone, TRUE);
    g_ptr_array_free(paths, TRUE);
    return TRUE;
}
