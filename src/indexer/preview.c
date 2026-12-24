#define G_LOG_DOMAIN "gtklip"
#include "indexer/preview.h"

#include "common.h"
#include "paths.h"

#include <glib/gstdio.h>

#include <string.h>
#include <sys/wait.h>

static char *tail(const char *text, gsize max_len) {
    if (text == NULL) {
        return g_strdup("");
    }
    gsize len = strlen(text);
    if (len <= max_len) {
        return g_strdup(text);
    }
    return g_strdup(text + (len - max_len));
}

char *gtklip_preview_path(const char *cache_dir, const char *file_path, double timestamp_seconds) {
    if (timestamp_seconds < 0.0) {
        timestamp_seconds = 0.0;
    }
    long long ms = (long long)(timestamp_seconds * 1000.0 + 0.5);
    g_autofree char *dir = gtklip_preview_cache_dir(cache_dir, file_path);
    g_autofree char *name = g_strdup_printf("%lld.gif", ms);
    return g_build_filename(dir, name, NULL);
}

char *gtklip_preview_ensure(const char *cache_dir, const char *file_path, double timestamp_seconds, GError **error) {
    if (cache_dir == NULL || cache_dir[0] == '\0' || file_path == NULL || file_path[0] == '\0') {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_PREVIEW, "Falta la ruta del video o de la caché");
        return NULL;
    }
    g_autofree char *path = gtklip_preview_path(cache_dir, file_path, timestamp_seconds);
    if (g_file_test(path, G_FILE_TEST_IS_REGULAR)) {
        GStatBuf st;
        if (g_stat(path, &st) == 0 && st.st_size > 0) {
            return g_steal_pointer(&path);
        }
        g_unlink(path);
    }

    g_autofree char *dir = g_path_get_dirname(path);
    if (g_mkdir_with_parents(dir, 0700) != 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo crear %s", dir);
        return NULL;
    }

    double start = timestamp_seconds < 0.0 ? 0.0 : timestamp_seconds;
    g_autofree char *start_text = g_strdup_printf("%.3f", start);
    g_autofree char *partial = g_strdup_printf("%s.part.gif", path);
    char *argv[] = {"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-ss", start_text, "-t", "2.5",
                    "-i", (char *)file_path, "-an", "-vf",
                    "fps=8,scale=320:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse", "-loop", "0",
                    partial, NULL};

    g_autofree char *stderr_buf = NULL;
    int exit_status = 0;
    GError *spawn_error = NULL;
    gboolean spawned = g_spawn_sync(NULL, argv, NULL, G_SPAWN_SEARCH_PATH, NULL, NULL, NULL, &stderr_buf, &exit_status,
                                    &spawn_error);
    if (!spawned) {
        g_unlink(partial);
        g_propagate_error(error, spawn_error);
        return NULL;
    }
    if (!WIFEXITED(exit_status) || WEXITSTATUS(exit_status) != 0) {
        g_unlink(partial);
        g_autofree char *detail = tail(stderr_buf, 400);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_PREVIEW, "ffmpeg no pudo armar el clip (%s): %s", file_path,
                    detail[0] != '\0' ? detail : "sin mensaje");
        return NULL;
    }
    if (g_rename(partial, path) != 0) {
        g_unlink(partial);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo guardar el clip en %s", path);
        return NULL;
    }
    return g_steal_pointer(&path);
}
