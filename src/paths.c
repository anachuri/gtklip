#define G_LOG_DOMAIN "gtklip"
#include "paths.h"

#include "common.h"

#include <glib/gstdio.h>

#ifdef G_OS_WIN32
#include <windows.h>
#endif

static gboolean dir_has_vision_model(const char *dir) {
    if (dir == NULL || dir[0] == '\0') {
        return FALSE;
    }
    g_autofree char *path = g_build_filename(dir, "clip-vision.onnx", NULL);
    return g_file_test(path, G_FILE_TEST_IS_REGULAR);
}

char *gtklip_models_dir(void) {
    const char *env = g_getenv("GTKLIP_MODEL_DIR");
    if (dir_has_vision_model(env)) {
        return g_strdup(env);
    }

    if (dir_has_vision_model("models")) {
        return g_canonicalize_filename("models", NULL);
    }

    /* Models downloaded by the first-run assistant land in the user data dir. */
    g_autofree char *user_models = g_build_filename(g_get_user_data_dir(), "gtklip", "models", NULL);
    if (dir_has_vision_model(user_models)) {
        return g_steal_pointer(&user_models);
    }

    g_autofree char *exe = NULL;
#ifdef G_OS_WIN32
    wchar_t wexe[MAX_PATH];
    DWORD exe_len = GetModuleFileNameW(NULL, wexe, MAX_PATH);
    if (exe_len > 0 && exe_len < MAX_PATH) {
        exe = g_utf16_to_utf8(wexe, -1, NULL, NULL, NULL);
    }
#else
    exe = g_file_read_link("/proc/self/exe", NULL);
#endif
    if (exe != NULL) {
        g_autofree char *exe_dir = g_path_get_dirname(exe);
        g_autofree char *sibling = g_build_filename(exe_dir, "..", "models", NULL);
        g_autofree char *sibling_real = g_canonicalize_filename(sibling, NULL);
        if (dir_has_vision_model(sibling_real)) {
            return g_steal_pointer(&sibling_real);
        }
        g_autofree char *beside = g_build_filename(exe_dir, "models", NULL);
        if (dir_has_vision_model(beside)) {
            return g_steal_pointer(&beside);
        }
    }

    return NULL;
}

char *gtklip_models_user_dir(void) {
    return g_build_filename(g_get_user_data_dir(), "gtklip", "models", NULL);
}

char *gtklip_db_path(void) {
    const char *env = g_getenv("GTKLIP_DB");
    if (env != NULL && env[0] != '\0') {
        return g_strdup(env);
    }
    return g_build_filename(g_get_user_data_dir(), "gtklip", "index.sqlite", NULL);
}

char *gtklip_cache_dir(void) {
    const char *env = g_getenv("GTKLIP_CACHE");
    if (env != NULL && env[0] != '\0') {
        return g_strdup(env);
    }
    return g_build_filename(g_get_user_cache_dir(), "gtklip", NULL);
}

static char *cache_leaf(const char *file_path) {
    g_autofree char *base = g_path_get_basename(file_path);
    for (char *p = base; p != NULL && *p != '\0'; p++) {
        if (*p == '/' || *p == '\\') {
            *p = '_';
        }
    }
    return g_strdup_printf("%08x_%s", g_str_hash(file_path), base != NULL ? base : "archivo");
}

char *gtklip_frame_cache_dir(const char *cache_dir, const char *file_path) {
    g_autofree char *leaf = cache_leaf(file_path);
    return g_build_filename(cache_dir, "frames", leaf, NULL);
}

char *gtklip_transcript_cache_dir(const char *cache_dir, const char *file_path) {
    g_autofree char *leaf = cache_leaf(file_path);
    return g_build_filename(cache_dir, "transcripts", leaf, NULL);
}

char *gtklip_pcm_cache_path(const char *cache_dir, const char *file_path) {
    g_autofree char *leaf = cache_leaf(file_path);
    g_autofree char *name = g_strdup_printf("%s.f32", leaf);
    return g_build_filename(cache_dir, "audio", name, NULL);
}

char *gtklip_preview_cache_dir(const char *cache_dir, const char *file_path) {
    g_autofree char *leaf = cache_leaf(file_path);
    return g_build_filename(cache_dir, "previews", leaf, NULL);
}

static void rm_rf(const char *path) {
    if (path == NULL || !g_file_test(path, G_FILE_TEST_EXISTS)) {
        return;
    }
    if (g_file_test(path, G_FILE_TEST_IS_DIR) && !g_file_test(path, G_FILE_TEST_IS_SYMLINK)) {
        GDir *dir = g_dir_open(path, 0, NULL);
        if (dir != NULL) {
            const char *name = NULL;
            while ((name = g_dir_read_name(dir)) != NULL) {
                g_autofree char *child = g_build_filename(path, name, NULL);
                rm_rf(child);
            }
            g_dir_close(dir);
        }
        g_rmdir(path);
    } else {
        g_unlink(path);
    }
}

void gtklip_cache_forget_file(const char *cache_dir, const char *file_path) {
    if (cache_dir == NULL || cache_dir[0] == '\0' || file_path == NULL || file_path[0] == '\0') {
        return;
    }
    g_autofree char *frames = gtklip_frame_cache_dir(cache_dir, file_path);
    g_autofree char *transcripts = gtklip_transcript_cache_dir(cache_dir, file_path);
    g_autofree char *previews = gtklip_preview_cache_dir(cache_dir, file_path);
    g_autofree char *pcm = gtklip_pcm_cache_path(cache_dir, file_path);
    rm_rf(frames);
    rm_rf(transcripts);
    rm_rf(previews);
    rm_rf(pcm);
}
