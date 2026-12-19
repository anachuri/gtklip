#define G_LOG_DOMAIN "gtclip"
#include "paths.h"

#include "common.h"

static gboolean dir_has_vision_model(const char *dir) {
    if (dir == NULL || dir[0] == '\0') {
        return FALSE;
    }
    g_autofree char *path = g_build_filename(dir, "clip-vision.onnx", NULL);
    return g_file_test(path, G_FILE_TEST_IS_REGULAR);
}

char *gtclip_models_dir(void) {
    const char *env = g_getenv("GTCLIP_MODEL_DIR");
    if (dir_has_vision_model(env)) {
        return g_strdup(env);
    }

    if (dir_has_vision_model("models")) {
        return g_canonicalize_filename("models", NULL);
    }

    g_autofree char *exe = g_file_read_link("/proc/self/exe", NULL);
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

char *gtclip_db_path(void) {
    const char *env = g_getenv("GTCLIP_DB");
    if (env != NULL && env[0] != '\0') {
        return g_strdup(env);
    }
    return g_build_filename(g_get_user_data_dir(), "gtclip", "index.sqlite", NULL);
}

char *gtclip_cache_dir(void) {
    const char *env = g_getenv("GTCLIP_CACHE");
    if (env != NULL && env[0] != '\0') {
        return g_strdup(env);
    }
    return g_build_filename(g_get_user_cache_dir(), "gtclip", NULL);
}
