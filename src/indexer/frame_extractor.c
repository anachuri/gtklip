#define G_LOG_DOMAIN "gtklip"
#include "indexer/frame_extractor.h"

#include <string.h>

void gtklip_frame_free(GtklipFrame *frame) {
    if (frame == NULL) {
        return;
    }
    g_free(frame->image_path);
    g_free(frame);
}

static int cmp_path(gconstpointer a, gconstpointer b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return g_strcmp0(sa, sb);
}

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

gboolean frame_extractor_extract(const char *file_path, const char *out_dir, double interval_seconds,
                                 GPtrArray **out_frames, GError **error) {
    if (interval_seconds <= 0.0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_VIDEO_READ, "El intervalo de frames tiene que ser positivo");
        return FALSE;
    }
    if (g_mkdir_with_parents(out_dir, 0700) != 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo crear %s", out_dir);
        return FALSE;
    }

    /* First frame, each hard cut (scene score > 0.3), and a frame whenever the
     * last kept one is already interval_seconds old. showinfo prints pts_time. */
    g_autofree char *filter = g_strdup_printf(
        "select='eq(n,0)+gt(scene,0.3)+gte(t-prev_selected_t,%g)',"
        "scale=224:224:force_original_aspect_ratio=increase,crop=224:224,format=yuvj420p,showinfo",
        interval_seconds);
    g_autofree char *pattern = g_build_filename(out_dir, "frame_%06d.jpg", NULL);

    /* -vsync vfr works from ffmpeg 4.x through 7.x; -fps_mode only exists since 5.1. */
    char *argv[] = {"ffmpeg", "-nostdin", "-hide_banner", "-y",     "-an", "-i",  (char *)file_path, "-vf",
                    filter,   "-vsync", "vfr",         "-q:v",    "3",   pattern, NULL};

    g_autofree char *stderr_buf = NULL;
    int exit_status = 0;
    GError *spawn_error = NULL;
    gboolean spawned = g_spawn_sync(NULL, argv, NULL, G_SPAWN_SEARCH_PATH, NULL, NULL, NULL, &stderr_buf,
                                    &exit_status, &spawn_error);
    if (!spawned) {
        g_propagate_error(error, spawn_error);
        return FALSE;
    }
    if (!g_spawn_check_wait_status(exit_status, NULL)) {
        g_autofree char *detail = tail(stderr_buf, 600);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_VIDEO_READ, "ffmpeg no pudo leer el video (%s): %s", file_path,
                    detail[0] != '\0' ? detail : "sin mensaje");
        return FALSE;
    }

    GDir *dir = g_dir_open(out_dir, 0, error);
    if (dir == NULL) {
        return FALSE;
    }
    GPtrArray *names = g_ptr_array_new_with_free_func(g_free);
    const char *name = NULL;
    while ((name = g_dir_read_name(dir)) != NULL) {
        if (g_str_has_prefix(name, "frame_") && g_str_has_suffix(name, ".jpg")) {
            g_ptr_array_add(names, g_strdup(name));
        }
    }
    g_dir_close(dir);
    g_ptr_array_sort(names, cmp_path);

    if (names->len == 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_VIDEO_READ, "ffmpeg no generó frames para %s", file_path);
        g_ptr_array_free(names, TRUE);
        return FALSE;
    }

    GArray *times = g_array_new(FALSE, FALSE, sizeof(double));
    const char *cursor = stderr_buf;
    while (cursor != NULL && (cursor = strstr(cursor, "pts_time:")) != NULL) {
        cursor += strlen("pts_time:");
        char *end = NULL;
        double stamp = g_ascii_strtod(cursor, &end);
        if (end == cursor) {
            continue;
        }
        g_array_append_val(times, stamp);
        cursor = end;
    }
    if (times->len != names->len) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_VIDEO_READ, "ffmpeg devolvió %u frames y %u tiempos para %s",
                    names->len, times->len, file_path);
        g_array_free(times, TRUE);
        g_ptr_array_free(names, TRUE);
        return FALSE;
    }

    GPtrArray *frames = g_ptr_array_new_with_free_func((GDestroyNotify)gtklip_frame_free);
    for (guint i = 0; i < names->len; i++) {
        GtklipFrame *frame = g_new0(GtklipFrame, 1);
        frame->image_path = g_build_filename(out_dir, (char *)names->pdata[i], NULL);
        frame->timestamp_seconds = g_array_index(times, double, i);
        g_ptr_array_add(frames, frame);
    }
    g_array_free(times, TRUE);
    g_ptr_array_free(names, TRUE);
    *out_frames = frames;
    return TRUE;
}
