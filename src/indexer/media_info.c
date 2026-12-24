#define G_LOG_DOMAIN "gtklip"
#include "indexer/media_info.h"

#include <glib/gstdio.h>
#include <string.h>

void gtklip_media_info_clear(GtklipMediaInfo *info) {
    if (info == NULL) {
        return;
    }
    g_free(info->video_codec);
    g_free(info->creation_time);
    info->video_codec = NULL;
    info->creation_time = NULL;
}

static void flush_stream(GtklipMediaInfo *info, const char *codec_type, const char *codec_name, int width, int height) {
    if (info->video_codec != NULL || g_strcmp0(codec_type, "video") != 0) {
        return;
    }
    info->video_codec = g_strdup(codec_name);
    info->width = width;
    info->height = height;
}

static void parse_ffprobe(GtklipMediaInfo *info, const char *text) {
    char *codec_name = NULL;
    char *codec_type = NULL;
    int width = 0;
    int height = 0;
    gboolean in_stream = FALSE;
    const char *line_start = text != NULL ? text : "";
    while (*line_start != '\0') {
        const char *line_end = strchr(line_start, '\n');
        gsize len = line_end != NULL ? (gsize)(line_end - line_start) : strlen(line_start);
        g_autofree char *line = g_strndup(line_start, len);
        char *eq = strchr(line, '=');
        if (eq != NULL) {
            *eq = '\0';
            const char *key = line;
            const char *value = eq + 1;
            if (g_strcmp0(key, "codec_name") == 0) {
                if (in_stream) {
                    flush_stream(info, codec_type, codec_name, width, height);
                    g_clear_pointer(&codec_name, g_free);
                    g_clear_pointer(&codec_type, g_free);
                    width = 0;
                    height = 0;
                }
                in_stream = TRUE;
                g_free(codec_name);
                codec_name = g_strdup(value);
            } else if (g_strcmp0(key, "codec_type") == 0) {
                g_free(codec_type);
                codec_type = g_strdup(value);
            } else if (g_strcmp0(key, "width") == 0) {
                width = (int)g_ascii_strtoll(value, NULL, 10);
            } else if (g_strcmp0(key, "height") == 0) {
                height = (int)g_ascii_strtoll(value, NULL, 10);
            } else if (g_strcmp0(key, "duration") == 0) {
                info->duration_seconds = g_ascii_strtod(value, NULL);
            } else if (g_strcmp0(key, "TAG:creation_time") == 0 && value[0] != '\0') {
                g_free(info->creation_time);
                info->creation_time = g_strdup(value);
            }
        }
        if (line_end == NULL) {
            break;
        }
        line_start = line_end + 1;
    }
    if (in_stream) {
        flush_stream(info, codec_type, codec_name, width, height);
    }
    g_free(codec_name);
    g_free(codec_type);
}

gboolean gtklip_media_info_read(const char *path, GtklipMediaInfo *info, GError **error) {
    memset(info, 0, sizeof *info);
    info->duration_seconds = -1.0;
    GStatBuf st;
    if (g_stat(path, &st) != 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_VIDEO_READ, "No se pudo leer %s", path);
        return FALSE;
    }
    info->size_bytes = (gint64)st.st_size;
    info->mtime_seconds = (gint64)st.st_mtime;

    char *argv[] = {"ffprobe",
                    "-v",
                    "error",
                    "-of",
                    "default=noprint_wrappers=1",
                    "-show_entries",
                    "format=duration:format_tags=creation_time:stream=codec_type,codec_name,width,height",
                    (char *)path,
                    NULL};
    char *output = NULL;
    int status = 0;
    if (!g_spawn_sync(NULL, argv, NULL, G_SPAWN_SEARCH_PATH | G_SPAWN_STDERR_TO_DEV_NULL, NULL, NULL, &output, NULL,
                      &status, NULL)) {
        g_free(output);
        return TRUE;
    }
    if (g_spawn_check_wait_status(status, NULL) && output != NULL) {
        parse_ffprobe(info, output);
    }
    g_free(output);
    return TRUE;
}
