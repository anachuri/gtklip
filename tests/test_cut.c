#include "indexer/cut.h"

#include "common.h"

#include <glib/gstdio.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>

static int fail(const char *message) {
    fprintf(stderr, "FAIL %s\n", message);
    return 1;
}

static gboolean run_ok(char **argv) {
    int exit_status = 0;
    if (!g_spawn_sync(NULL, argv, NULL, G_SPAWN_SEARCH_PATH | G_SPAWN_STDOUT_TO_DEV_NULL | G_SPAWN_STDERR_TO_DEV_NULL,
                      NULL, NULL, NULL, NULL, &exit_status, NULL)) {
        return FALSE;
    }
    return WIFEXITED(exit_status) && WEXITSTATUS(exit_status) == 0;
}

static double probe_duration(const char *path) {
    char *argv[] = {"ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1",
                    (char *)path, NULL};
    gchar *stdout_buf = NULL;
    int exit_status = 0;
    if (!g_spawn_sync(NULL, argv, NULL, G_SPAWN_SEARCH_PATH | G_SPAWN_STDERR_TO_DEV_NULL, NULL, NULL, &stdout_buf, NULL,
                      &exit_status, NULL)) {
        return -1.0;
    }
    if (!WIFEXITED(exit_status) || WEXITSTATUS(exit_status) != 0 || stdout_buf == NULL) {
        g_free(stdout_buf);
        return -1.0;
    }
    double duration = g_ascii_strtod(stdout_buf, NULL);
    g_free(stdout_buf);
    return duration;
}

int main(void) {
    if (g_find_program_in_path("ffmpeg") == NULL || g_find_program_in_path("ffprobe") == NULL) {
        return fail("ffmpeg o ffprobe no están en PATH");
    }
    g_autofree char *dir = g_dir_make_tmp("gtklip-cut-XXXXXX", NULL);
    if (dir == NULL) {
        return fail("tmp");
    }
    g_autofree char *video = g_build_filename(dir, "red.mp4", NULL);
    g_autofree char *piece = g_build_filename(dir, "piece.mp4", NULL);
    g_autofree char *tail = g_build_filename(dir, "tail.mp4", NULL);
    char *make[] = {"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "color=c=red:s=320x240:d=4:r=25", "-c:v", "libx264", "-g", "1", "-pix_fmt", "yuv420p", video,
                    NULL};
    if (!run_ok(make)) {
        return fail("no se pudo generar el video de prueba");
    }

    GError *error = NULL;
    if (!gtklip_cut_copy(video, piece, 1.0, 1.0, FALSE, NULL, &error)) {
        fprintf(stderr, "FAIL cut: %s\n", error != NULL ? error->message : "sin mensaje");
        return 1;
    }
    double duration = probe_duration(piece);
    if (duration < 0.6 || duration > 1.6) {
        fprintf(stderr, "FAIL duración del corte: %.3f\n", duration);
        return 1;
    }
    g_autofree char *partial = g_strdup_printf("%s.part.mp4", piece);
    if (g_file_test(partial, G_FILE_TEST_EXISTS)) {
        return fail("quedó un archivo parcial");
    }

    if (!gtklip_cut_copy(video, tail, 2.0, 0.0, TRUE, NULL, &error)) {
        fprintf(stderr, "FAIL hasta el final: %s\n", error != NULL ? error->message : "sin mensaje");
        return 1;
    }
    duration = probe_duration(tail);
    if (duration < 1.4 || duration > 2.6) {
        fprintf(stderr, "FAIL duración hasta el final: %.3f\n", duration);
        return 1;
    }

    if (gtklip_cut_copy(video, video, 0.0, 1.0, FALSE, NULL, &error)) {
        return fail("pisó el original");
    }
    g_clear_error(&error);
    if (gtklip_cut_copy("/no/existe.mp4", piece, 0.0, 1.0, FALSE, NULL, &error)) {
        return fail("aceptó un origen que no existe");
    }
    g_clear_error(&error);

    printf("cut ok\n");
    return 0;
}
