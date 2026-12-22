#include "indexer/preview.h"

#include "common.h"

#include <gdk-pixbuf/gdk-pixbuf.h>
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

int main(void) {
    if (g_find_program_in_path("ffmpeg") == NULL) {
        return fail("ffmpeg no está en PATH");
    }
    g_autofree char *dir = g_dir_make_tmp("gtklip-preview-XXXXXX", NULL);
    if (dir == NULL) {
        return fail("tmp");
    }
    g_autofree char *video = g_build_filename(dir, "red.mp4", NULL);
    g_autofree char *cache = g_build_filename(dir, "cache", NULL);
    char *make[] = {"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "color=c=red:s=320x240:d=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", video, NULL};
    if (!run_ok(make)) {
        return fail("no se pudo generar el video de prueba");
    }

    GError *error = NULL;
    g_autofree char *clip = gtklip_preview_ensure(cache, video, 1.0, &error);
    if (clip == NULL) {
        fprintf(stderr, "FAIL ensure: %s\n", error != NULL ? error->message : "sin mensaje");
        return 1;
    }
    GStatBuf st;
    if (g_stat(clip, &st) != 0 || st.st_size < 100) {
        return fail("el clip quedó vacío");
    }
    GdkPixbufAnimation *anim = gdk_pixbuf_animation_new_from_file(clip, &error);
    if (anim == NULL) {
        fprintf(stderr, "FAIL gif: %s\n", error != NULL ? error->message : "sin mensaje");
        return 1;
    }
    GdkPixbufAnimationIter *iter = gdk_pixbuf_animation_get_iter(anim, NULL);
    gint64 when = g_get_real_time();
    int frames = 0;
    for (int i = 0; i < 40; i++) {
        frames++;
        int delay = gdk_pixbuf_animation_iter_get_delay_time(iter);
        if (delay < 20) {
            break;
        }
        when += (gint64)delay * 1000;
        struct {
            glong sec;
            glong usec;
        } stamp = {.sec = (glong)(when / 1000000), .usec = (glong)(when % 1000000)};
        G_GNUC_BEGIN_IGNORE_DEPRECATIONS
        gboolean moved = gdk_pixbuf_animation_iter_advance(iter, (GTimeVal *)&stamp);
        G_GNUC_END_IGNORE_DEPRECATIONS
        if (!moved) {
            break;
        }
    }
    g_object_unref(iter);
    g_object_unref(anim);
    if (frames < 10) {
        fprintf(stderr, "FAIL frames del gif: %d\n", frames);
        return 1;
    }

    g_autofree char *again = gtklip_preview_ensure(cache, video, 1.0, &error);
    if (again == NULL || g_strcmp0(again, clip) != 0) {
        return fail("la segunda llamada no reutilizó el clip");
    }

    g_autofree char *missing = gtklip_preview_ensure(cache, "/no/existe.mp4", 0.0, &error);
    if (missing != NULL || error == NULL) {
        return fail("un video inexistente tenía que fallar");
    }
    g_clear_error(&error);

    if (g_find_program_in_path("ffprobe") != NULL) {
        char *argv[] = {"ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                        "default=noprint_wrappers=1:nokey=1", clip, NULL};
        g_autofree char *output = NULL;
        int exit_status = 0;
        if (!g_spawn_sync(NULL, argv, NULL, G_SPAWN_SEARCH_PATH | G_SPAWN_STDERR_TO_DEV_NULL, NULL, NULL, &output, NULL,
                          &exit_status, NULL) ||
            !WIFEXITED(exit_status) || WEXITSTATUS(exit_status) != 0 || output == NULL) {
            return fail("ffprobe");
        }
        double duration = g_ascii_strtod(output, NULL);
        if (duration < 2.0 || duration > 2.7) {
            fprintf(stderr, "FAIL duración %g\n", duration);
            return 1;
        }
    }

    printf("preview ok (%ld bytes)\n", (long)st.st_size);
    return 0;
}
