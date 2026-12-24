#define G_LOG_DOMAIN "gtklip"
#include "indexer/cut.h"

#include "common.h"

#include <glib/gstdio.h>

#include <string.h>

#ifndef G_OS_WIN32
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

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

#ifndef G_OS_WIN32
static gboolean wait_child(GPid pid, int stderr_fd, GCancellable *cancel, int *exit_status, char **stderr_text,
                            GError **error) {
    GString *err = g_string_new(NULL);
    if (stderr_fd >= 0) {
        int flags = fcntl(stderr_fd, F_GETFL, 0);
        if (flags >= 0) {
            fcntl(stderr_fd, F_SETFL, flags | O_NONBLOCK);
        }
    }
    for (;;) {
        if (cancel != NULL && g_cancellable_is_cancelled(cancel)) {
            kill(pid, SIGTERM);
        }
        if (stderr_fd >= 0) {
            char buf[512];
            ssize_t n = read(stderr_fd, buf, sizeof buf);
            if (n > 0) {
                g_string_append_len(err, buf, (gssize)n);
            }
        }
        int status = 0;
        pid_t got = waitpid(pid, &status, WNOHANG);
        if (got == pid) {
            *exit_status = status;
            *stderr_text = g_string_free(err, FALSE);
            g_spawn_close_pid(pid);
            return TRUE;
        }
        if (got < 0 && errno != EINTR) {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CUT, "No se pudo esperar a ffmpeg");
            g_string_free(err, TRUE);
            g_spawn_close_pid(pid);
            return FALSE;
        }
        g_usleep(50 * 1000);
    }
}
#endif

gboolean gtklip_cut_copy(const char *source, const char *dest, double start_seconds, double duration_seconds,
                         gboolean until_end, GCancellable *cancel, GError **error) {
    if (source == NULL || source[0] == '\0' || dest == NULL || dest[0] == '\0') {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_USER, "Falta el archivo de origen o el de destino");
        return FALSE;
    }
    if (g_strcmp0(source, dest) == 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_USER, "El corte no puede pisar el archivo original");
        return FALSE;
    }
    if (start_seconds < 0.0) {
        start_seconds = 0.0;
    }
    if (!until_end && duration_seconds < 0.5) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_USER, "La duración tiene que ser de al menos medio segundo");
        return FALSE;
    }
    if (!g_file_test(source, G_FILE_TEST_IS_REGULAR)) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CUT, "No se encontró %s", source);
        return FALSE;
    }

    g_autofree char *dir = g_path_get_dirname(dest);
    if (g_mkdir_with_parents(dir, 0700) != 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo crear %s", dir);
        return FALSE;
    }

    g_autofree char *ext = NULL;
    const char *dot = strrchr(dest, '.');
    const char *slash = strrchr(dest, '/');
    if (dot != NULL && (slash == NULL || dot > slash)) {
        ext = g_strdup(dot);
    } else {
        ext = g_strdup(".mp4");
    }
    g_autofree char *partial = g_strdup_printf("%s.part%s", dest, ext);

    char start_text[64];
    char duration_text[64];
    g_snprintf(start_text, sizeof start_text, "%.3f", start_seconds);
    g_snprintf(duration_text, sizeof duration_text, "%.3f", duration_seconds);

    char *argv[20];
    int n = 0;
    argv[n++] = "ffmpeg";
    argv[n++] = "-nostdin";
    argv[n++] = "-hide_banner";
    argv[n++] = "-loglevel";
    argv[n++] = "error";
    argv[n++] = "-y";
    argv[n++] = "-ss";
    argv[n++] = start_text;
    argv[n++] = "-i";
    argv[n++] = (char *)source;
    if (!until_end) {
        argv[n++] = "-t";
        argv[n++] = duration_text;
    }
    argv[n++] = "-c";
    argv[n++] = "copy";
    argv[n++] = "-avoid_negative_ts";
    argv[n++] = "make_zero";
    argv[n++] = partial;
    argv[n] = NULL;

    int exit_status = 0;
    g_autofree char *stderr_buf = NULL;
#ifdef G_OS_WIN32
    /* Windows has no waitpid. ffmpeg -c copy is fast, so a synchronous spawn is fine;
     * a cancelled cut is discarded below instead of killing the process mid-run. */
    GError *spawn_error = NULL;
    gboolean spawned = g_spawn_sync(NULL, argv, NULL, G_SPAWN_SEARCH_PATH, NULL, NULL, NULL, &stderr_buf, &exit_status,
                                    &spawn_error);
    if (!spawned) {
        g_unlink(partial);
        g_propagate_error(error, spawn_error);
        return FALSE;
    }
#else
    int stderr_fd = -1;
    GPid pid = 0;
    GError *spawn_error = NULL;
    gboolean spawned = g_spawn_async_with_pipes(NULL, argv, NULL, G_SPAWN_SEARCH_PATH | G_SPAWN_DO_NOT_REAP_CHILD, NULL,
                                                NULL, &pid, NULL, NULL, &stderr_fd, &spawn_error);
    if (!spawned) {
        g_unlink(partial);
        g_propagate_error(error, spawn_error);
        return FALSE;
    }
    if (!wait_child(pid, stderr_fd, cancel, &exit_status, &stderr_buf, error)) {
        if (stderr_fd >= 0) {
            close(stderr_fd);
        }
        g_unlink(partial);
        return FALSE;
    }
    if (stderr_fd >= 0) {
        close(stderr_fd);
    }
#endif
    if (cancel != NULL && g_cancellable_is_cancelled(cancel)) {
        g_unlink(partial);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Corte cancelado");
        return FALSE;
    }
    if (!g_spawn_check_wait_status(exit_status, NULL)) {
        g_unlink(partial);
        g_autofree char *detail = tail(stderr_buf, 400);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CUT, "ffmpeg no pudo cortar %s: %s", source,
                    detail[0] != '\0' ? detail : "sin mensaje");
        return FALSE;
    }
    GStatBuf st;
    if (g_stat(partial, &st) != 0 || st.st_size <= 0) {
        g_unlink(partial);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CUT, "ffmpeg no escribió el corte");
        return FALSE;
    }
    if (g_rename(partial, dest) != 0) {
        g_unlink(partial);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo guardar el corte en %s", dest);
        return FALSE;
    }
    return TRUE;
}
