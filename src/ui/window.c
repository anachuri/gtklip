#define G_LOG_DOMAIN "gtklip"
#include "ui/window.h"

#include "indexer/db.h"
#include "indexer/missing.h"
#include "indexer/pipeline.h"
#include "indexer/cut.h"
#include "indexer/media_info.h"
#include "indexer/preview.h"
#include "indexer/transcribe.h"
#include "inference/mclip_text.h"
#include "inference/clip_vision.h"
#include "model_download.h"
#include "paths.h"
#include "search/ivf.h"
#include "search/search.h"
#include "ui/search_bar.h"
#include "ui/onboarding.h"

#include <string.h>

typedef enum { WORK_NONE = 0, WORK_INDEX, WORK_SEARCH, WORK_TRANSCRIBE } WorkKind;

typedef struct {
    GtkWidget *window;
    GtkWidget *select;
    GtkWidget *search;
    GtkWidget *mode_frames;
    GtkWidget *mode_text;
    GtkWidget *mode_image;
    GtkWidget *status;
    GtkWidget *progress;
    GtkWidget *flow;
    GtkWidget *results_scroll;
    GtkWidget *notebook;
    GtkWidget *index_list;
    GtkWidget *index_summary;
    int results_width;
    guint results_tick;

    GtklipDb *db;
    ClipVision *vision;
    MclipText *text;
    char *models_dir;
    char *cache_dir;
    char *folder;
    char *query;
    char *next_query;
    char *image_path;
    char *next_image;

    GMutex mu;
    GThread *thread;
    guint poll_id;
    gboolean closing;
    WorkKind kind;
    gboolean worker_done;
    gboolean worker_ok;
    char *worker_status;
    double worker_fraction;
    gboolean worker_pulse;
    char *worker_error;
    int videos_ok;
    int videos_failed;
    int frames_indexed;
    GPtrArray *hits;
    GPtrArray *picked;
    int job;
    int search_mode;
    int worker_mode;
    gboolean mode_updating;
    GCancellable *cancel;
    guint preview_gen;
    guint preview_wait_id;
    GtkWidget *preview_button;
    GThread *cut_thread;
    gpointer cut_job;
    guint cut_pulse;
    GCancellable *cut_cancel;
    gboolean allow_close;
    GtkWidget *close_dialog;
    gboolean preview_adjusting;
    GtkWidget *dl_overlay;
    GtkWidget *dl_label;
    GtkWidget *dl_bar;
    GtklipModelDownload *dl_download;
    gboolean dl_active;
    GtkWidget *onboarding;
} AppState;

enum { JOB_FRAMES = 1, JOB_TEXT = 2, JOB_BOTH = 3, JOB_REMOVE = 4, JOB_REVEAL = 5 };
enum { SEARCH_FRAMES = 0, SEARCH_TEXT = 1, SEARCH_IMAGE = 2 };

static const char *search_kind_label(int mode) {
    if (mode == SEARCH_TEXT) {
        return "de texto";
    }
    if (mode == SEARCH_IMAGE) {
        return "de imagen";
    }
    return "de frames";
}

static void set_status(AppState *state, const char *text) {
    gtk_label_set_text(GTK_LABEL(state->status), text);
}

enum { CARD_W = 240, CARD_H = 180 };

/* GIF frames from ffmpeg come out with alpha. copy_area refuses a different channel count and would leave the black canvas. */
static GdkPixbuf *flatten_rgb(GdkPixbuf *src) {
    if (src == NULL) {
        return NULL;
    }
    if (!gdk_pixbuf_get_has_alpha(src) && gdk_pixbuf_get_colorspace(src) == GDK_COLORSPACE_RGB &&
        gdk_pixbuf_get_bits_per_sample(src) == 8 && gdk_pixbuf_get_n_channels(src) == 3) {
        return g_object_ref(src);
    }
    int w = gdk_pixbuf_get_width(src);
    int h = gdk_pixbuf_get_height(src);
    if (w <= 0 || h <= 0) {
        return NULL;
    }
    GdkPixbuf *rgb = gdk_pixbuf_new(GDK_COLORSPACE_RGB, FALSE, 8, w, h);
    if (rgb == NULL) {
        return NULL;
    }
    gdk_pixbuf_fill(rgb, 0x000000ff);
    gdk_pixbuf_composite(src, rgb, 0, 0, w, h, 0.0, 0.0, 1.0, 1.0, GDK_INTERP_NEAREST, 255);
    return rgb;
}

static GdkPixbuf *fit_cover(GdkPixbuf *src, int dst_w, int dst_h) {
    GdkPixbuf *canvas = gdk_pixbuf_new(GDK_COLORSPACE_RGB, FALSE, 8, dst_w, dst_h);
    if (canvas == NULL) {
        return NULL;
    }
    gdk_pixbuf_fill(canvas, 0x000000ff);
    GdkPixbuf *opaque = flatten_rgb(src);
    if (opaque == NULL) {
        return canvas;
    }
    int sw = gdk_pixbuf_get_width(opaque);
    int sh = gdk_pixbuf_get_height(opaque);
    if (sw <= 0 || sh <= 0) {
        g_object_unref(opaque);
        return canvas;
    }
    double scale = MAX((double)dst_w / sw, (double)dst_h / sh);
    int nw = MAX(1, (int)(sw * scale + 0.5));
    int nh = MAX(1, (int)(sh * scale + 0.5));
    GdkPixbuf *scaled = gdk_pixbuf_scale_simple(opaque, nw, nh, GDK_INTERP_BILINEAR);
    g_object_unref(opaque);
    if (scaled == NULL) {
        return canvas;
    }
    int x = MAX(0, (nw - dst_w) / 2);
    int y = MAX(0, (nh - dst_h) / 2);
    int cw = MIN(dst_w, gdk_pixbuf_get_width(scaled) - x);
    int ch = MIN(dst_h, gdk_pixbuf_get_height(scaled) - y);
    if (cw > 0 && ch > 0) {
        gdk_pixbuf_copy_area(scaled, x, y, cw, ch, canvas, 0, 0);
    }
    g_object_unref(scaled);
    return canvas;
}

static char *format_timestamp(double seconds) {
    if (seconds < 0) {
        seconds = 0;
    }
    int total = (int)(seconds + 0.5);
    int h = total / 3600;
    int m = (total % 3600) / 60;
    int s = total % 60;
    if (h > 0) {
        return g_strdup_printf("%d:%02d:%02d", h, m, s);
    }
    return g_strdup_printf("%d:%02d", m, s);
}

static void preview_restore(GtkWidget *button);
static void preview_disarm(AppState *state);

static GtkWidget *result_button(GtkWidget *flow_child) {
    if (GTK_IS_BUTTON(flow_child)) {
        return flow_child;
    }
    GtkWidget *inner = flow_child != NULL ? gtk_widget_get_first_child(flow_child) : NULL;
    return GTK_IS_BUTTON(inner) ? inner : NULL;
}

static void clear_results(AppState *state) {
    preview_disarm(state);
    state->preview_button = NULL;
    GtkWidget *child = gtk_widget_get_first_child(state->flow);
    while (child != NULL) {
        GtkWidget *next = gtk_widget_get_next_sibling(child);
        preview_restore(result_button(child));
        gtk_flow_box_remove(GTK_FLOW_BOX(state->flow), child);
        child = next;
    }
}

static gboolean try_spawn(char **argv, GError **error) {
    return g_spawn_async(NULL, argv, NULL, G_SPAWN_SEARCH_PATH | G_SPAWN_STDOUT_TO_DEV_NULL | G_SPAWN_STDERR_TO_DEV_NULL,
                         NULL, NULL, NULL, error);
}

/* Inside Flatpak the sandbox PATH only sees the runtime, so host players are
 * probed through flatpak-spawn --host. It fails fast when the app lacks
 * --talk-name=org.freedesktop.Flatpak (e.g. no flatpak override). */
static gboolean host_has_program(const char *name) {
    g_autofree char *cmd =
        g_strdup_printf("flatpak-spawn --host sh -c 'command -v %s >/dev/null 2>&1'", name);
    g_autofree char *out = NULL;
    g_autofree char *err_out = NULL;
    gint exit_status = 0;
    GError *spawn_error = NULL;
    if (!g_spawn_command_line_sync(cmd, &out, &err_out, &exit_status, &spawn_error)) {
        return FALSE;
    }
    return exit_status == 0;
}

/* Seek arguments verified against each player's CLI docs. seek1/seek2 are
 * printf formats for the timestamp; a literal without %s is passed as-is
 * (e.g. vlc needs --no-one-instance or an already-running VLC ignores
 * --start-time). */
typedef struct {
    const char *name;
    const char *seek1;
    const char *seek2;
} PlayerSpec;

static const PlayerSpec PLAYER_SPECS[] = {
    {"mpv", "--start=%s", NULL},
    {"vlc", "--start-time=%s", "--no-one-instance"},
    {"celluloid", "--mpv-start=%s", NULL},
    {"haruna", "--start=%s", NULL},
    {"smplayer", "-start", "%s"},
    {"mplayer", "-ss", "%s"},
};

static gboolean open_with_player(const PlayerSpec *spec, const char *start, const char *path, gboolean sandboxed,
                                 GError **error) {
    gboolean present = sandboxed ? host_has_program(spec->name) : g_find_program_in_path(spec->name) != NULL;
    if (!present) {
        return FALSE;
    }
    g_autofree char *a1 = g_strdup_printf(spec->seek1, start);
    g_autofree char *a2 = spec->seek2 != NULL ? g_strdup_printf(spec->seek2, start) : NULL;
    char *argv[16];
    int i = 0;
    if (sandboxed) {
        argv[i++] = "flatpak-spawn";
        argv[i++] = "--host";
    }
    argv[i++] = (char *)spec->name;
    argv[i++] = a1;
    if (a2 != NULL) {
        argv[i++] = a2;
    }
    argv[i++] = (char *)path;
    argv[i] = NULL;
    return try_spawn(argv, error);
}

static void open_video(AppState *state, const SearchHit *hit) {
    char start[64];
    g_snprintf(start, sizeof start, "%.3f", hit->timestamp_seconds);
    GError *error = NULL;
    gboolean opened = FALSE;
    gboolean sandboxed = g_getenv("FLATPAK_ID") != NULL;

    if (sandboxed && g_find_program_in_path("flatpak-spawn") == NULL) {
        sandboxed = FALSE;
    }
    /* Bundled mpv inside the Flatpak: guaranteed to exist in the sandbox and
       to honor --start, unlike host players that need flatpak-spawn. */
    if (sandboxed && !opened && g_file_test("/app/bin/mpv", G_FILE_TEST_IS_EXECUTABLE)) {
        g_autofree char *a1 = g_strdup_printf("--start=%s", start);
        char *argv[] = {"/app/bin/mpv", a1, (char *)hit->file_path, NULL};
        opened = try_spawn(argv, &error);
        if (!opened) {
            g_clear_error(&error);
        }
    }
    for (guint i = 0; i < G_N_ELEMENTS(PLAYER_SPECS) && !opened; i++) {
        opened = open_with_player(&PLAYER_SPECS[i], start, hit->file_path, sandboxed, &error);
        if (!opened) {
            g_clear_error(&error);
        }
    }
    if (!opened) {
        g_clear_error(&error);
#ifdef G_OS_WIN32
        /* shell association via the default GAppInfo handler */
        g_autofree char *uri = g_filename_to_uri(hit->file_path, NULL, NULL);
        if (uri != NULL) {
            opened = g_app_info_launch_default_for_uri(uri, NULL, &error);
        }
#else
        /* xdg-open is the desktop standard: with no default handler it shows
           the "open with" dialog instead of failing silently (stale
           mimeapps.list entries make GAppInfo launches return success while
           nothing opens). Its exit status is real, unlike an async spawn. */
        g_autofree char *uri = g_filename_to_uri(hit->file_path, NULL, NULL);
        if (uri != NULL) {
            /* Media fragment: players that support #t= seek to the hit
               timestamp; the rest just ignore it and open at 0. */
            g_autofree char *seek_uri = g_strdup_printf("%s#t=%s", uri, start);
            g_autofree char *quoted = g_shell_quote(seek_uri);
            g_autofree char *cmd = g_strdup_printf("xdg-open %s", quoted);
            gint exit_status = 0;
            g_autofree char *out = NULL;
            g_autofree char *err_out = NULL;
            GError *spawn_error = NULL;
            gboolean ran =
                g_spawn_command_line_sync(cmd, &out, &err_out, &exit_status, &spawn_error);
            if (!ran) {
                g_propagate_error(&error, spawn_error);
            } else if (exit_status != 0) {
                g_autofree char *detail =
                    err_out != NULL ? g_strndup(err_out, 300) : g_strdup("");
                g_set_error(&error, GTKLIP_ERROR, GTKLIP_ERR_VIDEO_READ,
                            "xdg-open no pudo abrir el archivo (%d): %s", exit_status,
                            detail[0] != '\0' ? detail : "sin mensaje");
            } else {
                opened = TRUE;
            }
        }
#endif
    }

    g_autofree char *ts = format_timestamp(hit->timestamp_seconds);
    g_autofree char *base = g_path_get_basename(hit->file_path);
    if (opened) {
        g_autofree char *message = g_strdup_printf("Abriendo %s en %s", base, ts);
        set_status(state, message);
    } else {
        set_status(state, gtklip_ui_error("open", error, "No se pudo abrir el archivo con un reproductor."));
        g_clear_error(&error);
    }
}

static void on_thumb_clicked(GtkButton *button, gpointer user_data) {
    AppState *state = user_data;
    SearchHit *hit = g_object_get_data(G_OBJECT(button), "hit");
    if (hit != NULL) {
        open_video(state, hit);
    }
}

typedef struct {
    GMutex mu;
    AppState *state;
    char *source;
    char *dest;
    double start;
    double duration;
    gboolean until_end;
    gboolean ok;
    char *error;
    GCancellable *cancel;
} CutJob;

typedef struct {
    AppState *state;
    char *source;
    double start;
    double duration;
    gboolean until_end;
} CutSave;

static char *cut_suggested_name(const char *source, double start, double duration, gboolean until_end) {
    g_autofree char *base = g_path_get_basename(source);
    const char *ext = "mp4";
    char *dot = strrchr(base, '.');
    if (dot != NULL && dot != base) {
        ext = dot + 1;
        *dot = '\0';
    }
    int from = (int)(start + 0.5);
    g_autoptr(GString) stamp = g_string_new(NULL);
    if (from >= 3600) {
        g_string_append_printf(stamp, "%dh", from / 3600);
    }
    if (from >= 60) {
        g_string_append_printf(stamp, "%dm", (from % 3600) / 60);
    }
    g_string_append_printf(stamp, "%ds", from % 60);
    if (until_end) {
        return g_strdup_printf("%s_desde-%s.%s", base, stamp->str, ext);
    }
    int span = (int)(duration + 0.5);
    return g_strdup_printf("%s_desde-%s_%ds.%s", base, stamp->str, span, ext);
}

static gboolean cut_pulse_cb(gpointer data) {
    AppState *state = data;
    if (state->closing || state->cut_job == NULL) {
        state->cut_pulse = 0;
        return G_SOURCE_REMOVE;
    }
    gtk_widget_set_visible(state->progress, TRUE);
    gtk_progress_bar_pulse(GTK_PROGRESS_BAR(state->progress));
    return G_SOURCE_CONTINUE;
}

static gboolean cut_done(gpointer data) {
    CutJob *job = data;
    g_mutex_lock(&job->mu);
    AppState *state = job->state;
    if (state != NULL) {
        state->cut_job = NULL;
        g_clear_object(&state->cut_cancel);
        if (state->cut_thread != NULL) {
            g_thread_unref(state->cut_thread);
            state->cut_thread = NULL;
        }
        if (state->cut_pulse != 0) {
            g_source_remove(state->cut_pulse);
            state->cut_pulse = 0;
        }
        if (!state->closing && state->thread == NULL) {
            gtk_widget_set_visible(state->progress, FALSE);
        }
        if (!state->closing) {
            if (job->ok) {
                g_autofree char *base = g_path_get_basename(job->dest);
                g_autofree char *message = g_strdup_printf("Corte guardado: %s", base);
                set_status(state, message);
            } else {
                set_status(state, job->error != NULL ? job->error : "No se pudo cortar.");
            }
        }
    }
    g_mutex_unlock(&job->mu);
    g_mutex_clear(&job->mu);
    g_clear_object(&job->cancel);
    g_free(job->source);
    g_free(job->dest);
    g_free(job->error);
    g_free(job);
    return G_SOURCE_REMOVE;
}

static gpointer cut_thread(gpointer data) {
    CutJob *job = data;
    GError *error = NULL;
    gboolean ok = gtklip_cut_copy(job->source, job->dest, job->start, job->duration, job->until_end, job->cancel, &error);
    job->ok = ok;
    job->error = ok ? NULL : g_strdup(gtklip_ui_error("cut", error, "No se pudo guardar el recorte del video."));
    g_clear_error(&error);
    g_idle_add(cut_done, job);
    return NULL;
}

static void start_cut(AppState *state, const char *source, const char *dest, double start, double duration,
                      gboolean until_end) {
    if (state->thread != NULL || state->cut_job != NULL) {
        set_status(state, "Esperá a que termine el trabajo en curso.");
        return;
    }
    CutJob *job = g_new0(CutJob, 1);
    g_mutex_init(&job->mu);
    job->state = state;
    job->source = g_strdup(source);
    job->dest = g_strdup(dest);
    job->start = start;
    job->duration = duration;
    job->until_end = until_end;
    job->cancel = g_cancellable_new();
    state->cut_cancel = g_object_ref(job->cancel);
    state->cut_job = job;
    set_status(state, "Cortando…");
    gtk_widget_set_visible(state->progress, TRUE);
    state->cut_pulse = g_timeout_add(100, cut_pulse_cb, state);
    state->cut_thread = g_thread_new("gtklip-cut", cut_thread, job);
}

static void on_cut_save_response(GtkNativeDialog *dialog, int response, gpointer user_data) {
    CutSave *save = user_data;
    if (response == GTK_RESPONSE_ACCEPT && save->state != NULL && !save->state->closing) {
        GFile *file = gtk_file_chooser_get_file(GTK_FILE_CHOOSER(dialog));
        char *dest = file != NULL ? g_file_get_path(file) : NULL;
        if (file != NULL) {
            g_object_unref(file);
        }
        if (dest == NULL) {
            set_status(save->state, "No se pudo usar la ruta elegida.");
        } else {
            start_cut(save->state, save->source, dest, save->start, save->duration, save->until_end);
            g_free(dest);
        }
    }
    gtk_native_dialog_destroy(dialog);
    g_free(save->source);
    g_free(save);
}

static void open_cut_save(AppState *state, const char *source, double start, double duration, gboolean until_end) {
    CutSave *save = g_new0(CutSave, 1);
    save->state = state;
    save->source = g_strdup(source);
    save->start = start;
    save->duration = duration;
    save->until_end = until_end;
    GtkFileChooserNative *native = gtk_file_chooser_native_new(
        "Guardar el corte", GTK_WINDOW(state->window), GTK_FILE_CHOOSER_ACTION_SAVE, "_Guardar", "_Cancelar");
    g_autofree char *name = cut_suggested_name(source, start, duration, until_end);
    gtk_file_chooser_set_current_name(GTK_FILE_CHOOSER(native), name);
    g_autofree char *dir_path = g_path_get_dirname(source);
    GFile *dir = g_file_new_for_path(dir_path);
    gtk_file_chooser_set_current_folder(GTK_FILE_CHOOSER(native), dir, NULL);
    g_object_unref(dir);
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(native), TRUE);
    g_signal_connect(native, "response", G_CALLBACK(on_cut_save_response), save);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(native));
}

static void on_cut_until_toggled(GtkCheckButton *button, gpointer user_data) {
    GtkWidget *box = user_data;
    gboolean until_end = gtk_check_button_get_active(button);
    for (GtkWidget *child = gtk_widget_get_first_child(box); child != NULL; child = gtk_widget_get_next_sibling(child)) {
        if (GTK_IS_SPIN_BUTTON(child) || (GTK_IS_CHECK_BUTTON(child) && child != GTK_WIDGET(button))) {
            gtk_widget_set_sensitive(child, !until_end);
        }
    }
}

static void on_cut_response(GtkDialog *dialog, int response, gpointer user_data) {
    AppState *state = user_data;
    if (response == GTK_RESPONSE_ACCEPT && state != NULL && !state->closing) {
        const char *source = g_object_get_data(G_OBJECT(dialog), "cut-source");
        double start = *(double *)g_object_get_data(G_OBJECT(dialog), "cut-start");
        GtkWidget *amount = g_object_get_data(G_OBJECT(dialog), "cut-amount");
        GtkWidget *minutes = g_object_get_data(G_OBJECT(dialog), "cut-minutes");
        GtkWidget *until_end = g_object_get_data(G_OBJECT(dialog), "cut-until");
        gboolean rest = gtk_check_button_get_active(GTK_CHECK_BUTTON(until_end));
        double duration = gtk_spin_button_get_value(GTK_SPIN_BUTTON(amount));
        if (gtk_check_button_get_active(GTK_CHECK_BUTTON(minutes))) {
            duration *= 60.0;
        }
        if (source != NULL) {
            open_cut_save(state, source, start, duration, rest);
        }
    }
    gtk_window_destroy(GTK_WINDOW(dialog));
}

static void open_cut_dialog(AppState *state, const SearchHit *hit) {
    if (state->thread != NULL || state->cut_job != NULL) {
        set_status(state, "Esperá a que termine el trabajo en curso.");
        return;
    }
    GtkWidget *dialog = gtk_dialog_new_with_buttons(
        "Cortar", GTK_WINDOW(state->window), GTK_DIALOG_MODAL | GTK_DIALOG_DESTROY_WITH_PARENT, "Cancelar",
        GTK_RESPONSE_CANCEL, "Elegir destino", GTK_RESPONSE_ACCEPT, NULL);
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_margin_top(box, 12);
    gtk_widget_set_margin_bottom(box, 12);
    gtk_widget_set_margin_start(box, 12);
    gtk_widget_set_margin_end(box, 12);

    g_autofree char *base = g_path_get_basename(hit->file_path);
    g_autofree char *ts = format_timestamp(hit->timestamp_seconds);
    GtklipMediaInfo info = {0};
    gboolean known = gtklip_media_info_read(hit->file_path, &info, NULL);
    g_autofree char *intro = NULL;
    if (known && info.duration_seconds > 0.0) {
        g_autofree char *total = format_timestamp(info.duration_seconds);
        intro = g_strdup_printf("Desde %s de %s. Dura %s.", ts, base, total);
    } else {
        intro = g_strdup_printf("Desde %s de %s.", ts, base);
    }
    gtklip_media_info_clear(&info);
    GtkWidget *label = gtk_label_new(intro);
    gtk_label_set_wrap(GTK_LABEL(label), TRUE);
    gtk_label_set_xalign(GTK_LABEL(label), 0);
    gtk_label_set_max_width_chars(GTK_LABEL(label), 42);
    gtk_box_append(GTK_BOX(box), label);

    GtkWidget *amount = gtk_spin_button_new_with_range(1, 600, 1);
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(amount), 30);
    GtkWidget *seconds = gtk_check_button_new_with_label("Segundos");
    GtkWidget *minutes = gtk_check_button_new_with_label("Minutos");
    gtk_check_button_set_group(GTK_CHECK_BUTTON(minutes), GTK_CHECK_BUTTON(seconds));
    gtk_check_button_set_active(GTK_CHECK_BUTTON(seconds), TRUE);
    GtkWidget *until_end = gtk_check_button_new_with_label("Hasta el final");
    g_signal_connect(until_end, "toggled", G_CALLBACK(on_cut_until_toggled), box);
    gtk_box_append(GTK_BOX(box), amount);
    gtk_box_append(GTK_BOX(box), seconds);
    gtk_box_append(GTK_BOX(box), minutes);
    gtk_box_append(GTK_BOX(box), until_end);

    gtk_box_append(GTK_BOX(gtk_dialog_get_content_area(GTK_DIALOG(dialog))), box);

    double *start = g_new(double, 1);
    *start = hit->timestamp_seconds;
    g_object_set_data_full(G_OBJECT(dialog), "cut-source", g_strdup(hit->file_path), g_free);
    g_object_set_data_full(G_OBJECT(dialog), "cut-start", start, g_free);
    g_object_set_data(G_OBJECT(dialog), "cut-amount", amount);
    g_object_set_data(G_OBJECT(dialog), "cut-minutes", minutes);
    g_object_set_data(G_OBJECT(dialog), "cut-until", until_end);
    g_signal_connect(dialog, "response", G_CALLBACK(on_cut_response), state);
    gtk_widget_show(dialog);
}

static void on_result_right_click(GtkGestureClick *gesture, int n_press, double x, double y, gpointer user_data) {
    (void)n_press;
    (void)x;
    (void)y;
    AppState *state = user_data;
    GtkWidget *button = gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(gesture));
    SearchHit *hit = button != NULL ? g_object_get_data(G_OBJECT(button), "hit") : NULL;
    if (hit == NULL || hit->file_path == NULL) {
        return;
    }
    open_cut_dialog(state, hit);
}

static gboolean is_video_path(const char *path);

static void preview_stop_tick(GtkWidget *button) {
    if (button == NULL) {
        return;
    }
    gpointer timeout_id = g_object_get_data(G_OBJECT(button), "clip-timeout");
    if (timeout_id != NULL) {
        g_source_remove(GPOINTER_TO_UINT(timeout_id));
        g_object_set_data(G_OBJECT(button), "clip-timeout", NULL);
    }
}

static void preview_restore(GtkWidget *button) {
    if (button == NULL || !GTK_IS_BUTTON(button)) {
        return;
    }
    preview_stop_tick(button);
    g_object_set_data(G_OBJECT(button), "clip-iter", NULL);
    g_object_set_data(G_OBJECT(button), "clip-anim", NULL);
    GtkWidget *slot = g_object_get_data(G_OBJECT(button), "slot");
    GtkWidget *picture = slot != NULL ? gtk_widget_get_first_child(slot) : NULL;
    if (!GTK_IS_PICTURE(picture)) {
        return;
    }
    GdkPixbuf *still = g_object_get_data(G_OBJECT(button), "still");
    if (still != NULL) {
        gtk_picture_set_pixbuf(GTK_PICTURE(picture), still);
    }
}

static gboolean preview_tick(gpointer data) {
    GtkWidget *button = data;
    if (!GTK_IS_WIDGET(button)) {
        return G_SOURCE_REMOVE;
    }
    GdkPixbufAnimationIter *iter = g_object_get_data(G_OBJECT(button), "clip-iter");
    GtkWidget *slot = g_object_get_data(G_OBJECT(button), "slot");
    GtkWidget *picture = slot != NULL ? gtk_widget_get_first_child(slot) : NULL;
    if (iter == NULL || !GTK_IS_PICTURE(picture)) {
        g_object_set_data(G_OBJECT(button), "clip-timeout", NULL);
        return G_SOURCE_REMOVE;
    }
    int delay = gdk_pixbuf_animation_iter_get_delay_time(iter);
    gdk_pixbuf_animation_iter_advance(iter, NULL);
    GdkPixbuf *frame = gdk_pixbuf_animation_iter_get_pixbuf(iter);
    if (frame != NULL && g_object_get_data(G_OBJECT(button), "clip-iter") != NULL) {
        GdkPixbuf *fitted = fit_cover(frame, CARD_W, CARD_H);
        if (fitted != NULL) {
            gtk_picture_set_pixbuf(GTK_PICTURE(picture), fitted);
            g_object_unref(fitted);
        }
    }
    if (g_object_get_data(G_OBJECT(button), "clip-iter") == NULL || !GTK_IS_WIDGET(button)) {
        g_object_set_data(G_OBJECT(button), "clip-timeout", NULL);
        return G_SOURCE_REMOVE;
    }
    if (delay < 20) {
        delay = 125;
    }
    guint next = g_timeout_add(delay, preview_tick, button);
    g_object_set_data(G_OBJECT(button), "clip-timeout", GUINT_TO_POINTER(next));
    return G_SOURCE_REMOVE;
}

static void preview_show(AppState *state, GtkWidget *button, const char *path) {
    GtkWidget *slot = g_object_get_data(G_OBJECT(button), "slot");
    if (slot == NULL || path == NULL || !GTK_IS_WIDGET(button)) {
        return;
    }
    GError *error = NULL;
    GdkPixbufAnimation *anim = gdk_pixbuf_animation_new_from_file(path, &error);
    if (anim == NULL) {
        set_status(state, gtklip_ui_error("preview", error, "No se pudo mostrar la vista previa del video."));
        g_clear_error(&error);
        return;
    }
    GdkPixbufAnimationIter *iter = gdk_pixbuf_animation_get_iter(anim, NULL);
    GdkPixbuf *frame = gdk_pixbuf_animation_iter_get_pixbuf(iter);
    GtkWidget *picture = gtk_widget_get_first_child(slot);
    if (!GTK_IS_PICTURE(picture)) {
        g_object_unref(iter);
        g_object_unref(anim);
        return;
    }
    if (frame != NULL) {
        GdkPixbuf *fitted = fit_cover(frame, CARD_W, CARD_H);
        if (fitted != NULL) {
            gtk_picture_set_pixbuf(GTK_PICTURE(picture), fitted);
            g_object_unref(fitted);
        }
    }
    preview_stop_tick(button);
    g_object_set_data_full(G_OBJECT(button), "clip-anim", anim, g_object_unref);
    g_object_set_data_full(G_OBJECT(button), "clip-iter", iter, g_object_unref);
    int delay = gdk_pixbuf_animation_iter_get_delay_time(iter);
    if (delay < 20) {
        delay = 125;
    }
    guint timeout_id = g_timeout_add(delay, preview_tick, button);
    g_object_set_data(G_OBJECT(button), "clip-timeout", GUINT_TO_POINTER(timeout_id));
    state->preview_button = button;
    state->preview_adjusting = FALSE;
}

typedef struct {
    AppState *state;
    GtkWidget *window;
    GtkWidget *button;
    guint gen;
    char *path;
    char *error;
} PreviewJob;

static gboolean preview_done(gpointer data) {
    PreviewJob *job = data;
    AppState *state = job->state;
    if (state != NULL && !state->closing && job->gen == state->preview_gen && GTK_IS_WIDGET(job->button)) {
        if (job->path != NULL) {
            preview_show(state, job->button, job->path);
        } else if (job->error != NULL) {
            set_status(state, job->error);
        }
    }
    g_object_unref(job->button);
    g_object_unref(job->window);
    g_free(job->path);
    g_free(job->error);
    g_free(job);
    return G_SOURCE_REMOVE;
}

static gpointer preview_thread(gpointer data) {
    PreviewJob *job = data;
    SearchHit *hit = g_object_get_data(G_OBJECT(job->button), "hit");
    GError *error = NULL;
    char *path = NULL;
    if (hit != NULL) {
        path = gtklip_preview_ensure(job->state->cache_dir, hit->file_path, hit->timestamp_seconds, &error);
    }
    job->path = path;
    job->error = path == NULL && error != NULL
                     ? g_strdup(gtklip_ui_error("preview", error, "No se pudo generar la vista previa del video."))
                     : NULL;
    g_clear_error(&error);
    g_idle_add(preview_done, job);
    return NULL;
}

static void preview_disarm(AppState *state) {
    if (state->preview_wait_id != 0) {
        g_source_remove(state->preview_wait_id);
        state->preview_wait_id = 0;
    }
    state->preview_gen++;
}

static void preview_begin(AppState *state, GtkWidget *button) {
    SearchHit *hit = g_object_get_data(G_OBJECT(button), "hit");
    if (hit == NULL || state->cache_dir == NULL) {
        return;
    }
    g_autofree char *cached = gtklip_preview_path(state->cache_dir, hit->file_path, hit->timestamp_seconds);
    if (g_file_test(cached, G_FILE_TEST_IS_REGULAR)) {
        preview_show(state, button, cached);
        return;
    }
    PreviewJob *job = g_new0(PreviewJob, 1);
    job->state = state;
    job->window = g_object_ref(state->window);
    job->button = g_object_ref(button);
    job->gen = state->preview_gen;
    GThread *thread = g_thread_new("gtklip-preview", preview_thread, job);
    g_thread_unref(thread);
}

static gboolean preview_wait_fired(gpointer data) {
    AppState *state = data;
    GtkWidget *button = state->preview_button;
    state->preview_wait_id = 0;
    if (state->closing || button == NULL || !GTK_IS_WIDGET(button)) {
        return G_SOURCE_REMOVE;
    }
    preview_begin(state, button);
    return G_SOURCE_REMOVE;
}

static void on_result_enter(GtkEventControllerMotion *controller, double x, double y, gpointer user_data) {
    (void)x;
    (void)y;
    AppState *state = user_data;
    if (state->preview_adjusting) {
        return;
    }
    GtkWidget *button = gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(controller));
    SearchHit *hit = button != NULL ? g_object_get_data(G_OBJECT(button), "hit") : NULL;
    if (hit == NULL || !is_video_path(hit->file_path) || state->cache_dir == NULL) {
        return;
    }
    if (state->preview_button == button) {
        return;
    }
    preview_restore(state->preview_button);
    preview_disarm(state);
    state->preview_button = button;
    state->preview_wait_id = g_timeout_add(180, preview_wait_fired, state);
}

static void on_result_leave(GtkEventControllerMotion *controller, gpointer user_data) {
    AppState *state = user_data;
    if (state->preview_adjusting) {
        return;
    }
    GtkWidget *button = gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(controller));
    if (button == NULL || state->preview_button != button) {
        return;
    }
    preview_disarm(state);
    preview_restore(button);
    state->preview_button = NULL;
}

static void on_result_destroy(GtkWidget *button, gpointer user_data) {
    AppState *state = user_data;
    preview_stop_tick(button);
    if (state->preview_button == button) {
        preview_disarm(state);
        state->preview_button = NULL;
    }
}

static void show_hits(AppState *state, GPtrArray *hits) {
    clear_results(state);
    if (hits == NULL || hits->len == 0) {
        set_status(state, state->search_mode == SEARCH_TEXT ? "No hay frases para esa búsqueda."
                           : state->search_mode == SEARCH_IMAGE ? "No hay escenas para esa imagen."
                                                                : "No hay escenas para esa búsqueda.");
        if (hits != NULL) {
            g_ptr_array_free(hits, TRUE);
        }
        return;
    }

    for (guint i = 0; i < hits->len; i++) {
        SearchHit *hit = hits->pdata[i];
        g_autofree char *base = g_path_get_basename(hit->file_path);
        g_autofree char *ts = format_timestamp(hit->timestamp_seconds);
        g_autofree char *caption = NULL;
        g_autofree char *tip = NULL;
        if (hit->quote != NULL) {
            caption = g_strdup_printf("%s\n%s  ·  audio", hit->quote, ts);
            tip = g_strdup_printf("%s\n%s\n%s", hit->file_path, ts, hit->quote);
        } else {
            caption = g_strdup_printf("%s\n%s  ·  %.3f", base, ts, hit->score);
            tip = g_strdup_printf("%s\n%s\nsimilitud %.3f", hit->file_path, ts, hit->score);
        }

        GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
        GtkWidget *slot = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
        gtk_widget_set_size_request(slot, CARD_W, CARD_H);
        GdkPixbuf *source = NULL;
        if (hit->thumbnail_path != NULL) {
            source = gdk_pixbuf_new_from_file(hit->thumbnail_path, NULL);
        }
        GdkPixbuf *still = fit_cover(source, CARD_W, CARD_H);
        if (source != NULL) {
            g_object_unref(source);
        }
        GtkWidget *picture = gtk_picture_new_for_pixbuf(still);
        gtk_widget_set_size_request(picture, CARD_W, CARD_H);
        gtk_picture_set_can_shrink(GTK_PICTURE(picture), FALSE);
        gtk_box_append(GTK_BOX(slot), picture);
        gtk_box_append(GTK_BOX(box), slot);

        GtkWidget *label = gtk_label_new(caption);
        gtk_label_set_justify(GTK_LABEL(label), GTK_JUSTIFY_CENTER);
        gtk_label_set_wrap(GTK_LABEL(label), TRUE);
        gtk_label_set_wrap_mode(GTK_LABEL(label), PANGO_WRAP_WORD_CHAR);
        gtk_label_set_max_width_chars(GTK_LABEL(label), 28);
        gtk_label_set_width_chars(GTK_LABEL(label), 28);
        gtk_label_set_lines(GTK_LABEL(label), 3);
        gtk_box_append(GTK_BOX(box), label);

        GtkWidget *button = gtk_button_new();
        gtk_button_set_child(GTK_BUTTON(button), box);
        gtk_widget_set_tooltip_text(button, tip);
        gtk_widget_set_halign(button, GTK_ALIGN_CENTER);
        gtk_widget_set_valign(button, GTK_ALIGN_START);
        g_object_set_data(G_OBJECT(button), "slot", slot);
        g_object_set_data_full(G_OBJECT(button), "still", still, g_object_unref);
        g_object_set_data_full(G_OBJECT(button), "hit", hit, (GDestroyNotify)search_hit_free);
        g_signal_connect(button, "destroy", G_CALLBACK(on_result_destroy), state);
        g_signal_connect(button, "clicked", G_CALLBACK(on_thumb_clicked), state);
        GtkGesture *right_click = gtk_gesture_click_new();
        gtk_gesture_single_set_button(GTK_GESTURE_SINGLE(right_click), GDK_BUTTON_SECONDARY);
        g_signal_connect(right_click, "pressed", G_CALLBACK(on_result_right_click), state);
        gtk_widget_add_controller(button, GTK_EVENT_CONTROLLER(right_click));
        if (is_video_path(hit->file_path)) {
            GtkEventController *motion = gtk_event_controller_motion_new();
            g_signal_connect(motion, "enter", G_CALLBACK(on_result_enter), state);
            g_signal_connect(motion, "leave", G_CALLBACK(on_result_leave), state);
            gtk_widget_add_controller(button, motion);
        }
        gtk_flow_box_insert(GTK_FLOW_BOX(state->flow), button, -1);
        hits->pdata[i] = NULL;
    }
    g_autofree char *message =
        g_strdup_printf("%u resultados %s.", hits->len, search_kind_label(state->search_mode));
    set_status(state, message);
    g_ptr_array_free(hits, TRUE);
    state->results_width = 0;
}

static void refresh_index_list(AppState *state);

static void refresh_idle_status(AppState *state) {
    refresh_index_list(state);
    int count = state->db != NULL ? db_frame_count(state->db) : 0;
    int said = state->db != NULL ? db_transcript_count(state->db) : 0;
    gboolean ready = count > 0 || said > 0;
    gtk_widget_set_sensitive(state->select, state->db != NULL);
    gtk_widget_set_visible(state->progress, FALSE);
    gtklip_search_bar_set_enabled(state->search, ready);
    if (state->mode_frames != NULL) {
        gtk_widget_set_sensitive(state->mode_frames, ready);
        gtk_widget_set_sensitive(state->mode_text, ready);
        gtk_widget_set_sensitive(state->mode_image, ready && count > 0);
    }
    if (!ready) {
        if (state->models_dir == NULL) {
            set_status(state,
                       "Faltan los archivos necesarios para analizar imágenes y texto. Reinstalá la aplicación o verificá la instalación.");
        } else {
            set_status(state, "Seleccioná videos o audios en la pestaña Indexado. Después elegí frames, texto o ambos.");
        }
        return;
    }
    gtklip_search_bar_set_enabled(state->search, TRUE);
    int pending = db_transcript_pending_count(state->db);
    g_autofree char *message = NULL;
    if (pending > 0) {
        message = g_strdup_printf("Hay %d escena%s. Falta el texto de %d video%s. Revisá la pestaña Indexado.",
                                  count, count == 1 ? "" : "s", pending, pending == 1 ? "" : "s");
    } else if (count > 0 && said > 0) {
        message = g_strdup_printf("Hay %d escena%s y %d frase%s.", count, count == 1 ? "" : "s", said,
                                  said == 1 ? "" : "s");
    } else if (count > 0) {
        message = g_strdup_printf("Hay %d escena%s.", count, count == 1 ? "" : "s");
    } else {
        message = g_strdup_printf("Hay %d frase%s.", said, said == 1 ? "" : "s");
    }
    set_status(state, message);
}

static void progress_from_worker(const char *status, double fraction, gpointer user_data) {
    AppState *state = user_data;
    g_mutex_lock(&state->mu);
    g_free(state->worker_status);
    state->worker_status = g_strdup(status);
    state->worker_pulse = fraction < 0.0;
    if (!state->worker_pulse) {
        state->worker_fraction = fraction;
    }
    g_mutex_unlock(&state->mu);
}

static gboolean suffix_is(const char *path, const char *ext) {
    g_autofree char *base = g_path_get_basename(path);
    gsize name_len = strlen(base);
    gsize ext_len = strlen(ext);
    if (name_len < ext_len) {
        return FALSE;
    }
    return g_ascii_strcasecmp(base + name_len - ext_len, ext) == 0;
}

static gboolean is_video_path(const char *path) {
    return suffix_is(path, ".mp4") || suffix_is(path, ".mkv") || suffix_is(path, ".webm");
}

static gboolean is_audio_path(const char *path) {
    return suffix_is(path, ".mp3") || suffix_is(path, ".wav") || suffix_is(path, ".flac") || suffix_is(path, ".ogg") ||
           suffix_is(path, ".opus") || suffix_is(path, ".m4a") || suffix_is(path, ".aac") || suffix_is(path, ".wma");
}

static GPtrArray *paths_matching(GPtrArray *paths, gboolean (*pred)(const char *)) {
    GPtrArray *out = g_ptr_array_new();
    for (guint i = 0; i < paths->len; i++) {
        const char *path = paths->pdata[i];
        if (pred(path)) {
            g_ptr_array_add(out, (gpointer)path);
        }
    }
    return out;
}

static gpointer process_selected_thread(gpointer data) {
    AppState *state = data;
    GPtrArray *picked = state->picked;
    state->picked = NULL;
    int job = state->job;
    GPtrArray *videos = paths_matching(picked, is_video_path);
    GError *error = NULL;
    gboolean ok = TRUE;
    gboolean indexed = FALSE;
    int frames_written = 0;

    if (job == JOB_FRAMES || job == JOB_BOTH) {
        if (videos->len == 0) {
            if (job == JOB_FRAMES) {
                ok = FALSE;
                g_set_error(&error, GTKLIP_ERROR, GTKLIP_ERR_USER,
                            "Esos archivos son de audio y no tienen frames. Elegí Solo texto.");
            }
        } else {
            IndexRequest request = {
                .db = state->db,
                .vision = &state->vision,
                .models_dir = state->models_dir,
                .cache_dir = state->cache_dir,
                .cancellable = state->cancel,
                .progress = progress_from_worker,
                .progress_data = state,
            };
            indexed = index_videos(&request, videos, &error);
            frames_written = request.frames_indexed;
            g_mutex_lock(&state->mu);
            state->videos_ok = request.videos_ok;
            state->videos_failed = request.videos_failed;
            state->frames_indexed = request.frames_indexed;
            g_mutex_unlock(&state->mu);
            if (!indexed && job == JOB_FRAMES) {
                ok = FALSE;
            } else if (!indexed) {
                g_clear_error(&error);
            }
            /* New frames leave the IVF index dirty; rebuild it here so the next
               visual search does not pay the k-means cost inside the query. */
            if (frames_written > 0) {
                progress_from_worker("Actualizando índice de búsqueda…", 0.98, state);
                GError *ivf_error = NULL;
                if (!ivf_rebuild(state->db, &ivf_error)) {
                    g_warning("[ivf] no se pudo reconstruir tras indexar: %s",
                              ivf_error != NULL ? ivf_error->message : "error desconocido");
                    g_clear_error(&ivf_error);
                }
            }
        }
    }

    if (ok && (job == JOB_TEXT || job == JOB_BOTH)) {
        TranscribeRequest request = {
            .db = state->db,
            .models_dir = state->models_dir,
            .cache_dir = state->cache_dir,
            .cancellable = state->cancel,
            .progress = progress_from_worker,
            .progress_data = state,
        };
        if (!transcribe_videos(&request, picked, &error)) {
            if (indexed) {
                const char *reason = gtklip_ui_error("transcribe", error, "No se pudo transcribir el audio.");
                GError *wrapped = NULL;
                g_set_error(&wrapped, GTKLIP_ERROR, GTKLIP_ERR_USER, "Los frames quedaron guardados. %s", reason);
                g_clear_error(&error);
                error = wrapped;
            }
            ok = FALSE;
        }
    }

    g_ptr_array_free(videos, FALSE);
    g_ptr_array_free(picked, TRUE);
    g_mutex_lock(&state->mu);
    state->worker_ok = ok;
    g_free(state->worker_error);
    state->worker_error = ok ? NULL : g_strdup(gtklip_ui_error("index", error, "No se pudo completar el indexado."));
    if (!ok && state->worker_status == NULL && state->worker_error != NULL) {
        state->worker_status = g_strdup(state->worker_error);
    }
    state->worker_done = TRUE;
    g_mutex_unlock(&state->mu);
    g_clear_error(&error);
    return NULL;
}

static gpointer search_thread(gpointer data) {
    AppState *state = data;
    GError *error = NULL;
    GPtrArray *hits = NULL;
    gboolean ok = TRUE;

    gboolean indexed = index_drop_missing(state->db, state->cache_dir, &error);
    if (!indexed) {
        ok = FALSE;
    } else if (state->worker_mode == SEARCH_TEXT) {
        progress_from_worker("Buscando en el texto…", 0.65, state);
        hits = search_transcript(state->db, state->query, 48, &error);
        ok = hits != NULL;
    } else if (state->worker_mode == SEARCH_IMAGE) {
        if (state->vision == NULL) {
            progress_from_worker("Cargando modelo de visión…", 0.2, state);
            g_autofree char *model = g_build_filename(state->models_dir, "clip-vision.onnx", NULL);
            state->vision = clip_vision_create(model, &error);
            if (state->vision == NULL) {
                ok = FALSE;
            }
        }
        if (ok) {
            progress_from_worker("Buscando por la imagen…", 0.65, state);
            float embed[GTKLIP_EMBED_DIM];
            if (!clip_vision_embed_file(state->vision, state->image_path, embed, &error)) {
                ok = FALSE;
            } else {
                hits = search_by_embedding(embed, state->db, 48, &error);
                ok = hits != NULL;
            }
        }
    } else if (state->text == NULL) {
        progress_from_worker("Cargando modelo de texto…", 0.2, state);
        g_autofree char *model = g_build_filename(state->models_dir, "mclip-text.onnx", NULL);
        g_autofree char *vocab = g_build_filename(state->models_dir, "mclip-vocab.txt", NULL);
        g_autofree char *dense = g_build_filename(state->models_dir, "mclip-dense.bin", NULL);
        state->text = mclip_text_create(model, vocab, dense, &error);
        if (state->text == NULL) {
            ok = FALSE;
        }
    }
    if (indexed && ok && state->worker_mode == SEARCH_FRAMES) {
        progress_from_worker("Buscando en los frames…", 0.65, state);
        hits = search_query(state->text, state->db, state->query, 48, &error);
        ok = hits != NULL;
    }
    g_mutex_lock(&state->mu);
    state->worker_ok = ok;
    state->hits = hits;
    g_free(state->worker_error);
    const char *search_fallback =
        state->worker_mode == SEARCH_IMAGE ? "No se pudo usar esa imagen. Probá con otro archivo JPG o PNG."
                                           : "No se pudo completar la búsqueda.";
    state->worker_error = ok ? NULL : g_strdup(gtklip_ui_error("search", error, search_fallback));
    state->worker_fraction = 1.0;
    state->worker_done = TRUE;
    g_mutex_unlock(&state->mu);
    g_clear_error(&error);
    return NULL;
}

static gboolean poll_worker(gpointer data);

static const char *preparing_label(WorkKind kind) {
    if (kind == WORK_INDEX) {
        return "Preparando indexado…";
    }
    if (kind == WORK_TRANSCRIBE) {
        return "Preparando transcripción…";
    }
    return "Preparando búsqueda…";
}

static void start_worker(AppState *state, WorkKind kind, GThreadFunc func) {
    g_mutex_lock(&state->mu);
    state->worker_done = FALSE;
    state->worker_ok = FALSE;
    state->worker_fraction = 0;
    state->worker_pulse = FALSE;
    g_free(state->worker_error);
    state->worker_error = NULL;
    g_free(state->worker_status);
    state->worker_status = g_strdup(preparing_label(kind));
    state->kind = kind;
    if (kind == WORK_SEARCH) {
        state->worker_mode = state->search_mode;
    }
    g_mutex_unlock(&state->mu);

    if (state->cancel != NULL) {
        g_object_unref(state->cancel);
    }
    state->cancel = g_cancellable_new();
    gtk_widget_set_sensitive(state->select, FALSE);
    if (kind != WORK_SEARCH) {
        gtklip_search_bar_set_enabled(state->search, FALSE);
    }
    gtk_widget_set_visible(state->progress, TRUE);
    gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(state->progress), 0);
    set_status(state, preparing_label(kind));
    state->thread = g_thread_new("gtklip-worker", func, state);
    state->poll_id = g_timeout_add(100, poll_worker, state);
}

static void finish_worker(AppState *state) {
    WorkKind kind = state->kind;
    gboolean ok = state->worker_ok;
    g_autofree char *worker_error = g_steal_pointer(&state->worker_error);
    GPtrArray *hits = state->hits;
    state->hits = NULL;
    state->kind = WORK_NONE;

    if (state->closing) {
        if (hits != NULL) {
            for (guint i = 0; i < hits->len; i++) {
                search_hit_free(hits->pdata[i]);
            }
            g_ptr_array_free(hits, TRUE);
        }
        return;
    }

    if (kind == WORK_SEARCH) {
        gboolean query_changed = state->next_query != NULL && g_strcmp0(state->next_query, state->query) != 0;
        gboolean image_changed = state->next_image != NULL && g_strcmp0(state->next_image, state->image_path) != 0;
        gboolean mode_changed = state->search_mode != state->worker_mode;
        if (state->search_mode == SEARCH_IMAGE && (image_changed || mode_changed)) {
            if (image_changed) {
                g_free(state->image_path);
                state->image_path = g_steal_pointer(&state->next_image);
            } else {
                g_clear_pointer(&state->next_image, g_free);
            }
            g_clear_pointer(&state->next_query, g_free);
            if (hits != NULL) {
                for (guint i = 0; i < hits->len; i++) {
                    search_hit_free(hits->pdata[i]);
                }
                g_ptr_array_free(hits, TRUE);
            }
            if (state->image_path == NULL || state->image_path[0] == '\0') {
                clear_results(state);
                refresh_idle_status(state);
                return;
            }
            start_worker(state, WORK_SEARCH, search_thread);
            return;
        }
        if (query_changed || mode_changed) {
            g_clear_pointer(&state->next_image, g_free);
            gboolean empty = FALSE;
            if (query_changed) {
                empty = state->next_query[0] == '\0';
                g_free(state->query);
                state->query = g_steal_pointer(&state->next_query);
            } else {
                g_clear_pointer(&state->next_query, g_free);
            }
            if (hits != NULL) {
                for (guint i = 0; i < hits->len; i++) {
                    search_hit_free(hits->pdata[i]);
                }
                g_ptr_array_free(hits, TRUE);
            }
            if (empty) {
                clear_results(state);
                refresh_idle_status(state);
                return;
            }
            start_worker(state, WORK_SEARCH, search_thread);
            return;
        }
        g_clear_pointer(&state->next_query, g_free);
        g_clear_pointer(&state->next_image, g_free);
        if (!ok) {
            set_status(state, worker_error != NULL ? worker_error : "La búsqueda falló.");
            refresh_idle_status(state);
            if (worker_error != NULL) {
                set_status(state, worker_error);
            }
            gtk_widget_set_visible(state->progress, FALSE);
            return;
        }
        show_hits(state, hits);
        gtk_widget_set_sensitive(state->select, state->db != NULL);
        gtklip_search_bar_set_enabled(state->search, TRUE);
        gtk_widget_set_visible(state->progress, FALSE);
        return;
    }

    if (!ok) {
        set_status(state, worker_error != NULL ? worker_error : "El indexado falló.");
    }
    refresh_idle_status(state);
    if (!ok && worker_error != NULL) {
        set_status(state, worker_error);
    }
}

static gboolean poll_worker(gpointer data) {
    AppState *state = data;
    g_mutex_lock(&state->mu);
    g_autofree char *status = g_strdup(state->worker_status);
    double fraction = state->worker_fraction;
    gboolean pulse = state->worker_pulse;
    gboolean done = state->worker_done;
    g_mutex_unlock(&state->mu);

    if (status != NULL && !state->closing) {
        set_status(state, status);
        if (pulse) {
            gtk_progress_bar_pulse(GTK_PROGRESS_BAR(state->progress));
        } else {
            gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(state->progress), CLAMP(fraction, 0.0, 1.0));
        }
    }
    if (!done) {
        return G_SOURCE_CONTINUE;
    }

    if (state->thread != NULL) {
        g_thread_join(state->thread);
        state->thread = NULL;
    }
    state->poll_id = 0;
    finish_worker(state);
    return G_SOURCE_REMOVE;
}

/* ---------- index browser ---------- */

static void on_index_row_menu(GtkGestureClick *gesture, gint n_press, gdouble x, gdouble y,
                              gpointer user_data);

static GtkWidget *make_index_row(AppState *state, const GtklipIndexRow *row) {
    /* Audio files can carry dimensions/codec from cover art, so "is video" is
     * decided by extension like the rest of the app does. */
    gboolean is_video = is_video_path(row->file_path);
    GtkWidget *list_row = gtk_list_box_row_new();
    g_object_set_data_full(G_OBJECT(list_row), "file-path", g_strdup(row->file_path), g_free);

    GtkWidget *grid = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(grid), 12);
    gtk_widget_set_margin_top(grid, 6);
    gtk_widget_set_margin_bottom(grid, 6);
    gtk_widget_set_margin_start(grid, 10);
    gtk_widget_set_margin_end(grid, 10);
    gtk_widget_set_hexpand(grid, TRUE);

    g_autofree char *base = g_path_get_basename(row->file_path);
    GtkWidget *name = gtk_label_new(base);
    gtk_label_set_xalign(GTK_LABEL(name), 0);
    gtk_label_set_ellipsize(GTK_LABEL(name), PANGO_ELLIPSIZE_MIDDLE);
    gtk_widget_set_hexpand(name, TRUE);
    gtk_widget_set_tooltip_text(name, row->file_path);
    gtk_grid_attach(GTK_GRID(grid), name, 0, 0, 1, 1);

    g_autofree char *scenes_text =
        is_video ? g_strdup_printf("%d", row->frame_count) : g_strdup("—");
    GtkWidget *scenes = gtk_label_new(scenes_text);
    gtk_label_set_xalign(GTK_LABEL(scenes), 1);
    gtk_widget_set_halign(scenes, GTK_ALIGN_END);
    gtk_widget_set_size_request(scenes, 56, -1);
    gtk_widget_add_css_class(scenes, "dim-label");
    g_autofree char *scenes_tip = is_video
                                     ? g_strdup_printf("%d escenas indexadas", row->frame_count)
                                     : g_strdup("Archivo de audio: no tiene frames");
    gtk_widget_set_tooltip_text(scenes, scenes_tip);
    gtk_grid_attach(GTK_GRID(grid), scenes, 1, 0, 1, 1);

    g_autofree char *text_buf = NULL;
    const char *text_status;
    g_autofree char *text_tip = NULL;
    if (row->transcript_status == NULL) {
        text_status = "pendiente";
        text_tip = g_strdup("Todavía no se transcribió el audio");
    } else if (g_strcmp0(row->transcript_status, "no-audio") == 0) {
        text_status = "sin audio";
        text_tip = g_strdup("El archivo no tiene pista de audio");
    } else {
        text_buf = g_strdup_printf("%d frases", row->segment_count);
        text_status = text_buf;
        text_tip = g_strdup("Audio transcripto y buscable por texto");
    }
    GtkWidget *text = gtk_label_new(text_status);
    gtk_label_set_xalign(GTK_LABEL(text), 1);
    gtk_widget_set_halign(text, GTK_ALIGN_END);
    gtk_widget_set_size_request(text, 110, -1);
    gtk_widget_set_tooltip_text(text, text_tip);
    gtk_grid_attach(GTK_GRID(grid), text, 2, 0, 1, 1);

    g_autofree char *dur = format_timestamp(row->duration_seconds);
    GtkWidget *duration = gtk_label_new(dur);
    gtk_label_set_xalign(GTK_LABEL(duration), 1);
    gtk_widget_set_halign(duration, GTK_ALIGN_END);
    gtk_widget_set_size_request(duration, 64, -1);
    gtk_widget_add_css_class(duration, "dim-label");
    gtk_grid_attach(GTK_GRID(grid), duration, 3, 0, 1, 1);

    gtk_list_box_row_set_child(GTK_LIST_BOX_ROW(list_row), grid);

    GtkGesture *gesture = gtk_gesture_click_new();
    gtk_gesture_single_set_button(GTK_GESTURE_SINGLE(gesture), GDK_BUTTON_SECONDARY);
    g_signal_connect(gesture, "pressed", G_CALLBACK(on_index_row_menu), state);
    gtk_widget_add_controller(list_row, GTK_EVENT_CONTROLLER(gesture));
    return list_row;
}

static void refresh_index_list(AppState *state) {
    if (state->index_list == NULL) {
        return;
    }
    GtkWidget *child;
    while ((child = gtk_widget_get_first_child(state->index_list)) != NULL) {
        gtk_list_box_remove(GTK_LIST_BOX(state->index_list), child);
    }
    if (state->db == NULL) {
        if (state->index_summary != NULL) {
            gtk_label_set_text(GTK_LABEL(state->index_summary), "");
        }
        return;
    }
    GError *error = NULL;
    GPtrArray *rows = db_index_report(state->db, &error);
    if (rows == NULL) {
        g_clear_error(&error);
        return;
    }
    int total_frames = 0;
    int total_segments = 0;
    int pending_text = 0;
    int pending_frames = 0;
    guint file_count = rows->len;
    for (guint i = 0; i < rows->len; i++) {
        GtklipIndexRow *row = rows->pdata[i];
        total_frames += row->frame_count;
        total_segments += row->segment_count;
        if (row->transcript_status == NULL) {
            pending_text++;
        }
        if (is_video_path(row->file_path) && row->frame_count == 0) {
            pending_frames++;
        }
        gtk_list_box_append(GTK_LIST_BOX(state->index_list), make_index_row(state, row));
    }
    g_ptr_array_free(rows, TRUE);

    if (state->index_summary != NULL) {
        GString *pending = g_string_new("");
        if (pending_text > 0) {
            g_string_append_printf(pending, " · %d sin texto", pending_text);
        }
        if (pending_frames > 0) {
            g_string_append_printf(pending, " · %d sin escenas", pending_frames);
        }
        g_autofree char *summary = g_strdup_printf("%u archivo%s · %d escena%s · %d frase%s%s",
                                                   file_count, file_count == 1 ? "" : "s",
                                                   total_frames, total_frames == 1 ? "" : "s",
                                                   total_segments, total_segments == 1 ? "" : "s",
                                                   pending->str);
        g_string_free(pending, TRUE);
        gtk_label_set_text(GTK_LABEL(state->index_summary), summary);
    }
}

static void reindex_file(AppState *state, const char *path, int job) {
    if (state->db == NULL || state->thread != NULL) {
        set_status(state, "Esperá a que termine el trabajo en curso.");
        return;
    }
    GError *error = NULL;
    gboolean ok = job == JOB_BOTH   ? db_delete_file(state->db, path, &error)
                  : job == JOB_FRAMES ? db_delete_file_frames(state->db, path, &error)
                                      : db_delete_file_transcript(state->db, path, &error);
    if (!ok) {
        set_status(state, gtklip_ui_error("index", error, "No se pudo preparar la reindexación."));
        g_clear_error(&error);
        return;
    }
    state->picked = g_ptr_array_new_with_free_func(g_free);
    g_ptr_array_add(state->picked, g_strdup(path));
    state->job = job;
    clear_results(state);
    start_worker(state, job == JOB_TEXT ? WORK_TRANSCRIBE : WORK_INDEX, process_selected_thread);
}

static void reveal_in_files(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return;
    }
#ifdef G_OS_WIN32
    g_autofree char *cmd = g_strdup_printf("explorer /select,\"%s\"", path);
    g_spawn_command_line_async(cmd, NULL);
#else
    gboolean shown = FALSE;
    GError *error = NULL;
    g_autofree char *uri = g_filename_to_uri(path, NULL, &error);
    if (uri != NULL) {
        g_autoptr(GDBusConnection) bus = g_bus_get_sync(G_BUS_TYPE_SESSION, NULL, &error);
        if (bus != NULL) {
            const char *strv[] = {uri, NULL};
            g_autoptr(GVariant) uris = g_variant_new_strv((const char * const *)strv, 1);
            g_autoptr(GVariant) startup = g_variant_new_string("");
            GVariant *children[] = {uris, startup};
            g_autoptr(GVariant) params = g_variant_new_tuple(children, 2);
            g_autoptr(GVariant) reply =
                g_dbus_connection_call_sync(bus, "org.freedesktop.FileManager1", "/org/freedesktop/FileManager1",
                                            "org.freedesktop.FileManager1", "ShowItems", params, NULL,
                                            G_DBUS_CALL_FLAGS_NONE, 3000, NULL, &error);
            shown = reply != NULL;
        }
        g_clear_error(&error);
    }
    if (!shown) {
        /* Fallback: open the containing folder in the default file manager. */
        g_autofree char *dir = g_path_get_dirname(path);
        g_autofree char *dir_uri = g_filename_to_uri(dir, NULL, NULL);
        if (dir_uri != NULL) {
            g_app_info_launch_default_for_uri(dir_uri, NULL, NULL);
        }
    }
#endif
}

static gpointer ivf_rebuild_worker(gpointer data) {
    AppState *state = data;
    progress_from_worker("Actualizando índice de búsqueda…", -1.0, state);
    GError *ivf_error = NULL;
    gboolean ok = ivf_rebuild(state->db, &ivf_error);
    if (!ok) {
        g_warning("[ivf] no se pudo reconstruir tras quitar del índice: %s",
                  ivf_error != NULL ? ivf_error->message : "error desconocido");
    }
    g_mutex_lock(&state->mu);
    state->worker_ok = ok;
    g_free(state->worker_error);
    state->worker_error =
        ok ? NULL : g_strdup("No se pudo actualizar el índice de búsqueda; la próxima búsqueda lo reintenta.");
    state->worker_done = TRUE;
    g_mutex_unlock(&state->mu);
    g_clear_error(&ivf_error);
    return NULL;
}

static void index_remove_file(AppState *state, const char *path) {
    if (state->db == NULL) {
        return;
    }
    if (state->thread != NULL) {
        set_status(state, "Esperá a que termine el trabajo en curso.");
        return;
    }
    GError *error = NULL;
    if (!db_delete_file(state->db, path, &error)) {
        set_status(state, gtklip_ui_error("index", error, "No se pudo quitar el archivo del índice."));
        g_clear_error(&error);
        return;
    }
    gtklip_cache_forget_file(state->cache_dir, path);
    clear_results(state);
    /* Deleting frames dirties the IVF index; rebuild in the worker thread so
       the next visual search stays fast and shutdown can join it safely. */
    if (state->thread == NULL) {
        start_worker(state, WORK_INDEX, ivf_rebuild_worker);
    } else {
        refresh_idle_status(state);
    }
}

static void on_index_menu_clicked(GtkButton *button, gpointer popover_widget) {
    GtkWidget *popover = popover_widget;
    AppState *state = g_object_get_data(G_OBJECT(popover), "state");
    const char *path = g_object_get_data(G_OBJECT(popover), "file-path");
    int job = GPOINTER_TO_INT(g_object_get_data(G_OBJECT(button), "job"));
    /* popdown() can destroy the popover (and its file-path data) before the
     * action runs, so the path must be copied first. */
    g_autofree char *owned_path = path != NULL ? g_strdup(path) : NULL;
    gtk_popover_popdown(GTK_POPOVER(popover));
    if (state == NULL || owned_path == NULL) {
        return;
    }
    if (job == JOB_REMOVE) {
        index_remove_file(state, owned_path);
    } else if (job == JOB_REVEAL) {
        reveal_in_files(owned_path);
    } else {
        reindex_file(state, owned_path, job);
    }
}

static void on_index_popover_closed(GtkPopover *popover, gpointer user_data) {
    (void)user_data;
    gtk_widget_unparent(GTK_WIDGET(popover));
}

static void index_menu_item(GtkWidget *box, const char *label, int job, GtkWidget *popover) {
    GtkWidget *button = gtk_button_new_with_label(label);
    gtk_button_set_has_frame(GTK_BUTTON(button), FALSE);
    gtk_widget_set_halign(button, GTK_ALIGN_FILL);
    if (job == JOB_REMOVE) {
        gtk_widget_add_css_class(button, "destructive-action");
    }
    g_object_set_data(G_OBJECT(button), "job", GINT_TO_POINTER(job));
    g_signal_connect(button, "clicked", G_CALLBACK(on_index_menu_clicked), popover);
    gtk_box_append(GTK_BOX(box), button);
}

static void on_index_row_menu(GtkGestureClick *gesture, gint n_press, gdouble x, gdouble y,
                              gpointer user_data) {
    (void)n_press;
    (void)x;
    (void)y;
    AppState *state = user_data;
    GtkWidget *row = gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(gesture));
    const char *path = g_object_get_data(G_OBJECT(row), "file-path");
    if (path == NULL) {
        return;
    }
    if (state->thread != NULL) {
        set_status(state, "Esperá a que termine el trabajo en curso.");
        return;
    }

    GtkWidget *popover = gtk_popover_new();
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_widget_set_margin_top(box, 4);
    gtk_widget_set_margin_bottom(box, 4);
    gtk_popover_set_child(GTK_POPOVER(popover), box);
    g_object_set_data(G_OBJECT(popover), "state", state);
    g_object_set_data_full(G_OBJECT(popover), "file-path", g_strdup(path), g_free);
    g_signal_connect(popover, "closed", G_CALLBACK(on_index_popover_closed), NULL);

    index_menu_item(box, "Reindexar frames", JOB_FRAMES, popover);
    index_menu_item(box, "Reindexar texto", JOB_TEXT, popover);
    index_menu_item(box, "Reindexar todo", JOB_BOTH, popover);
    GtkWidget *separator = gtk_separator_new(GTK_ORIENTATION_HORIZONTAL);
    gtk_box_append(GTK_BOX(box), separator);
    index_menu_item(box, "Revelar en archivos", JOB_REVEAL, popover);
    index_menu_item(box, "Quitar del índice", JOB_REMOVE, popover);

    gtk_widget_set_parent(popover, row);
    gtk_popover_popup(GTK_POPOVER(popover));
}

static void on_search_full(const char *query, AppState *state, gboolean force) {
    if (state->db == NULL || state->kind == WORK_INDEX || state->kind == WORK_TRANSCRIBE) {
        return;
    }
    const char *trimmed = query != NULL ? query : "";
    while (*trimmed == ' ' || *trimmed == '\t') {
        trimmed++;
    }
    if (*trimmed == '\0') {
        if (state->search_mode == SEARCH_IMAGE) {
            return;
        }
        if (state->thread != NULL) {
            g_free(state->next_query);
            state->next_query = g_strdup("");
            g_clear_pointer(&state->next_image, g_free);
            return;
        }
        clear_results(state);
        refresh_idle_status(state);
        return;
    }
    if (state->search_mode == SEARCH_IMAGE) {
        state->mode_updating = TRUE;
        gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(state->mode_frames), TRUE);
        gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(state->mode_text), FALSE);
        state->mode_updating = FALSE;
        state->search_mode = SEARCH_FRAMES;
        gtk_widget_remove_css_class(state->mode_image, "suggested-action");
    }
    if (state->search_mode == SEARCH_FRAMES && state->models_dir == NULL) {
        g_warning("[models] No se encontraron los modelos CLIP. Ejecutá scripts/fetch-deps.sh o definí GTKLIP_MODEL_DIR.");
        set_status(state,
                   "Faltan los archivos necesarios para analizar imágenes y texto. Reinstalá la aplicación o verificá la instalación.");
        return;
    }
    if (state->thread != NULL) {
        g_free(state->next_query);
        state->next_query = g_strdup(trimmed);
        g_clear_pointer(&state->next_image, g_free);
        return;
    }
    if (!force && g_strcmp0(state->query, trimmed) == 0 && state->worker_mode == state->search_mode &&
        state->kind == WORK_NONE) {
        GtkWidget *child = gtk_widget_get_first_child(state->flow);
        if (child != NULL) {
            return;
        }
    }
    g_free(state->query);
    state->query = g_strdup(trimmed);
    start_worker(state, WORK_SEARCH, search_thread);
}

static void on_search(const char *query, gpointer user_data) {
    on_search_full(query, user_data, FALSE);
}

static void on_search_mode(GtkToggleButton *button, gpointer user_data) {
    AppState *state = user_data;
    if (state->mode_updating) {
        return;
    }
    if (!gtk_toggle_button_get_active(button)) {
        GtkWidget *other = button == GTK_TOGGLE_BUTTON(state->mode_frames) ? state->mode_text : state->mode_frames;
        if (!gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(other))) {
            state->mode_updating = TRUE;
            gtk_toggle_button_set_active(button, TRUE);
            state->mode_updating = FALSE;
        }
        return;
    }
    gboolean frames = button == GTK_TOGGLE_BUTTON(state->mode_frames);
    state->mode_updating = TRUE;
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(frames ? state->mode_text : state->mode_frames), FALSE);
    state->mode_updating = FALSE;
    state->search_mode = frames ? SEARCH_FRAMES : SEARCH_TEXT;
    gtk_widget_remove_css_class(state->mode_image, "suggested-action");
    gtklip_search_bar_set_placeholder(state->search, frames ? "Describí una escena…" : "Buscá lo que se dijo…");
    const char *text = gtk_editable_get_text(GTK_EDITABLE(state->search));
    on_search_full(text, state, TRUE);
}

static void on_job_response(GtkDialog *dialog, int response, gpointer user_data) {
    AppState *state = user_data;
    if ((response == JOB_FRAMES || response == JOB_TEXT || response == JOB_BOTH) && state->thread == NULL &&
        state->picked != NULL) {
        state->job = response;
        clear_results(state);
        start_worker(state, response == JOB_TEXT ? WORK_TRANSCRIBE : WORK_INDEX, process_selected_thread);
    } else if (state->thread == NULL && state->picked != NULL) {
        g_ptr_array_free(state->picked, TRUE);
        state->picked = NULL;
    }
    gtk_window_destroy(GTK_WINDOW(dialog));
}

static void on_videos_response(GtkNativeDialog *dialog, int response, gpointer user_data) {
    AppState *state = user_data;
    if (response == GTK_RESPONSE_ACCEPT && state->thread == NULL && state->db != NULL) {
        GListModel *files = gtk_file_chooser_get_files(GTK_FILE_CHOOSER(dialog));
        GPtrArray *paths = g_ptr_array_new_with_free_func(g_free);
        GHashTable *seen = g_hash_table_new(g_str_hash, g_str_equal);
        guint n = g_list_model_get_n_items(files);
        for (guint i = 0; i < n; i++) {
            GFile *file = g_list_model_get_item(files, i);
            char *path = g_file_get_path(file);
            g_object_unref(file);
            if (path == NULL || (!is_video_path(path) && !is_audio_path(path)) || g_hash_table_contains(seen, path)) {
                g_free(path);
                continue;
            }
            g_hash_table_add(seen, path);
            g_ptr_array_add(paths, path);
        }
        g_hash_table_destroy(seen);
        g_object_unref(files);
        if (paths->len == 0) {
            set_status(state, "No elegiste videos (.mp4, .mkv, .webm) ni audios (.mp3, .wav, .flac, .ogg, .m4a).");
            g_ptr_array_free(paths, TRUE);
        } else {
            if (state->picked != NULL) {
                g_ptr_array_free(state->picked, TRUE);
            }
            state->picked = paths;
            GtkWidget *choice = gtk_dialog_new_with_buttons(
                "Elegí que generar", GTK_WINDOW(state->window), GTK_DIALOG_MODAL | GTK_DIALOG_DESTROY_WITH_PARENT,
                "Solo frames", JOB_FRAMES, "Solo texto", JOB_TEXT, "Frames y texto", JOB_BOTH, "Cancelar",
                GTK_RESPONSE_CANCEL, NULL);
            GtkWidget *label = gtk_label_new(
                "Solo frames: cuando importa cómo se ve la escena y no lo que se dice, o cuando el audio de ese "
                "archivo ya está transcrito. \n\n"
                "Solo texto: grabaciones largas, clases, reuniones. La búsqueda encuentra "
                "palabras dichas.\n\n"
                "Frames y texto: el video importa por la imagen y por lo que se escucha. Es la opción más lenta.\n\n"
                "Un archivo de audio no tiene frames.");
            gtk_label_set_wrap(GTK_LABEL(label), TRUE);
            gtk_label_set_xalign(GTK_LABEL(label), 0);
            gtk_label_set_max_width_chars(GTK_LABEL(label), 52);
            gtk_widget_set_margin_top(label, 12);
            gtk_widget_set_margin_bottom(label, 12);
            gtk_widget_set_margin_start(label, 12);
            gtk_widget_set_margin_end(label, 12);
            gtk_box_append(GTK_BOX(gtk_dialog_get_content_area(GTK_DIALOG(choice))), label);
            g_signal_connect(choice, "response", G_CALLBACK(on_job_response), state);
            gtk_widget_show(choice);
        }
    }
    gtk_native_dialog_destroy(dialog);
}

static void add_pattern_pair(GtkFileFilter *filter, const char *ext) {
    g_autofree char *lower = g_strdup_printf("*.%s", ext);
    g_autofree char *upper = g_ascii_strup(lower, -1);
    gtk_file_filter_add_pattern(filter, lower);
    gtk_file_filter_add_pattern(filter, upper);
}

static void open_file_picker(AppState *state) {
    GtkFileChooserNative *native = gtk_file_chooser_native_new(
        "Seleccionar videos o audios", GTK_WINDOW(state->window), GTK_FILE_CHOOSER_ACTION_OPEN, "_Elegir",
        "_Cancelar");
    gtk_file_chooser_set_select_multiple(GTK_FILE_CHOOSER(native), TRUE);
    GtkFileFilter *filter = gtk_file_filter_new();
    gtk_file_filter_set_name(filter, "Videos y audios");
    const char *exts[] = {"mp4", "mkv", "webm", "mp3", "wav", "flac", "ogg", "opus", "m4a", "aac", "wma"};
    for (guint i = 0; i < G_N_ELEMENTS(exts); i++) {
        add_pattern_pair(filter, exts[i]);
    }
    gtk_file_chooser_add_filter(GTK_FILE_CHOOSER(native), filter);
    gtk_file_chooser_set_filter(GTK_FILE_CHOOSER(native), filter);
    g_autofree char *folder = state->db != NULL ? db_meta_get(state->db, "folder") : NULL;
    if (folder != NULL) {
        GFile *dir = g_file_new_for_path(folder);
        gtk_file_chooser_set_current_folder(GTK_FILE_CHOOSER(native), dir, NULL);
        g_object_unref(dir);
    }
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(native), TRUE);
    g_signal_connect(native, "response", G_CALLBACK(on_videos_response), state);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(native));
}

static void begin_image_search(AppState *state, char *path) {
    state->mode_updating = TRUE;
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(state->mode_frames), FALSE);
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(state->mode_text), FALSE);
    state->mode_updating = FALSE;
    state->search_mode = SEARCH_IMAGE;
    gtk_widget_add_css_class(state->mode_image, "suggested-action");
    g_clear_pointer(&state->next_query, g_free);
    if (state->thread != NULL) {
        g_free(state->next_image);
        state->next_image = path;
        return;
    }
    g_free(state->image_path);
    state->image_path = path;
    start_worker(state, WORK_SEARCH, search_thread);
}

static void on_image_response(GtkNativeDialog *dialog, int response, gpointer user_data) {
    AppState *state = user_data;
    if (response == GTK_RESPONSE_ACCEPT && state->db != NULL && state->kind != WORK_INDEX &&
        state->kind != WORK_TRANSCRIBE) {
        GFile *file = gtk_file_chooser_get_file(GTK_FILE_CHOOSER(dialog));
        char *path = file != NULL ? g_file_get_path(file) : NULL;
        if (file != NULL) {
            g_object_unref(file);
        }
        if (path == NULL) {
            set_status(state, "No se pudo leer la imagen elegida.");
        } else if (db_frame_count(state->db) <= 0) {
            set_status(state, "Indexá frames para buscar con una imagen.");
            g_free(path);
        } else {
            begin_image_search(state, path);
        }
    }
    gtk_native_dialog_destroy(dialog);
}

static void on_image_clicked(GtkButton *button, gpointer user_data) {
    (void)button;
    AppState *state = user_data;
    if (state->db == NULL || state->kind == WORK_INDEX || state->kind == WORK_TRANSCRIBE) {
        return;
    }
    if (state->models_dir == NULL) {
        g_warning("[models] No se encontraron los modelos CLIP. Ejecutá scripts/fetch-deps.sh o definí GTKLIP_MODEL_DIR.");
        set_status(state,
                   "Faltan los archivos necesarios para analizar imágenes y texto. Reinstalá la aplicación o verificá la instalación.");
        return;
    }
    if (db_frame_count(state->db) <= 0) {
        set_status(state, "Indexá frames para buscar con una imagen.");
        return;
    }
    GtkFileChooserNative *native = gtk_file_chooser_native_new(
        "Elegir una imagen de referencia", GTK_WINDOW(state->window), GTK_FILE_CHOOSER_ACTION_OPEN, "_Buscar",
        "_Cancelar");
    GtkFileFilter *filter = gtk_file_filter_new();
    gtk_file_filter_set_name(filter, "Imágenes");
    const char *exts[] = {"jpg", "jpeg", "png", "webp", "gif", "bmp"};
    for (guint i = 0; i < G_N_ELEMENTS(exts); i++) {
        add_pattern_pair(filter, exts[i]);
    }
    gtk_file_chooser_add_filter(GTK_FILE_CHOOSER(native), filter);
    gtk_file_chooser_set_filter(GTK_FILE_CHOOSER(native), filter);
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(native), TRUE);
    g_signal_connect(native, "response", G_CALLBACK(on_image_response), state);
    gtk_native_dialog_show(GTK_NATIVE_DIALOG(native));
}

static void on_select_clicked(GtkButton *button, gpointer user_data) {
    (void)button;
    AppState *state = user_data;
    if (state->thread != NULL || state->db == NULL) {
        return;
    }
    open_file_picker(state);
}

static void sync_result_columns(AppState *state) {
    if (state->results_scroll == NULL || state->flow == NULL) {
        return;
    }
    int width = gtk_widget_get_width(state->results_scroll);
    if (width < 32) {
        return;
    }
    /* Natural width of the button, not the allocated flow-box child.
       The child grows to the row and that measurement collapses the grid to one column. */
    int card = CARD_W + 18;
    GtkWidget *flow_child = gtk_widget_get_first_child(state->flow);
    GtkWidget *button = flow_child != NULL ? gtk_widget_get_first_child(flow_child) : NULL;
    if (button != NULL) {
        int nat = 0;
        gtk_widget_measure(button, GTK_ORIENTATION_HORIZONTAL, -1, NULL, &nat, NULL, NULL);
        if (nat > 2 && nat < width) {
            card = nat;
        }
    }
    int spacing = 8;
    int cols = (width + spacing) / (card + spacing);
    if (cols < 1) {
        cols = 1;
    }
    int used = cols * card + (cols - 1) * spacing;
    if (used > width && cols > 1) {
        cols--;
        used = cols * card + (cols - 1) * spacing;
    }
    int side = MAX(0, (width - used) / 2);
    if (width == state->results_width && side == gtk_widget_get_margin_start(state->flow) &&
        gtk_flow_box_get_max_children_per_line(GTK_FLOW_BOX(state->flow)) == (guint)cols) {
        return;
    }
    state->results_width = width;
    gtk_flow_box_set_min_children_per_line(GTK_FLOW_BOX(state->flow), 1);
    gtk_flow_box_set_max_children_per_line(GTK_FLOW_BOX(state->flow), (guint)cols);
    gtk_widget_set_margin_start(state->flow, side);
    gtk_widget_set_margin_end(state->flow, side);
}

static gboolean work_in_progress(const AppState *state) {
    return state->thread != NULL || state->cut_job != NULL || state->cut_thread != NULL;
}

static void on_close_confirm(GtkDialog *dialog, int response, gpointer user_data) {
    AppState *state = user_data;
    state->close_dialog = NULL;
    gtk_window_destroy(GTK_WINDOW(dialog));
    if (response != GTK_RESPONSE_ACCEPT || state->closing) {
        return;
    }
    if (state->cancel != NULL) {
        g_cancellable_cancel(state->cancel);
    }
    if (state->cut_cancel != NULL) {
        g_cancellable_cancel(state->cut_cancel);
    }
    state->allow_close = TRUE;
    gtk_window_close(GTK_WINDOW(state->window));
}

static gboolean on_close_request(GtkWindow *window, gpointer user_data) {
    AppState *state = user_data;
    if (state->allow_close || state->closing || !work_in_progress(state)) {
        return FALSE;
    }
    if (state->close_dialog != NULL) {
        return TRUE;
    }
    GtkWidget *dialog = gtk_dialog_new_with_buttons(
        "Cerrar gtklip", window, GTK_DIALOG_MODAL | GTK_DIALOG_DESTROY_WITH_PARENT, "Seguir", GTK_RESPONSE_CANCEL,
        "Cerrar", GTK_RESPONSE_ACCEPT, NULL);
    gtk_dialog_set_default_response(GTK_DIALOG(dialog), GTK_RESPONSE_CANCEL);
    GtkWidget *close = gtk_dialog_get_widget_for_response(GTK_DIALOG(dialog), GTK_RESPONSE_ACCEPT);
    if (close != NULL) {
        gtk_widget_add_css_class(close, "destructive-action");
    }
    GtkWidget *label = gtk_label_new("Hay un trabajo en curso. Si cerrás, se interrumpe.");
    gtk_label_set_wrap(GTK_LABEL(label), TRUE);
    gtk_label_set_xalign(GTK_LABEL(label), 0);
    gtk_label_set_max_width_chars(GTK_LABEL(label), 36);
    gtk_widget_set_margin_top(label, 12);
    gtk_widget_set_margin_bottom(label, 12);
    gtk_widget_set_margin_start(label, 12);
    gtk_widget_set_margin_end(label, 12);
    gtk_box_append(GTK_BOX(gtk_dialog_get_content_area(GTK_DIALOG(dialog))), label);
    state->close_dialog = dialog;
    g_signal_connect(dialog, "response", G_CALLBACK(on_close_confirm), state);
    gtk_widget_show(dialog);
    return TRUE;
}

static gboolean results_tick(GtkWidget *widget, GdkFrameClock *clock, gpointer user_data) {
    (void)widget;
    (void)clock;
    sync_result_columns(user_data);
    return G_SOURCE_CONTINUE;
}

static void on_window_destroy(GtkWidget *widget, gpointer user_data) {
    (void)widget;
    AppState *state = user_data;
    state->closing = TRUE;
    if (state->results_tick != 0 && state->results_scroll != NULL) {
        gtk_widget_remove_tick_callback(state->results_scroll, state->results_tick);
        state->results_tick = 0;
    }
    if (state->cut_cancel != NULL) {
        g_cancellable_cancel(state->cut_cancel);
    }
    if (state->cut_job != NULL) {
        CutJob *job = state->cut_job;
        g_mutex_lock(&job->mu);
        job->state = NULL;
        g_mutex_unlock(&job->mu);
        state->cut_job = NULL;
    }
    if (state->cut_pulse != 0) {
        g_source_remove(state->cut_pulse);
        state->cut_pulse = 0;
    }
    if (state->cut_thread != NULL) {
        g_thread_join(state->cut_thread);
        state->cut_thread = NULL;
    }
    if (state->dl_download != NULL) {
        gtklip_model_download_free(state->dl_download);
        state->dl_download = NULL;
    }
    g_clear_object(&state->cut_cancel);
    preview_disarm(state);
    state->preview_button = NULL;
    if (state->flow != NULL) {
        GtkWidget *child = gtk_widget_get_first_child(state->flow);
        while (child != NULL) {
            preview_restore(result_button(child));
            child = gtk_widget_get_next_sibling(child);
        }
    }
    if (state->poll_id != 0) {
        g_source_remove(state->poll_id);
        state->poll_id = 0;
    }
    if (state->cancel != NULL) {
        g_cancellable_cancel(state->cancel);
    }
    if (state->thread != NULL) {
        g_thread_join(state->thread);
        state->thread = NULL;
    }
}

static void state_free(gpointer data) {
    AppState *state = data;
    db_close(state->db);
    clip_vision_free(state->vision);
    mclip_text_free(state->text);
    g_free(state->models_dir);
    g_free(state->cache_dir);
    g_free(state->folder);
    g_free(state->query);
    g_free(state->next_query);
    g_free(state->image_path);
    g_free(state->next_image);
    g_free(state->worker_status);
    g_free(state->worker_error);
    if (state->picked != NULL) {
        g_ptr_array_free(state->picked, TRUE);
    }
    if (state->hits != NULL) {
        for (guint i = 0; i < state->hits->len; i++) {
            search_hit_free(state->hits->pdata[i]);
        }
        g_ptr_array_free(state->hits, TRUE);
    }
    if (state->cancel != NULL) {
        g_object_unref(state->cancel);
    }
    g_mutex_clear(&state->mu);
    g_free(state);
}

/* ---------- first-run onboarding ---------- */

static gboolean onboarding_should_show(AppState *state) {
    if (state->db == NULL) {
        return FALSE;
    }
    g_autofree char *seen = db_meta_get(state->db, "onboarding_seen");
    if (seen != NULL) {
        return FALSE;
    }
    return db_file_count(state->db) == 0;
}

static void mark_onboarding_seen(AppState *state) {
    if (state->db == NULL) {
        return;
    }
    GError *error = NULL;
    if (!db_meta_set(state->db, "onboarding_seen", "1", &error)) {
        g_warning("[onboarding] no se pudo guardar la marca: %s",
                  error != NULL ? error->message : "error desconocido");
        g_clear_error(&error);
    }
}

static void on_onboarding_done(gpointer user_data) {
    AppState *state = user_data;
    mark_onboarding_seen(state);
    if (state->onboarding != NULL) {
        gtk_widget_set_visible(state->onboarding, FALSE);
    }
}

static void maybe_show_onboarding(AppState *state) {
    if (state->onboarding != NULL && !gtk_widget_get_visible(state->onboarding) && onboarding_should_show(state)) {
        gtk_widget_set_visible(state->onboarding, TRUE);
    }
}

/* ---------- first-run model download ---------- */

static void dl_progress(const char *label, double fraction, gpointer user_data) {
    AppState *state = user_data;
    if (label != NULL) {
        gtk_label_set_text(GTK_LABEL(state->dl_label), label);
    }
    if (fraction >= 0.0 && fraction <= 1.0) {
        gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(state->dl_bar), fraction);
    }
}

static void dl_done(gboolean ok, const char *error_message, gpointer user_data) {
    AppState *state = user_data;
    state->dl_active = FALSE;
    gtklip_model_download_free(state->dl_download);
    state->dl_download = NULL;
    gtk_widget_set_visible(state->dl_overlay, FALSE);
    if (ok) {
        g_free(state->models_dir);
        state->models_dir = gtklip_models_dir();
        refresh_idle_status(state);
        set_status(state, "Modelos listos. Ya podés indexar y buscar.");
        maybe_show_onboarding(state);
    } else {
        set_status(state, gtklip_ui_error("model-download", NULL,
                                          error_message != NULL ? error_message
                                                                : "No se pudieron descargar los modelos. Revisá tu conexión e intentá de nuevo."));
    }
}

static void on_dl_cancel(GtkButton *button, gpointer user_data) {
    (void)button;
    AppState *state = user_data;
    if (state->dl_download != NULL) {
        gtklip_model_download_cancel(state->dl_download);
    }
}

static void start_model_download(AppState *state) {
    if (state->dl_active) {
        return;
    }
    state->dl_active = TRUE;
    gtk_label_set_text(GTK_LABEL(state->dl_label), "Preparando la descarga…");
    gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(state->dl_bar), 0.0);
    gtk_widget_set_visible(state->dl_overlay, TRUE);
    g_autofree char *user_dir = gtklip_models_user_dir();
    state->dl_download = gtklip_model_download_start(user_dir, MODELS_ALL, dl_progress, dl_done, state);
}

/* ---------- window construction ---------- */

GtkWidget *gtklip_window_new(GtkApplication *app) {
    AppState *state = g_new0(AppState, 1);
    g_mutex_init(&state->mu);
    state->models_dir = gtklip_models_dir();
    if (state->models_dir == NULL) {
        g_warning("[models] No se encontraron los modelos CLIP. Ejecutá scripts/fetch-deps.sh o definí GTKLIP_MODEL_DIR.");
    }
    state->cache_dir = gtklip_cache_dir();
    g_mkdir_with_parents(state->cache_dir, 0700);

    g_autofree char *db_path = gtklip_db_path();
    GError *error = NULL;
    state->db = db_init(db_path, &error);

    GtkWidget *window = gtk_application_window_new(app);
    state->window = window;
    gtk_window_set_title(GTK_WINDOW(window), "gtklip");
    gtk_window_set_icon_name(GTK_WINDOW(window), "io.github.anachuri.gtklip");
    gtk_window_set_default_size(GTK_WINDOW(window), 1100, 720);
    g_object_set_data_full(G_OBJECT(window), "state", state, state_free);
    g_signal_connect(window, "close-request", G_CALLBACK(on_close_request), state);
    g_signal_connect(window, "destroy", G_CALLBACK(on_window_destroy), state);

    GtkWidget *header = gtk_header_bar_new();
    GtkWidget *titles = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    GtkWidget *title = gtk_label_new("gtklip");
    GtkWidget *subtitle = gtk_label_new("busca escenas con una frase o con una imagen");
    gtk_widget_add_css_class(subtitle, "dim-label");
    gtk_box_append(GTK_BOX(titles), title);
    gtk_box_append(GTK_BOX(titles), subtitle);
    gtk_header_bar_set_title_widget(GTK_HEADER_BAR(header), titles);
    gtk_window_set_titlebar(GTK_WINDOW(window), header);

    GtkWidget *root = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_margin_top(root, 12);
    gtk_widget_set_margin_bottom(root, 12);
    gtk_widget_set_margin_start(root, 12);
    gtk_widget_set_margin_end(root, 12);

    GtkWidget *search_page = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_vexpand(search_page, TRUE);

    state->search = gtklip_search_bar_new(on_search, state);
    state->mode_frames = gtk_toggle_button_new_with_label("Frames");
    state->mode_text = gtk_toggle_button_new_with_label("Texto");
    state->mode_image = gtk_button_new_with_label("Imagen");
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(state->mode_frames), TRUE);
    gtk_widget_set_tooltip_text(state->mode_frames, "Buscar escenas con una frase");
    gtk_widget_set_tooltip_text(state->mode_text, "Buscar por las palabras que se dijeron");
    gtk_widget_set_tooltip_text(state->mode_image, "Buscar escenas parecidas a una imagen");
    g_signal_connect(state->mode_frames, "toggled", G_CALLBACK(on_search_mode), state);
    g_signal_connect(state->mode_text, "toggled", G_CALLBACK(on_search_mode), state);
    g_signal_connect(state->mode_image, "clicked", G_CALLBACK(on_image_clicked), state);
    GtkWidget *modes = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0);
    gtk_widget_add_css_class(modes, "linked");
    gtk_box_append(GTK_BOX(modes), state->mode_frames);
    gtk_box_append(GTK_BOX(modes), state->mode_text);
    gtk_box_append(GTK_BOX(modes), state->mode_image);
    GtkWidget *search_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_widget_set_hexpand(state->search, TRUE);
    gtk_box_append(GTK_BOX(search_row), state->search);
    gtk_box_append(GTK_BOX(search_row), modes);
    gtk_box_append(GTK_BOX(search_page), search_row);

    state->progress = gtk_progress_bar_new();
    gtk_progress_bar_set_pulse_step(GTK_PROGRESS_BAR(state->progress), 0.08);
    gtk_widget_set_visible(state->progress, FALSE);

    state->status = gtk_label_new(NULL);
    gtk_label_set_xalign(GTK_LABEL(state->status), 0);
    gtk_label_set_wrap(GTK_LABEL(state->status), TRUE);
    gtk_label_set_selectable(GTK_LABEL(state->status), TRUE);

    state->flow = gtk_flow_box_new();
    gtk_flow_box_set_selection_mode(GTK_FLOW_BOX(state->flow), GTK_SELECTION_NONE);
    gtk_flow_box_set_homogeneous(GTK_FLOW_BOX(state->flow), FALSE);
    gtk_flow_box_set_column_spacing(GTK_FLOW_BOX(state->flow), 8);
    gtk_flow_box_set_row_spacing(GTK_FLOW_BOX(state->flow), 8);
    gtk_flow_box_set_min_children_per_line(GTK_FLOW_BOX(state->flow), 1);
    gtk_flow_box_set_max_children_per_line(GTK_FLOW_BOX(state->flow), 4);
    gtk_widget_set_halign(state->flow, GTK_ALIGN_FILL);
    gtk_widget_set_hexpand(state->flow, TRUE);
    gtk_widget_set_valign(state->flow, GTK_ALIGN_START);

    state->results_scroll = gtk_scrolled_window_new();
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(state->results_scroll), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(state->results_scroll), state->flow);
    gtk_widget_set_vexpand(state->results_scroll, TRUE);
    gtk_box_append(GTK_BOX(search_page), state->results_scroll);
    state->results_tick = gtk_widget_add_tick_callback(state->results_scroll, results_tick, state, NULL);

    /* Index browser: one row per indexed file with its frame and transcript state. */
    GtkWidget *index_page = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_widget_set_vexpand(index_page, TRUE);

    state->select = gtk_button_new_with_label("Seleccionar archivos");
    gtk_widget_set_halign(state->select, GTK_ALIGN_START);
    gtk_widget_set_margin_start(state->select, 10);
    gtk_widget_set_margin_end(state->select, 10);
    gtk_widget_set_margin_top(state->select, 8);
    gtk_widget_set_tooltip_text(state->select,
                                "Elegí videos o audios. Después decidís si generar frames, texto o ambos");
    g_signal_connect(state->select, "clicked", G_CALLBACK(on_select_clicked), state);
    gtk_box_append(GTK_BOX(index_page), state->select);

    state->index_summary = gtk_label_new(NULL);
    gtk_label_set_xalign(GTK_LABEL(state->index_summary), 0);
    gtk_label_set_wrap(GTK_LABEL(state->index_summary), TRUE);
    gtk_widget_add_css_class(state->index_summary, "dim-label");
    gtk_widget_set_margin_start(state->index_summary, 10);
    gtk_widget_set_margin_end(state->index_summary, 10);
    gtk_widget_set_margin_top(state->index_summary, 8);
    gtk_box_append(GTK_BOX(index_page), state->index_summary);

    GtkWidget *index_cols = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(index_cols), 12);
    gtk_widget_set_margin_start(index_cols, 10);
    gtk_widget_set_margin_end(index_cols, 10);
    gtk_widget_set_margin_bottom(index_cols, 2);
    const char *col_names[] = {"Archivo", "Escenas", "Texto", "Duración"};
    const int col_widths[] = {0, 56, 110, 64};
    for (int c = 0; c < 4; c++) {
        GtkWidget *col = gtk_label_new(col_names[c]);
        gtk_widget_add_css_class(col, "dim-label");
        gtk_label_set_xalign(GTK_LABEL(col), c == 0 ? 0 : 1);
        gtk_widget_set_halign(col, c == 0 ? GTK_ALIGN_FILL : GTK_ALIGN_END);
        gtk_widget_set_hexpand(col, c == 0);
        if (col_widths[c] > 0) {
            gtk_widget_set_size_request(col, col_widths[c], -1);
        }
        gtk_grid_attach(GTK_GRID(index_cols), col, c, 0, 1, 1);
    }
    gtk_box_append(GTK_BOX(index_page), index_cols);

    GtkWidget *index_scroll = gtk_scrolled_window_new();
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(index_scroll), GTK_POLICY_NEVER,
                                   GTK_POLICY_AUTOMATIC);
    state->index_list = gtk_list_box_new();
    gtk_list_box_set_selection_mode(GTK_LIST_BOX(state->index_list), GTK_SELECTION_NONE);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(index_scroll), state->index_list);
    gtk_widget_set_vexpand(index_scroll, TRUE);
    gtk_box_append(GTK_BOX(index_page), index_scroll);

    state->notebook = gtk_notebook_new();
    gtk_notebook_set_scrollable(GTK_NOTEBOOK(state->notebook), TRUE);
    gtk_notebook_append_page(GTK_NOTEBOOK(state->notebook), search_page, gtk_label_new("Búsqueda"));
    gtk_notebook_append_page(GTK_NOTEBOOK(state->notebook), index_page, gtk_label_new("Indexado"));
    gtk_widget_set_vexpand(state->notebook, TRUE);
    gtk_box_append(GTK_BOX(root), state->notebook);

    /* Shared status bar: indexing and searching both report here, whichever
       notebook page is visible. */
    gtk_box_append(GTK_BOX(root), state->progress);
    gtk_box_append(GTK_BOX(root), state->status);

    GtkWidget *overlay = gtk_overlay_new();
    gtk_overlay_set_child(GTK_OVERLAY(overlay), root);

    GtkWidget *dim = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_widget_add_css_class(dim, "model-download-dim");
    gtk_widget_set_hexpand(dim, TRUE);
    gtk_widget_set_vexpand(dim, TRUE);
    gtk_widget_set_valign(dim, GTK_ALIGN_FILL);
    gtk_widget_set_halign(dim, GTK_ALIGN_FILL);

    GtkWidget *card = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_widget_add_css_class(card, "model-download-card");
    gtk_widget_set_margin_top(card, 24);
    gtk_widget_set_margin_bottom(card, 24);
    gtk_widget_set_margin_start(card, 24);
    gtk_widget_set_margin_end(card, 24);
    gtk_widget_set_halign(card, GTK_ALIGN_CENTER);
    gtk_widget_set_valign(card, GTK_ALIGN_CENTER);
    gtk_widget_set_size_request(card, 420, -1);

    GtkWidget *heading = gtk_label_new("Descarga inicial de modelos");
    gtk_widget_add_css_class(heading, "title-3");
    gtk_label_set_wrap(GTK_LABEL(heading), TRUE);
    gtk_box_append(GTK_BOX(card), heading);

    GtkWidget *explain = gtk_label_new(
        "Para analizar escenas y texto, gtklip necesita descargar los modelos de IA una sola vez (~890 MB). "
        "Se verifican para que queden íntegros antes de usarse.");
    gtk_label_set_wrap(GTK_LABEL(explain), TRUE);
    gtk_label_set_xalign(GTK_LABEL(explain), 0);
    gtk_widget_add_css_class(explain, "dim-label");
    gtk_box_append(GTK_BOX(card), explain);

    state->dl_label = gtk_label_new("Preparando la descarga…");
    gtk_label_set_xalign(GTK_LABEL(state->dl_label), 0);
    gtk_label_set_wrap(GTK_LABEL(state->dl_label), TRUE);
    gtk_box_append(GTK_BOX(card), state->dl_label);

    state->dl_bar = gtk_progress_bar_new();
    gtk_progress_bar_set_show_text(GTK_PROGRESS_BAR(state->dl_bar), TRUE);
    gtk_box_append(GTK_BOX(card), state->dl_bar);

    GtkWidget *cancel = gtk_button_new_with_label("Cancelar");
    gtk_widget_set_halign(cancel, GTK_ALIGN_END);
    g_signal_connect(cancel, "clicked", G_CALLBACK(on_dl_cancel), state);
    gtk_box_append(GTK_BOX(card), cancel);

    gtk_box_append(GTK_BOX(dim), card);
    state->dl_overlay = dim;
    gtk_widget_set_visible(dim, FALSE);
    gtk_overlay_add_overlay(GTK_OVERLAY(overlay), dim);

    state->onboarding = gtklip_onboarding_new(on_onboarding_done, state);
    gtk_widget_set_visible(state->onboarding, FALSE);
    gtk_overlay_add_overlay(GTK_OVERLAY(overlay), state->onboarding);
    gtk_window_set_child(GTK_WINDOW(window), overlay);

    if (state->db == NULL) {
        set_status(state, gtklip_ui_error("db", error, "No se pudo acceder al índice guardado."));
        gtklip_search_bar_set_enabled(state->search, FALSE);
        g_clear_error(&error);
    } else {
        refresh_idle_status(state);
    }

    gboolean models_ready = gtklip_models_ready(state->models_dir, MODELS_VISION_TEXT) &&
                            gtklip_models_ready(state->models_dir, MODELS_VOICE);
    if (!models_ready) {
        start_model_download(state);
    } else {
        maybe_show_onboarding(state);
    }
    return window;
}
