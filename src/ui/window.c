#define G_LOG_DOMAIN "gtklip"
#include "ui/window.h"

#include "indexer/db.h"
#include "indexer/missing.h"
#include "indexer/pipeline.h"
#include "indexer/preview.h"
#include "indexer/transcribe.h"
#include "inference/mclip_text.h"
#include "inference/clip_vision.h"
#include "paths.h"
#include "search/search.h"
#include "ui/search_bar.h"

#include <string.h>

typedef enum { WORK_NONE = 0, WORK_INDEX, WORK_SEARCH, WORK_TRANSCRIBE } WorkKind;

typedef struct {
    GtkWidget *window;
    GtkWidget *select;
    GtkWidget *search;
    GtkWidget *status;
    GtkWidget *progress;
    GtkWidget *flow;

    GtklipDb *db;
    ClipVision *vision;
    MclipText *text;
    char *models_dir;
    char *cache_dir;
    char *folder;
    char *query;
    char *next_query;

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
    GCancellable *cancel;
    guint preview_gen;
    GtkWidget *preview_button;
} AppState;

enum { JOB_FRAMES = 1, JOB_TEXT = 2, JOB_BOTH = 3 };

static void set_status(AppState *state, const char *text) {
    gtk_label_set_text(GTK_LABEL(state->status), text);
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

static void clear_results(AppState *state) {
    state->preview_gen++;
    state->preview_button = NULL;
    GtkWidget *child = gtk_widget_get_first_child(state->flow);
    while (child != NULL) {
        GtkWidget *next = gtk_widget_get_next_sibling(child);
        preview_restore(child);
        gtk_flow_box_remove(GTK_FLOW_BOX(state->flow), child);
        child = next;
    }
}

static gboolean try_spawn(char **argv, GError **error) {
    return g_spawn_async(NULL, argv, NULL, G_SPAWN_SEARCH_PATH | G_SPAWN_STDOUT_TO_DEV_NULL | G_SPAWN_STDERR_TO_DEV_NULL,
                         NULL, NULL, NULL, error);
}

static void open_video(AppState *state, const SearchHit *hit) {
    char start[64];
    g_snprintf(start, sizeof start, "%.3f", hit->timestamp_seconds);
    GError *error = NULL;
    gboolean opened = FALSE;

    if (g_find_program_in_path("mpv") != NULL) {
        char *argv[] = {"mpv", "--start", start, hit->file_path, NULL};
        opened = try_spawn(argv, &error);
    }
    if (!opened && g_find_program_in_path("vlc") != NULL) {
        g_clear_error(&error);
        char *argv[] = {"vlc", "--start-time", start, hit->file_path, NULL};
        opened = try_spawn(argv, &error);
    }
    if (!opened) {
        g_clear_error(&error);
        char *argv[] = {"xdg-open", hit->file_path, NULL};
        opened = try_spawn(argv, &error);
    }

    g_autofree char *ts = format_timestamp(hit->timestamp_seconds);
    g_autofree char *base = g_path_get_basename(hit->file_path);
    if (opened) {
        g_autofree char *message = g_strdup_printf("Abriendo %s en %s", base, ts);
        set_status(state, message);
    } else {
        g_autofree char *message =
            g_strdup_printf("No se pudo abrir el video: %s", error != NULL ? error->message : "error desconocido");
        set_status(state, message);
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

static gboolean is_video_path(const char *path);

static void preview_restore(GtkWidget *button) {
    if (button == NULL) {
        return;
    }
    gpointer timeout_id = g_object_get_data(G_OBJECT(button), "clip-timeout");
    if (timeout_id != NULL) {
        g_source_remove(GPOINTER_TO_UINT(timeout_id));
        g_object_set_data(G_OBJECT(button), "clip-timeout", NULL);
    }
    g_object_set_data(G_OBJECT(button), "clip-iter", NULL);
    g_object_set_data(G_OBJECT(button), "clip-anim", NULL);
    GtkWidget *slot = g_object_get_data(G_OBJECT(button), "slot");
    GtkWidget *clip = g_object_get_data(G_OBJECT(button), "clip-picture");
    if (slot != NULL && clip != NULL && gtk_widget_get_parent(clip) == slot) {
        gtk_box_remove(GTK_BOX(slot), clip);
    }
    g_object_set_data(G_OBJECT(button), "clip-picture", NULL);
    if (slot == NULL) {
        return;
    }
    GtkWidget *still = g_object_get_data(G_OBJECT(button), "still");
    if (still != NULL && gtk_widget_get_parent(still) == NULL) {
        gtk_box_append(GTK_BOX(slot), still);
        g_object_set_data(G_OBJECT(button), "still", NULL);
    }
}

static gboolean preview_tick(gpointer data) {
    GtkWidget *button = data;
    GdkPixbufAnimationIter *iter = g_object_get_data(G_OBJECT(button), "clip-iter");
    GtkWidget *picture = g_object_get_data(G_OBJECT(button), "clip-picture");
    if (iter == NULL || picture == NULL) {
        return G_SOURCE_REMOVE;
    }
    gdk_pixbuf_animation_iter_advance(iter, NULL);
    gtk_picture_set_pixbuf(GTK_PICTURE(picture), gdk_pixbuf_animation_iter_get_pixbuf(iter));
    int delay = gdk_pixbuf_animation_iter_get_delay_time(iter);
    if (delay < 20) {
        delay = 125;
    }
    guint next = g_timeout_add(delay, preview_tick, button);
    g_object_set_data(G_OBJECT(button), "clip-timeout", GUINT_TO_POINTER(next));
    return G_SOURCE_REMOVE;
}

static void preview_show(AppState *state, GtkWidget *button, const char *path) {
    GtkWidget *slot = g_object_get_data(G_OBJECT(button), "slot");
    if (slot == NULL || path == NULL) {
        return;
    }
    GError *error = NULL;
    GdkPixbufAnimation *anim = gdk_pixbuf_animation_new_from_file(path, &error);
    if (anim == NULL) {
        g_autofree char *message = g_strdup_printf("No se pudo leer el clip: %s", error->message);
        set_status(state, message);
        g_clear_error(&error);
        return;
    }
    GdkPixbufAnimationIter *iter = gdk_pixbuf_animation_get_iter(anim, NULL);
    GtkWidget *child = gtk_widget_get_first_child(slot);
    if (child != NULL && child != g_object_get_data(G_OBJECT(button), "clip-picture")) {
        g_object_ref(child);
        gtk_box_remove(GTK_BOX(slot), child);
        g_object_set_data_full(G_OBJECT(button), "still", child, g_object_unref);
    }
    GtkWidget *picture = gtk_picture_new_for_pixbuf(gdk_pixbuf_animation_iter_get_pixbuf(iter));
    gtk_picture_set_can_shrink(GTK_PICTURE(picture), TRUE);
    gtk_picture_set_content_fit(GTK_PICTURE(picture), GTK_CONTENT_FIT_COVER);
    gtk_widget_set_hexpand(picture, TRUE);
    gtk_widget_set_vexpand(picture, TRUE);
    gtk_box_append(GTK_BOX(slot), picture);
    g_object_set_data_full(G_OBJECT(button), "clip-anim", anim, g_object_unref);
    g_object_set_data_full(G_OBJECT(button), "clip-iter", iter, g_object_unref);
    g_object_set_data(G_OBJECT(button), "clip-picture", picture);
    int delay = gdk_pixbuf_animation_iter_get_delay_time(iter);
    if (delay < 20) {
        delay = 125;
    }
    guint timeout_id = g_timeout_add(delay, preview_tick, button);
    g_object_set_data(G_OBJECT(button), "clip-timeout", GUINT_TO_POINTER(timeout_id));
    state->preview_button = button;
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
    job->error = error != NULL ? g_strdup(error->message) : NULL;
    g_clear_error(&error);
    g_idle_add(preview_done, job);
    return NULL;
}

static void on_result_enter(GtkEventControllerMotion *controller, double x, double y, gpointer user_data) {
    (void)x;
    (void)y;
    AppState *state = user_data;
    GtkWidget *button = gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(controller));
    SearchHit *hit = g_object_get_data(G_OBJECT(button), "hit");
    if (hit == NULL || !is_video_path(hit->file_path) || state->cache_dir == NULL) {
        return;
    }
    if (state->preview_button == button) {
        return;
    }
    preview_restore(state->preview_button);
    state->preview_button = NULL;
    state->preview_gen++;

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

static gboolean pointer_inside_widget(GtkWidget *widget) {
    GtkNative *native = gtk_widget_get_native(widget);
    if (native == NULL) {
        return FALSE;
    }
    GdkSurface *surface = gtk_native_get_surface(native);
    if (surface == NULL) {
        return FALSE;
    }
    GdkDevice *pointer = gdk_seat_get_pointer(gdk_display_get_default_seat(gdk_surface_get_display(surface)));
    if (pointer == NULL) {
        return FALSE;
    }
    double sx = 0;
    double sy = 0;
    gdk_surface_get_device_position(surface, pointer, &sx, &sy, NULL);
    graphene_point_t surface_pt = GRAPHENE_POINT_INIT((float)sx, (float)sy);
    graphene_point_t widget_pt;
    if (!gtk_widget_compute_point(GTK_WIDGET(native), widget, &surface_pt, &widget_pt)) {
        return FALSE;
    }
    return gtk_widget_contains(widget, widget_pt.x, widget_pt.y);
}

static void on_result_leave(GtkEventControllerMotion *controller, gpointer user_data) {
    AppState *state = user_data;
    GtkWidget *button = gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(controller));
    if (pointer_inside_widget(button)) {
        return;
    }
    if (state->preview_button != button) {
        state->preview_gen++;
        return;
    }
    state->preview_gen++;
    preview_restore(button);
    state->preview_button = NULL;
}

static void show_hits(AppState *state, GPtrArray *hits) {
    clear_results(state);
    if (hits == NULL || hits->len == 0) {
        set_status(state, "No hay escenas para esa búsqueda.");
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
        gtk_widget_set_size_request(slot, 176, 132);
        if (hit->thumbnail_path != NULL) {
            GtkWidget *picture = gtk_picture_new_for_filename(hit->thumbnail_path);
            gtk_picture_set_can_shrink(GTK_PICTURE(picture), TRUE);
            gtk_picture_set_content_fit(GTK_PICTURE(picture), GTK_CONTENT_FIT_COVER);
            gtk_widget_set_hexpand(picture, TRUE);
            gtk_widget_set_vexpand(picture, TRUE);
            gtk_box_append(GTK_BOX(slot), picture);
        }
        gtk_box_append(GTK_BOX(box), slot);

        GtkWidget *label = gtk_label_new(caption);
        gtk_label_set_justify(GTK_LABEL(label), GTK_JUSTIFY_CENTER);
        gtk_label_set_wrap(GTK_LABEL(label), TRUE);
        gtk_label_set_max_width_chars(GTK_LABEL(label), 22);
        gtk_label_set_ellipsize(GTK_LABEL(label), PANGO_ELLIPSIZE_END);
        gtk_box_append(GTK_BOX(box), label);

        GtkWidget *button = gtk_button_new();
        gtk_button_set_child(GTK_BUTTON(button), box);
        gtk_widget_set_tooltip_text(button, tip);
        gtk_widget_set_halign(button, GTK_ALIGN_START);
        gtk_widget_set_valign(button, GTK_ALIGN_START);
        g_object_set_data(G_OBJECT(button), "slot", slot);
        g_object_set_data_full(G_OBJECT(button), "hit", hit, (GDestroyNotify)search_hit_free);
        g_signal_connect(button, "clicked", G_CALLBACK(on_thumb_clicked), state);
        if (is_video_path(hit->file_path)) {
            GtkEventController *motion = gtk_event_controller_motion_new();
            g_signal_connect(motion, "enter", G_CALLBACK(on_result_enter), state);
            g_signal_connect(motion, "leave", G_CALLBACK(on_result_leave), state);
            gtk_widget_add_controller(button, motion);
        }
        gtk_flow_box_insert(GTK_FLOW_BOX(state->flow), button, -1);
        hits->pdata[i] = NULL;
    }
    g_autofree char *message = g_strdup_printf("%u resultados, del más parecido al menos.", hits->len);
    set_status(state, message);
    g_ptr_array_free(hits, TRUE);
}

static void refresh_idle_status(AppState *state) {
    int count = state->db != NULL ? db_frame_count(state->db) : 0;
    gtk_widget_set_sensitive(state->select, state->db != NULL);
    gtk_widget_set_visible(state->progress, FALSE);
    gtklip_search_bar_set_enabled(state->search, count > 0);
    if (count <= 0) {
        if (state->models_dir == NULL) {
            set_status(state, "Faltan los modelos CLIP. Ejecutá scripts/fetch-deps.sh y volvé a abrir la app.");
        } else {
            set_status(state, "Seleccioná videos o audios. Después elegí frames, texto o ambos.");
        }
        return;
    }
    gtklip_search_bar_set_enabled(state->search, TRUE);
    int pending = db_transcript_pending_count(state->db);
    g_autofree char *folder = db_meta_get(state->db, "folder");
    g_autofree char *message = NULL;
    if (pending > 0) {
        message = g_strdup_printf(
            "Índice con %d escenas%s%s. El audio de %d video%s todavía no está transcrito.", count,
            folder != NULL ? " de " : "", folder != NULL ? folder : "", pending, pending == 1 ? "" : "s");
    } else {
        message = g_strdup_printf("Índice con %d escenas%s%s. La búsqueda mira imagen y audio.", count,
                                  folder != NULL ? " de " : "", folder != NULL ? folder : "");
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

    if (job == JOB_FRAMES || job == JOB_BOTH) {
        if (videos->len == 0) {
            if (job == JOB_FRAMES) {
                ok = FALSE;
                g_set_error(&error, GTKLIP_ERROR, 1, "Esos archivos son de audio y no tienen frames. Elegí Solo texto.");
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
                GError *wrapped = NULL;
                g_set_error(&wrapped, GTKLIP_ERROR, 1, "Los frames quedaron guardados. La transcripción falló: %s",
                            error != NULL ? error->message : "error desconocido");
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
    state->worker_error = error != NULL ? g_strdup(error->message) : NULL;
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
    if (!indexed) {
        hits = NULL;
    } else if (ok) {
        progress_from_worker("Buscando…", 0.65, state);
        hits = search_all(state->text, state->db, state->query, 48, &error);
        ok = hits != NULL;
    } else {
        hits = search_all(NULL, state->db, state->query, 48, &error);
        ok = hits != NULL && (hits->len > 0 || error == NULL);
        if (hits != NULL && hits->len == 0 && error == NULL) {
            ok = FALSE;
        }
    }

    g_mutex_lock(&state->mu);
    state->worker_ok = ok;
    state->hits = hits;
    g_free(state->worker_error);
    state->worker_error = error != NULL ? g_strdup(error->message) : NULL;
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
        if (state->next_query != NULL && g_strcmp0(state->next_query, state->query) != 0) {
            gboolean empty = state->next_query[0] == '\0';
            g_free(state->query);
            state->query = g_steal_pointer(&state->next_query);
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

static void on_search(const char *query, gpointer user_data) {
    AppState *state = user_data;
    if (state->db == NULL || state->kind == WORK_INDEX || state->kind == WORK_TRANSCRIBE) {
        return;
    }
    const char *trimmed = query;
    while (*trimmed == ' ' || *trimmed == '\t') {
        trimmed++;
    }
    if (*trimmed == '\0') {
        if (state->thread != NULL) {
            g_free(state->next_query);
            state->next_query = g_strdup("");
            return;
        }
        clear_results(state);
        refresh_idle_status(state);
        return;
    }
    if (state->models_dir == NULL) {
        set_status(state, "Faltan los modelos CLIP. Ejecutá scripts/fetch-deps.sh.");
        return;
    }
    if (state->thread != NULL) {
        g_free(state->next_query);
        state->next_query = g_strdup(trimmed);
        return;
    }
    if (g_strcmp0(state->query, trimmed) == 0 && state->kind == WORK_NONE) {
        GtkWidget *child = gtk_widget_get_first_child(state->flow);
        if (child != NULL) {
            return;
        }
    }
    g_free(state->query);
    state->query = g_strdup(trimmed);
    start_worker(state, WORK_SEARCH, search_thread);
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
                "Qué generar", GTK_WINDOW(state->window), GTK_DIALOG_MODAL | GTK_DIALOG_DESTROY_WITH_PARENT,
                "Solo frames", JOB_FRAMES, "Solo texto", JOB_TEXT, "Frames y texto", JOB_BOTH, "Cancelar",
                GTK_RESPONSE_CANCEL, NULL);
            GtkWidget *label = gtk_label_new(
                "Solo frames: cuando importa cómo se ve la escena y no lo que se dice, o cuando el audio de ese "
                "archivo ya está transcrito. No corre Whisper.\n\n"
                "Solo texto: grabaciones largas, clases, reuniones o un audio sin imagen. La búsqueda encuentra "
                "palabras dichas. No recalcula las imágenes.\n\n"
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

static void on_select_clicked(GtkButton *button, gpointer user_data) {
    (void)button;
    AppState *state = user_data;
    if (state->thread != NULL || state->db == NULL) {
        return;
    }
    open_file_picker(state);
}

static void on_window_destroy(GtkWidget *widget, gpointer user_data) {
    (void)widget;
    AppState *state = user_data;
    state->closing = TRUE;
    state->preview_gen++;
    if (state->flow != NULL) {
        GtkWidget *child = gtk_widget_get_first_child(state->flow);
        while (child != NULL) {
            GtkWidget *next = gtk_widget_get_next_sibling(child);
            preview_restore(child);
            child = next;
        }
    }
    state->preview_button = NULL;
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

GtkWidget *gtklip_window_new(GtkApplication *app) {
    AppState *state = g_new0(AppState, 1);
    g_mutex_init(&state->mu);
    state->models_dir = gtklip_models_dir();
    state->cache_dir = gtklip_cache_dir();
    g_mkdir_with_parents(state->cache_dir, 0700);

    g_autofree char *db_path = gtklip_db_path();
    GError *error = NULL;
    state->db = db_init(db_path, &error);

    GtkWidget *window = gtk_application_window_new(app);
    state->window = window;
    gtk_window_set_title(GTK_WINDOW(window), "gtklip");
    gtk_window_set_default_size(GTK_WINDOW(window), 1100, 720);
    g_object_set_data_full(G_OBJECT(window), "state", state, state_free);
    g_signal_connect(window, "destroy", G_CALLBACK(on_window_destroy), state);

    GtkWidget *header = gtk_header_bar_new();
    GtkWidget *titles = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    GtkWidget *title = gtk_label_new("gtklip");
    GtkWidget *subtitle = gtk_label_new("Búsqueda semántica de video");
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

    state->select = gtk_button_new_with_label("Seleccionar archivos");
    gtk_widget_set_halign(state->select, GTK_ALIGN_START);
    gtk_widget_set_tooltip_text(state->select,
                                "Elegí videos o audios. Después decidís si generar frames, texto o ambos");
    g_signal_connect(state->select, "clicked", G_CALLBACK(on_select_clicked), state);
    gtk_box_append(GTK_BOX(root), state->select);

    state->search = gtklip_search_bar_new(on_search, state);
    gtk_box_append(GTK_BOX(root), state->search);

    state->progress = gtk_progress_bar_new();
    gtk_progress_bar_set_pulse_step(GTK_PROGRESS_BAR(state->progress), 0.08);
    gtk_widget_set_visible(state->progress, FALSE);
    gtk_box_append(GTK_BOX(root), state->progress);

    state->status = gtk_label_new(NULL);
    gtk_label_set_xalign(GTK_LABEL(state->status), 0);
    gtk_label_set_wrap(GTK_LABEL(state->status), TRUE);
    gtk_label_set_selectable(GTK_LABEL(state->status), TRUE);
    gtk_box_append(GTK_BOX(root), state->status);

    state->flow = gtk_flow_box_new();
    gtk_flow_box_set_selection_mode(GTK_FLOW_BOX(state->flow), GTK_SELECTION_NONE);
    gtk_flow_box_set_homogeneous(GTK_FLOW_BOX(state->flow), FALSE);
    gtk_flow_box_set_column_spacing(GTK_FLOW_BOX(state->flow), 8);
    gtk_flow_box_set_row_spacing(GTK_FLOW_BOX(state->flow), 8);
    gtk_flow_box_set_min_children_per_line(GTK_FLOW_BOX(state->flow), 2);
    gtk_flow_box_set_max_children_per_line(GTK_FLOW_BOX(state->flow), 6);
    gtk_widget_set_halign(state->flow, GTK_ALIGN_START);
    gtk_widget_set_valign(state->flow, GTK_ALIGN_START);

    GtkWidget *scrolled = gtk_scrolled_window_new();
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(scrolled), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(scrolled), state->flow);
    gtk_widget_set_vexpand(scrolled, TRUE);
    gtk_box_append(GTK_BOX(root), scrolled);
    gtk_window_set_child(GTK_WINDOW(window), root);

    if (state->db == NULL) {
        set_status(state, error != NULL ? error->message : "No se pudo abrir la base de datos.");
        gtklip_search_bar_set_enabled(state->search, FALSE);
        g_clear_error(&error);
    } else {
        refresh_idle_status(state);
    }
    return window;
}
