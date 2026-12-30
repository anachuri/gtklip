#define G_LOG_DOMAIN "gtklip"
#include "ui/onboarding.h"

typedef struct {
    GtkWidget *root;
    GtkWidget *stack;
    GtkLabel *dots;
    GtkWidget *back;
    GtkWidget *next;
    GtkWidget *pages[3];
    int page;
    guint timeout_id;
    guint64 last_change;
    int query_index;
    int phase;
    GtkWidget *query_entry;
    GtkProgressBar *index_bar;
    GtkProgressBar *result_bar;
    GtkWidget *play;
    GtklipOnboardingDone done;
    gpointer user_data;
} Onboarding;

static const char *const PAGE_NAMES[] = {"0", "1", "2"};

static void pad(GtkWidget *widget, int px) {
    gtk_widget_set_margin_top(widget, px);
    gtk_widget_set_margin_bottom(widget, px);
    gtk_widget_set_margin_start(widget, px);
    gtk_widget_set_margin_end(widget, px);
}

static GtkWidget *make_stage(void) {
    GtkWidget *stage = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_add_css_class(stage, "onboarding-stage");
    gtk_widget_set_size_request(stage, 460, 200);
    gtk_widget_set_halign(stage, GTK_ALIGN_CENTER);
    return stage;
}

static GtkWidget *make_page(const char *title, GtkWidget *stage, const char *body) {
    GtkWidget *page = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    GtkWidget *heading = gtk_label_new(title);
    gtk_widget_add_css_class(heading, "title-4");
    gtk_label_set_xalign(GTK_LABEL(heading), 0);
    gtk_box_append(GTK_BOX(page), heading);
    gtk_box_append(GTK_BOX(page), stage);
    GtkWidget *label = gtk_label_new(body);
    gtk_label_set_wrap(GTK_LABEL(label), TRUE);
    gtk_label_set_xalign(GTK_LABEL(label), 0);
    gtk_widget_add_css_class(label, "dim-label");
    gtk_box_append(GTK_BOX(page), label);
    return page;
}

static GtkWidget *build_index_page(Onboarding *ob) {
    GtkWidget *stage = make_stage();
    pad(stage, 12);

    GtkWidget *select = gtk_button_new_with_label("Seleccionar archivos");
    gtk_widget_set_sensitive(select, FALSE);
    gtk_widget_set_halign(select, GTK_ALIGN_START);
    gtk_box_append(GTK_BOX(stage), select);

    const char *files[] = {"documental.mp4 · 2 h", "entrevista.mp3 · 48 min", "clip.mkv · 12 min"};
    for (guint i = 0; i < G_N_ELEMENTS(files); i++) {
        GtkWidget *row = gtk_label_new(files[i]);
        gtk_label_set_xalign(GTK_LABEL(row), 0);
        gtk_label_set_ellipsize(GTK_LABEL(row), PANGO_ELLIPSIZE_END);
        gtk_box_append(GTK_BOX(stage), row);
    }

    ob->index_bar = GTK_PROGRESS_BAR(gtk_progress_bar_new());
    gtk_progress_bar_set_show_text(GTK_PROGRESS_BAR(ob->index_bar), TRUE);
    gtk_progress_bar_set_text(GTK_PROGRESS_BAR(ob->index_bar), "Generando escenas y texto…");
    gtk_box_append(GTK_BOX(stage), GTK_WIDGET(ob->index_bar));
    return make_page("1 · Indexá tu material", stage,
                     "En la pestaña Indexado elegí videos o audios y decidí si querés frames, texto o ambos. "
                     "gtklip guarda el índice una sola vez y después solo actualiza lo que cambió.");
}

static GtkWidget *build_search_page(Onboarding *ob) {
    GtkWidget *stage = make_stage();
    pad(stage, 12);

    GtkWidget *entry = gtk_entry_new();
    gtk_entry_set_placeholder_text(GTK_ENTRY(entry), "Describí una escena…");
    gtk_editable_set_editable(GTK_EDITABLE(entry), FALSE);
    gtk_widget_set_can_focus(entry, FALSE);
    gtk_widget_set_hexpand(entry, TRUE);
    ob->query_entry = entry;

    GtkWidget *modes = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0);
    gtk_widget_add_css_class(modes, "linked");
    const char *names[] = {"Frames", "Texto", "Imagen"};
    for (guint i = 0; i < G_N_ELEMENTS(names); i++) {
        GtkWidget *button = i == 2 ? gtk_button_new_with_label(names[i]) : gtk_toggle_button_new_with_label(names[i]);
        if (i == 0) {
            gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(button), TRUE);
        }
        gtk_widget_set_sensitive(button, FALSE);
        gtk_box_append(GTK_BOX(modes), button);
    }

    GtkWidget *search_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_box_append(GTK_BOX(search_row), entry);
    gtk_box_append(GTK_BOX(search_row), modes);
    gtk_box_append(GTK_BOX(stage), search_row);

    return make_page("2 · Buscá como quieras", stage,
                     "En Búsqueda usá Frames para describir una escena, Texto para encontrar palabras dichas "
                     "o Imagen para buscar escenas parecidas a una foto."
                     "\nImportante: "
                     "\nPara buscar por texto, primero indexá tu material por texto. "
                     "\nPara buscar por descripcion de escena, primero indexá tu material por frames. "
                     "\nUna vez indexado, podés buscar sin conexión.");
}

static GdkPixbuf *demo_thumb(int width, int height) {
    GdkPixbuf *pixbuf = gdk_pixbuf_new(GDK_COLORSPACE_RGB, FALSE, 8, width, height);
    if (pixbuf == NULL) {
        return NULL;
    }
    guchar *pixels = gdk_pixbuf_get_pixels(pixbuf);
    int stride = gdk_pixbuf_get_rowstride(pixbuf);
    for (int y = 0; y < height; y++) {
        double t = height > 1 ? (double)y / (double)(height - 1) : 0.0;
        guchar r = (guchar)(28 + 190 * t);
        guchar g = (guchar)(44 + 112 * t);
        guchar b = (guchar)(72 + 26 * t);
        guchar *row = pixels + y * stride;
        for (int x = 0; x < width; x++) {
            row[x * 3 + 0] = r;
            row[x * 3 + 1] = g;
            row[x * 3 + 2] = b;
        }
    }
    return pixbuf;
}

static GtkWidget *build_result_page(Onboarding *ob) {
    GtkWidget *stage = make_stage();
    pad(stage, 12);

    GtkWidget *thumb = gtk_overlay_new();
    gtk_widget_set_size_request(thumb, 430, 132);
    gtk_widget_set_halign(thumb, GTK_ALIGN_CENTER);
    GdkPixbuf *pixbuf = demo_thumb(430, 132);
    GtkWidget *picture = gtk_picture_new_for_pixbuf(pixbuf);
    gtk_picture_set_content_fit(GTK_PICTURE(picture), GTK_CONTENT_FIT_COVER);
    gtk_overlay_set_child(GTK_OVERLAY(thumb), picture);
    if (pixbuf != NULL) {
        g_object_unref(pixbuf);
    }

    GtkWidget *play = gtk_label_new("▶");
    gtk_widget_add_css_class(play, "onboarding-play");
    gtk_widget_set_halign(play, GTK_ALIGN_CENTER);
    gtk_widget_set_valign(play, GTK_ALIGN_CENTER);
    gtk_overlay_add_overlay(GTK_OVERLAY(thumb), play);
    ob->play = play;
    gtk_box_append(GTK_BOX(stage), thumb);

    GtkWidget *caption = gtk_label_new("Escena encontrada · 12:34");
    gtk_label_set_xalign(GTK_LABEL(caption), 0);
    gtk_box_append(GTK_BOX(stage), caption);

    ob->result_bar = GTK_PROGRESS_BAR(gtk_progress_bar_new());
    gtk_progress_bar_set_show_text(GTK_PROGRESS_BAR(ob->result_bar), FALSE);
    gtk_box_append(GTK_BOX(stage), GTK_WIDGET(ob->result_bar));

    return make_page("3 · Abrí el momento justo", stage,
                     "Click en un resultado abre el video en ese instante. Pasá el mouse para ver un preview "
                     "y hacé click derecho para cortar un clip.");
}

static void onboarding_finish(Onboarding *ob) {
    if (ob->done != NULL) {
        ob->done(ob->user_data);
    }
}

static void on_skip_clicked(GtkButton *button, gpointer user_data) {
    (void)button;
    onboarding_finish(user_data);
}

static void on_back_clicked(GtkButton *button, gpointer user_data) {
    (void)button;
    Onboarding *ob = user_data;
    if (ob->page > 0) {
        ob->page--;
        gtk_stack_set_transition_type(GTK_STACK(ob->stack), GTK_STACK_TRANSITION_TYPE_SLIDE_RIGHT);
        gtk_stack_set_visible_child_name(GTK_STACK(ob->stack), PAGE_NAMES[ob->page]);
        gtk_label_set_text(ob->dots, ob->page == 0 ? "● ○ ○" : ob->page == 1 ? "○ ● ○" : "○ ○ ●");
        gtk_widget_set_sensitive(ob->back, ob->page > 0);
        gtk_button_set_label(GTK_BUTTON(ob->next), ob->page == 2 ? "Empezar" : "Siguiente");
        ob->last_change = g_get_monotonic_time();
    }
}

static void on_next_clicked(GtkButton *button, gpointer user_data) {
    (void)button;
    Onboarding *ob = user_data;
    if (ob->page < 2) {
        ob->page++;
        gtk_stack_set_transition_type(GTK_STACK(ob->stack), GTK_STACK_TRANSITION_TYPE_SLIDE_LEFT);
        gtk_stack_set_visible_child_name(GTK_STACK(ob->stack), PAGE_NAMES[ob->page]);
        gtk_label_set_text(ob->dots, ob->page == 0 ? "● ○ ○" : ob->page == 1 ? "○ ● ○" : "○ ○ ●");
        gtk_widget_set_sensitive(ob->back, ob->page > 0);
        gtk_button_set_label(GTK_BUTTON(ob->next), ob->page == 2 ? "Empezar" : "Siguiente");
        ob->last_change = g_get_monotonic_time();
    } else {
        onboarding_finish(ob);
    }
}

static gboolean onboarding_timeout(gpointer user_data) {
    Onboarding *ob = user_data;
    if (ob->root == NULL || !gtk_widget_get_visible(ob->root)) {
        return G_SOURCE_CONTINUE;
    }
    gint64 now = g_get_monotonic_time();

    if (ob->page == 0 && ob->index_bar != NULL) {
        ob->phase = (ob->phase + 1) % 240;
        double tri = ob->phase < 120 ? (double)ob->phase / 120.0 : (double)(240 - ob->phase) / 120.0;
        gtk_progress_bar_set_fraction(ob->index_bar, 0.30 + 0.45 * tri);
    } else if (ob->page == 1 && ob->query_entry != NULL) {
        static const char *const queries[] = {
            "un perro en la playa",
            "alguien dice «nos vemos»",
            "un auto rojo en la ciudad",
        };
        if (now - ob->last_change > 1400000) {
            ob->query_index = (ob->query_index + 1) % (int)G_N_ELEMENTS(queries);
            gtk_editable_set_text(GTK_EDITABLE(ob->query_entry), queries[ob->query_index]);
            ob->last_change = now;
        }
    } else if (ob->page == 2) {
        if (ob->play != NULL) {
            gint64 t = now % 1400000;
            double k = (double)t / 1400000.0;
            double wave = k < 0.5 ? 2.0 * k : 2.0 * (1.0 - k);
            gtk_widget_set_opacity(ob->play, 0.55 + 0.45 * wave);
        }
        if (ob->result_bar != NULL) {
            double f = (double)(now % 3000000) / 3000000.0;
            gtk_progress_bar_set_fraction(ob->result_bar, f);
        }
    }
    return G_SOURCE_CONTINUE;
}

static void onboarding_map(GtkWidget *widget, gpointer user_data) {
    Onboarding *ob = user_data;
    if (ob->timeout_id == 0) {
        ob->timeout_id = g_timeout_add(50, onboarding_timeout, ob);
        ob->last_change = g_get_monotonic_time();
    }
    (void)widget;
}

static void onboarding_unmap(GtkWidget *widget, gpointer user_data) {
    Onboarding *ob = user_data;
    if (ob->timeout_id != 0) {
        g_source_remove(ob->timeout_id);
        ob->timeout_id = 0;
    }
    (void)widget;
}

static void onboarding_free(Onboarding *ob) {
    if (ob->timeout_id != 0) {
        g_source_remove(ob->timeout_id);
    }
    g_free(ob);
}

GtkWidget *gtklip_onboarding_new(GtklipOnboardingDone done, gpointer user_data) {
    Onboarding *ob = g_new0(Onboarding, 1);
    ob->done = done;
    ob->user_data = user_data;
    ob->page = 0;
    ob->last_change = g_get_monotonic_time();

    GtkWidget *root = gtk_center_box_new();
    gtk_widget_add_css_class(root, "model-download-dim");
    gtk_widget_set_hexpand(root, TRUE);
    gtk_widget_set_vexpand(root, TRUE);
    gtk_widget_set_halign(root, GTK_ALIGN_FILL);
    gtk_widget_set_valign(root, GTK_ALIGN_FILL);
    gtk_widget_set_can_target(root, TRUE);
    ob->root = root;

    GtkWidget *card = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_widget_add_css_class(card, "model-download-card");
    pad(card, 24);
    gtk_widget_set_halign(card, GTK_ALIGN_CENTER);
    gtk_widget_set_valign(card, GTK_ALIGN_CENTER);
    gtk_widget_set_size_request(card, 560, -1);

    ob->stack = gtk_stack_new();
    gtk_stack_set_transition_type(GTK_STACK(ob->stack), GTK_STACK_TRANSITION_TYPE_SLIDE_LEFT);
    gtk_stack_set_transition_duration(GTK_STACK(ob->stack), 220);
    gtk_stack_set_vhomogeneous(GTK_STACK(ob->stack), TRUE);
    gtk_widget_set_vexpand(ob->stack, TRUE);

    ob->pages[0] = build_index_page(ob);
    ob->pages[1] = build_search_page(ob);
    ob->pages[2] = build_result_page(ob);
    for (int i = 0; i < 3; i++) {
        gtk_stack_add_named(GTK_STACK(ob->stack), ob->pages[i], PAGE_NAMES[i]);
    }
    gtk_stack_set_visible_child_name(GTK_STACK(ob->stack), "0");
    gtk_box_append(GTK_BOX(card), ob->stack);

    GtkWidget *controls = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(controls), 12);

    GtkWidget *skip = gtk_button_new_with_label("Omitir");
    g_signal_connect(skip, "clicked", G_CALLBACK(on_skip_clicked), ob);
    gtk_widget_set_halign(skip, GTK_ALIGN_START);
    gtk_grid_attach(GTK_GRID(controls), skip, 0, 0, 1, 1);

    ob->dots = GTK_LABEL(gtk_label_new("● ○ ○"));
    gtk_widget_set_hexpand(GTK_WIDGET(ob->dots), TRUE);
    gtk_widget_set_halign(GTK_WIDGET(ob->dots), GTK_ALIGN_CENTER);
    gtk_grid_attach(GTK_GRID(controls), GTK_WIDGET(ob->dots), 1, 0, 1, 1);

    GtkWidget *nav = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_widget_set_halign(nav, GTK_ALIGN_END);
    ob->back = gtk_button_new_with_label("Atrás");
    gtk_widget_set_sensitive(ob->back, FALSE);
    g_signal_connect(ob->back, "clicked", G_CALLBACK(on_back_clicked), ob);
    gtk_box_append(GTK_BOX(nav), ob->back);
    ob->next = gtk_button_new_with_label("Siguiente");
    g_signal_connect(ob->next, "clicked", G_CALLBACK(on_next_clicked), ob);
    gtk_box_append(GTK_BOX(nav), ob->next);
    gtk_grid_attach(GTK_GRID(controls), nav, 2, 0, 1, 1);

    gtk_box_append(GTK_BOX(card), controls);
    gtk_center_box_set_center_widget(GTK_CENTER_BOX(root), card);

    g_signal_connect(root, "map", G_CALLBACK(onboarding_map), ob);
    g_signal_connect(root, "unmap", G_CALLBACK(onboarding_unmap), ob);
    g_object_set_data_full(G_OBJECT(root), "onboarding", ob, (GDestroyNotify)onboarding_free);
    return root;
}
