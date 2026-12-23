#define G_LOG_DOMAIN "gtklip"
#include "ui/search_bar.h"

/* Wait until typing pauses. 250 ms from GtkSearchEntry fires between words. */
#define SEARCH_DEBOUNCE_MS 700

typedef struct {
    GtkWidget *entry;
    guint timeout_id;
    GtklipSearchFunc func;
    gpointer user_data;
} SearchBar;

static void emit_query(SearchBar *bar) {
    if (bar->func == NULL) {
        return;
    }
    const char *text = gtk_editable_get_text(GTK_EDITABLE(bar->entry));
    bar->func(text != NULL ? text : "", bar->user_data);
}

static gboolean on_debounce(gpointer data) {
    SearchBar *bar = data;
    bar->timeout_id = 0;
    emit_query(bar);
    return G_SOURCE_REMOVE;
}

static void schedule_query(SearchBar *bar) {
    if (bar->timeout_id != 0) {
        g_source_remove(bar->timeout_id);
    }
    bar->timeout_id = g_timeout_add(SEARCH_DEBOUNCE_MS, on_debounce, bar);
}

static void on_changed(GtkSearchEntry *entry, gpointer data) {
    SearchBar *bar = data;
    const char *text = gtk_editable_get_text(GTK_EDITABLE(entry));
    if (text == NULL || text[0] == '\0') {
        if (bar->timeout_id != 0) {
            g_source_remove(bar->timeout_id);
            bar->timeout_id = 0;
        }
        emit_query(bar);
        return;
    }
    schedule_query(bar);
}

static void on_activate(GtkSearchEntry *entry, gpointer data) {
    (void)entry;
    SearchBar *bar = data;
    if (bar->timeout_id != 0) {
        g_source_remove(bar->timeout_id);
        bar->timeout_id = 0;
    }
    emit_query(bar);
}

static void on_destroy(GtkWidget *widget, gpointer data) {
    (void)widget;
    SearchBar *bar = data;
    if (bar->timeout_id != 0) {
        g_source_remove(bar->timeout_id);
        bar->timeout_id = 0;
    }
    bar->func = NULL;
}

static void set_placeholder(GtkWidget *widget, const char *text) {
    if (GTK_IS_TEXT(widget)) {
        gtk_text_set_placeholder_text(GTK_TEXT(widget), text);
    }
    for (GtkWidget *child = gtk_widget_get_first_child(widget); child != NULL;
         child = gtk_widget_get_next_sibling(child)) {
        set_placeholder(child, text);
    }
}

GtkWidget *gtklip_search_bar_new(GtklipSearchFunc func, gpointer user_data) {
    GtkWidget *entry = gtk_search_entry_new();
    /* GTK 4.8: GtkSearchEntry is not a GtkEntry. The placeholder lives on the inner GtkText. */
    set_placeholder(entry, "Describí una escena…");
    gtk_widget_set_hexpand(entry, TRUE);

    SearchBar *bar = g_new0(SearchBar, 1);
    bar->entry = entry;
    bar->func = func;
    bar->user_data = user_data;
    g_object_set_data_full(G_OBJECT(entry), "gtklip-search-bar", bar, g_free);
    /* GtkSearchEntry already delays search-changed. Keep that at 0 and debounce here,
     * so each keystroke restarts a single timer. */
    gtk_search_entry_set_search_delay(GTK_SEARCH_ENTRY(entry), 0);
    g_signal_connect(entry, "search-changed", G_CALLBACK(on_changed), bar);
    g_signal_connect(entry, "activate", G_CALLBACK(on_activate), bar);
    g_signal_connect(entry, "destroy", G_CALLBACK(on_destroy), bar);
    return entry;
}

void gtklip_search_bar_set_enabled(GtkWidget *entry, gboolean enabled) {
    gtk_widget_set_sensitive(entry, enabled);
}

void gtklip_search_bar_set_placeholder(GtkWidget *entry, const char *text) {
    set_placeholder(entry, text);
}
