#pragma once

#include <gtk/gtk.h>

typedef void (*GtclipSearchFunc)(const char *query, gpointer user_data);

GtkWidget *gtclip_search_bar_new(GtclipSearchFunc func, gpointer user_data);
void gtclip_search_bar_set_enabled(GtkWidget *entry, gboolean enabled);
