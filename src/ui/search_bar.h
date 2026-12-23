#pragma once

#include <gtk/gtk.h>

typedef void (*GtklipSearchFunc)(const char *query, gpointer user_data);

GtkWidget *gtklip_search_bar_new(GtklipSearchFunc func, gpointer user_data);
void gtklip_search_bar_set_enabled(GtkWidget *entry, gboolean enabled);
void gtklip_search_bar_set_placeholder(GtkWidget *entry, const char *text);
