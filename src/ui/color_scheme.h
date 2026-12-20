#pragma once

#include <gtk/gtk.h>

/* 0: the desktop has no preference. 1: dark. 2: light.
 * A theme name ending in "-dark" is the fallback for 0. */
gboolean gtclip_scheme_is_dark(unsigned int color_scheme, const char *gtk_theme);

/* Follows the desktop color scheme for the life of the application. */
void gtclip_color_scheme_install(GtkApplication *app);
