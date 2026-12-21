#define G_LOG_DOMAIN "gtklip"
#include "ui/color_scheme.h"
#include "ui/window.h"

#include <gtk/gtk.h>

static void activate(GtkApplication *app, gpointer user_data) {
    (void)user_data;
    gtklip_color_scheme_install(app);
    GtkWidget *window = gtklip_window_new(app);
    gtk_window_present(GTK_WINDOW(window));
}

int main(int argc, char **argv) {
    GtkApplication *app = gtk_application_new("org.gtklip.Gtklip", G_APPLICATION_DEFAULT_FLAGS);
    g_signal_connect(app, "activate", G_CALLBACK(activate), NULL);
    int status = g_application_run(G_APPLICATION(app), argc, argv);
    g_object_unref(app);
    return status;
}
