#define G_LOG_DOMAIN "gtklip"
#include "ui/color_scheme.h"
#include "ui/window.h"

#include <gtk/gtk.h>

static void on_quit(GSimpleAction *action, GVariant *parameter, gpointer user_data) {
    (void)action;
    (void)parameter;
    GtkApplication *app = user_data;
    GtkWindow *window = gtk_application_get_active_window(app);
    if (window != NULL) {
        gtk_window_close(window);
        return;
    }
    g_application_quit(G_APPLICATION(app));
}

static void activate(GtkApplication *app, gpointer user_data) {
    (void)user_data;
    gtklip_color_scheme_install(app);
    GtkWidget *window = gtklip_window_new(app);
    gtk_window_present(GTK_WINDOW(window));
}

int main(int argc, char **argv) {
    GtkApplication *app = gtk_application_new("org.gtklip.Gtklip", G_APPLICATION_DEFAULT_FLAGS);
    GSimpleAction *quit = g_simple_action_new("quit", NULL);
    g_signal_connect(quit, "activate", G_CALLBACK(on_quit), app);
    g_action_map_add_action(G_ACTION_MAP(app), G_ACTION(quit));
    g_object_unref(quit);
    const char *quit_accels[] = {"<primary>q", NULL};
    gtk_application_set_accels_for_action(app, "app.quit", quit_accels);
    g_signal_connect(app, "activate", G_CALLBACK(activate), NULL);
    int status = g_application_run(G_APPLICATION(app), argc, argv);
    g_object_unref(app);
    return status;
}
