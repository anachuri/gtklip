#define G_LOG_DOMAIN "gtklip"
#include "log_file.h"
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

static void add_app_css(void) {
    static const char *app_css =
        ".model-download-dim { background-color: alpha(black, 0.55); }"
        ".model-download-card { background-color: @window_bg_color; border-radius: 12px; padding: 20px; box-shadow: 0 "
        "4px 18px alpha(black, 0.35); }"
        ".onboarding-stage { background-color: alpha(black, 0.16); border-radius: 10px; }"
        ".onboarding-play { color: white; }";
    GtkCssProvider *css = gtk_css_provider_new();
#if GTK_CHECK_VERSION(4, 12, 0)
    gtk_css_provider_load_from_string(css, app_css);
#else
    gtk_css_provider_load_from_data(css, app_css, -1);
#endif
    gtk_style_context_add_provider_for_display(gdk_display_get_default(), GTK_STYLE_PROVIDER(css),
                                               GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    g_object_unref(css);
}

static void activate(GtkApplication *app, gpointer user_data) {
    (void)user_data;
    gtklip_color_scheme_install(app);
    add_app_css();
    GtkWindow *existing = gtk_application_get_active_window(app);
    if (existing != NULL) {
        gtk_window_present(existing);
        return;
    }
    GtkWidget *window = gtklip_window_new(app);
    gtk_window_present(GTK_WINDOW(window));
}

int main(int argc, char **argv) {
    gtklip_log_file_install();
    GtkApplication *app = gtk_application_new("io.github.anachuri.gtklip", G_APPLICATION_FLAGS_NONE);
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
