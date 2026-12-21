#define G_LOG_DOMAIN "gtklip"
#include "ui/color_scheme.h"

#define PORTAL_BUS "org.freedesktop.portal.Desktop"
#define PORTAL_PATH "/org/freedesktop/portal/desktop"
#define PORTAL_IFACE "org.freedesktop.portal.Settings"
#define APPEARANCE_NS "org.freedesktop.appearance"
#define COLOR_KEY "color-scheme"

gboolean gtklip_scheme_is_dark(unsigned int color_scheme, const char *gtk_theme) {
    if (color_scheme == 1) {
        return TRUE;
    }
    if (color_scheme == 2) {
        return FALSE;
    }
    return gtk_theme != NULL && g_str_has_suffix(gtk_theme, "-dark");
}

static void apply_scheme(unsigned int color_scheme) {
    GtkSettings *settings = gtk_settings_get_default();
    if (settings == NULL) {
        return;
    }
    g_autofree char *theme = NULL;
    g_object_get(settings, "gtk-theme-name", &theme, NULL);
    gboolean dark = gtklip_scheme_is_dark(color_scheme, theme);
    g_object_set(settings, "gtk-application-prefer-dark-theme", dark, NULL);
}

static gboolean variant_uint(GVariant *value, unsigned int *out) {
    GVariant *current = value;
    GVariant *owned = NULL;
    gboolean ok = FALSE;
    while (current != NULL && g_variant_is_of_type(current, G_VARIANT_TYPE_VARIANT)) {
        GVariant *inner = g_variant_get_variant(current);
        g_clear_pointer(&owned, g_variant_unref);
        owned = inner;
        current = inner;
    }
    if (current != NULL && g_variant_is_of_type(current, G_VARIANT_TYPE_UINT32)) {
        *out = g_variant_get_uint32(current);
        ok = TRUE;
    }
    g_clear_pointer(&owned, g_variant_unref);
    return ok;
}

static unsigned int scheme_from_portal(GDBusProxy *proxy) {
    GError *error = NULL;
    GVariant *reply = g_dbus_proxy_call_sync(proxy, "Read", g_variant_new("(ss)", APPEARANCE_NS, COLOR_KEY),
                                             G_DBUS_CALL_FLAGS_NONE, 500, NULL, &error);
    if (reply == NULL) {
        g_debug("portal de apariencia: %s", error != NULL ? error->message : "sin respuesta");
        g_clear_error(&error);
        return 0;
    }
    GVariant *value = NULL;
    g_variant_get(reply, "(v)", &value);
    unsigned int scheme = 0;
    if (!variant_uint(value, &scheme)) {
        scheme = 0;
    }
    g_variant_unref(value);
    g_variant_unref(reply);
    return scheme;
}

static unsigned int scheme_from_gsettings(void) {
    GSettingsSchemaSource *source = g_settings_schema_source_get_default();
    if (source == NULL) {
        return 0;
    }
    GSettingsSchema *schema = g_settings_schema_source_lookup(source, "org.gnome.desktop.interface", TRUE);
    if (schema == NULL || !g_settings_schema_has_key(schema, "color-scheme")) {
        g_clear_pointer(&schema, g_settings_schema_unref);
        return 0;
    }
    GSettings *settings = g_settings_new("org.gnome.desktop.interface");
    g_autofree char *value = g_settings_get_string(settings, "color-scheme");
    g_object_unref(settings);
    g_settings_schema_unref(schema);
    if (g_strcmp0(value, "prefer-dark") == 0) {
        return 1;
    }
    if (g_strcmp0(value, "prefer-light") == 0) {
        return 2;
    }
    return 0;
}

static void on_portal_signal(GDBusProxy *proxy, char *sender, char *signal, GVariant *params, gpointer user_data) {
    (void)proxy;
    (void)sender;
    (void)user_data;
    if (g_strcmp0(signal, "SettingChanged") != 0) {
        return;
    }
    const char *ns = NULL;
    const char *key = NULL;
    GVariant *value = NULL;
    g_variant_get(params, "(&s&sv)", &ns, &key, &value);
    if (g_strcmp0(ns, APPEARANCE_NS) == 0 && g_strcmp0(key, COLOR_KEY) == 0) {
        unsigned int scheme = 0;
        if (variant_uint(value, &scheme)) {
            apply_scheme(scheme);
        }
    }
    g_variant_unref(value);
}

static void on_gsettings_changed(GSettings *settings, char *key, gpointer user_data) {
    (void)key;
    (void)user_data;
    g_autofree char *value = g_settings_get_string(settings, "color-scheme");
    unsigned int scheme = 0;
    if (g_strcmp0(value, "prefer-dark") == 0) {
        scheme = 1;
    } else if (g_strcmp0(value, "prefer-light") == 0) {
        scheme = 2;
    }
    apply_scheme(scheme);
}

void gtklip_color_scheme_install(GtkApplication *app) {
    GError *error = NULL;
    GDBusProxy *proxy = g_dbus_proxy_new_for_bus_sync(G_BUS_TYPE_SESSION, G_DBUS_PROXY_FLAGS_NONE, NULL, PORTAL_BUS,
                                                      PORTAL_PATH, PORTAL_IFACE, NULL, &error);
    unsigned int scheme = 0;
    if (proxy != NULL) {
        scheme = scheme_from_portal(proxy);
        g_signal_connect(proxy, "g-signal", G_CALLBACK(on_portal_signal), NULL);
        g_object_set_data_full(G_OBJECT(app), "gtklip-color-portal", proxy, g_object_unref);
    } else {
        g_debug("sin portal de apariencia: %s", error != NULL ? error->message : "desconocido");
        g_clear_error(&error);
        scheme = scheme_from_gsettings();
        GSettingsSchemaSource *source = g_settings_schema_source_get_default();
        GSettingsSchema *schema =
            source != NULL ? g_settings_schema_source_lookup(source, "org.gnome.desktop.interface", TRUE) : NULL;
        if (schema != NULL && g_settings_schema_has_key(schema, "color-scheme")) {
            GSettings *gnome = g_settings_new("org.gnome.desktop.interface");
            g_signal_connect(gnome, "changed::color-scheme", G_CALLBACK(on_gsettings_changed), NULL);
            g_object_set_data_full(G_OBJECT(app), "gtklip-color-gsettings", gnome, g_object_unref);
        }
        g_clear_pointer(&schema, g_settings_schema_unref);
    }
    apply_scheme(scheme);
}
