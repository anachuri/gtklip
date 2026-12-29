#define _POSIX_C_SOURCE 200809L
#define G_LOG_DOMAIN "gtklip"
#include "log_file.h"

#include "paths.h"

#include <glib.h>
#include <glib/gstdio.h>
#include <stdio.h>
#include <time.h>

#define GTKLIP_LOG_MAX_BYTES (1U << 20)

static FILE *log_file;

static const char *level_name(GLogLevelFlags level) {
    if (level & G_LOG_LEVEL_ERROR) {
        return "ERROR";
    }
    if (level & G_LOG_LEVEL_CRITICAL) {
        return "CRITICAL";
    }
    if (level & G_LOG_LEVEL_WARNING) {
        return "WARNING";
    }
    if (level & G_LOG_LEVEL_MESSAGE) {
        return "MESSAGE";
    }
    if (level & G_LOG_LEVEL_INFO) {
        return "INFO";
    }
    return "DEBUG";
}

static gboolean worth_logging(GLogLevelFlags level, const char *domain) {
    if (level & (G_LOG_LEVEL_ERROR | G_LOG_LEVEL_CRITICAL | G_LOG_LEVEL_WARNING)) {
        return TRUE;
    }
    return domain != NULL && g_strcmp0(domain, "gtklip") == 0;
}

static GLogWriterOutput log_writer(GLogLevelFlags log_level, const GLogField *fields, gsize n_fields,
                                   gpointer user_data) {
    GLogWriterOutput out = g_log_writer_default(log_level, fields, n_fields, user_data);

    const char *message = NULL;
    const char *domain = NULL;
    for (gsize i = 0; i < n_fields; i++) {
        if (g_strcmp0(fields[i].key, "MESSAGE") == 0) {
            message = fields[i].value;
        } else if (g_strcmp0(fields[i].key, "DOMAIN") == 0) {
            domain = fields[i].value;
        }
    }
    if (log_file == NULL || message == NULL || !worth_logging(log_level, domain)) {
        return out;
    }

    char stamp[32];
    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    strftime(stamp, sizeof(stamp), "%Y-%m-%d %H:%M:%S", &tm);

    fprintf(log_file, "%s %-8s %-10s %s\n", stamp, level_name(log_level), domain != NULL ? domain : "-",
            message);
    fflush(log_file);
    return out;
}

void gtklip_log_file_install(void) {
    g_autofree char *cache = gtklip_cache_dir();
    g_autofree char *log_dir = g_build_filename(cache, "logs", NULL);
    g_autofree char *path = g_build_filename(log_dir, "gtklip.log", NULL);

    g_mkdir_with_parents(log_dir, 0700);

    GStatBuf st;
    if (g_stat(path, &st) == 0 && (guint64)st.st_size > GTKLIP_LOG_MAX_BYTES) {
        g_autofree char *old = g_strdup_printf("%s.1", path);
        g_unlink(old);
        g_rename(path, old);
    }

    FILE *fp = g_fopen(path, "a");
    if (fp == NULL) {
        return;
    }
    log_file = fp;

    g_log_set_writer_func(log_writer, NULL, NULL);
    fprintf(log_file, "--- gtklip start ---\n");
    fflush(log_file);
}
