#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#define G_LOG_DOMAIN "gtklip"
#include "model_download.h"

#include "paths.h"

#include <glib/gstdio.h>
#include <libsoup/soup.h>
#include <string.h>

struct GtklipModelDownload {
    GThread *thread;
    GMutex mu;
    gboolean cancelled;
    gboolean finalize;
    gboolean joined;
    gint refs;
    GtklipDownloadProgress progress;
    GtklipDownloadDone done;
    gpointer user_data;
};

typedef struct {
    const char *url;
    const char *filename;
    const char *sha256;
    guint64 expected_size;
} DownloadItem;

static const DownloadItem VISION_TEXT_ITEMS[] = {
    {"https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model.onnx", "clip-vision.onnx",
     "fd6e1402a588279d1723c7534d4bcba5bc0b14b47dfab0e46f8c47b8270d7d40", 351685709},
    {"https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/resolve/main/onnx/model.onnx",
     "mclip-text.onnx", "ca09969eb6e0f36fb1622654d1b47ac2025f576794f48b249a50b78d4b70373f", 539049415},
    {"https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/resolve/main/vocab.txt",
     "mclip-vocab.txt", "fe0fda7c425b48c516fc8f160d594c8022a0808447475c1a7c6d6479763f310c", 995526},
    {"https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/resolve/main/2_Dense/"
     "model.safetensors",
     "mclip-dense.safetensors", "d12568dc7300970a4d3dbb49068ad16cd89b99840b74b026f8e48071e9414f74", 1572984},
};

static const DownloadItem VOICE_ITEMS[] = {
    {"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin", "ggml-base.bin",
     "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe", 147951465},
};

static char *sha256_of_file(const char *path) {
    GStatBuf st;
    if (g_stat(path, &st) != 0) {
        return NULL;
    }
    gsize len = (gsize)st.st_size;
    if ((goffset)len != st.st_size) {
        return NULL;
    }
    g_autofree char *contents = NULL;
    gsize real_len = 0;
    if (!g_file_get_contents(path, &contents, &real_len, NULL) || real_len != len) {
        return NULL;
    }
    return g_compute_checksum_for_data(G_CHECKSUM_SHA256, (const guchar *)contents, real_len);
}

static gboolean file_matches(const char *path, guint64 expected_size, const char *sha256) {
    if (!g_file_test(path, G_FILE_TEST_IS_REGULAR)) {
        return FALSE;
    }
    GStatBuf st;
    if (g_stat(path, &st) != 0 || (guint64)st.st_size != expected_size) {
        return FALSE;
    }
    if (sha256 == NULL) {
        return TRUE;
    }
    g_autofree char *hash = sha256_of_file(path);
    return hash != NULL && g_ascii_strcasecmp(hash, sha256) == 0;
}

static gboolean dense_bin_ready(const char *dir) {
    g_autofree char *dense = g_build_filename(dir, "mclip-dense.bin", NULL);
    GStatBuf st;
    return g_stat(dense, &st) == 0 && st.st_size == 1572864;
}

static gboolean special_file_ready(const char *dir, GtklipModelKind kind) {
    if (kind == MODELS_VOICE) {
        g_autofree char *path = g_build_filename(dir, "ggml-base.bin", NULL);
        return file_matches(path, VOICE_ITEMS[0].expected_size, VOICE_ITEMS[0].sha256);
    }
    g_autofree char *vision = g_build_filename(dir, "clip-vision.onnx", NULL);
    g_autofree char *text = g_build_filename(dir, "mclip-text.onnx", NULL);
    g_autofree char *vocab = g_build_filename(dir, "mclip-vocab.txt", NULL);
    return file_matches(vision, VISION_TEXT_ITEMS[0].expected_size, VISION_TEXT_ITEMS[0].sha256) &&
           file_matches(text, VISION_TEXT_ITEMS[1].expected_size, VISION_TEXT_ITEMS[1].sha256) &&
           file_matches(vocab, VISION_TEXT_ITEMS[2].expected_size, VISION_TEXT_ITEMS[2].sha256) &&
           dense_bin_ready(dir);
}

gboolean gtklip_models_ready(const char *models_dir, GtklipModelKind kind) {
    if (models_dir != NULL && special_file_ready(models_dir, kind)) {
        return TRUE;
    }
    g_autofree char *user_dir = gtklip_models_user_dir();
    return special_file_ready(user_dir, kind);
}

/* Extracts linear.weight (F32 [512, 768]) from the safetensors archive into dense_path. */
static gboolean write_dense_bin(const char *safetensors_path, const char *dense_path, GError **error) {
    FILE *fp = g_fopen(safetensors_path, "rb");
    if (fp == NULL) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo leer %s", safetensors_path);
        return FALSE;
    }
    gboolean ok = FALSE;
    guint64 start = 0;
    guint64 header_len = 0;

    unsigned char lenbuf[8];
    if (fread(lenbuf, 1, 8, fp) == 8) {
        for (int i = 0; i < 8; i++) {
            header_len |= (guint64)lenbuf[i] << (8 * i);
        }
    }
    if (header_len > 0 && header_len <= (1U << 20)) {
        g_autofree char *header = g_malloc((gsize)header_len + 1);
        if (fread(header, 1, (gsize)header_len, fp) == (gsize)header_len) {
            header[header_len] = '\0';
            const char *offsets = strstr(header, "\"data_offsets\":[");
            if (strstr(header, "\"linear.weight\"") != NULL && strstr(header, "\"dtype\":\"F32\"") != NULL &&
                offsets != NULL) {
                guint64 end = 0;
                offsets += strlen("\"data_offsets\":[");
                if (sscanf(offsets, "%llu,%llu", (unsigned long long *)&start, (unsigned long long *)&end) == 2 &&
                    end - start == 1572864) {
                    ok = TRUE;
                }
            }
        }
    }
    if (!ok) {
        fclose(fp);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME,
                    "El archivo de la matriz mCLIP no tiene el formato esperado");
        return FALSE;
    }

    if (fseeko(fp, (off_t)(8 + header_len + start), SEEK_SET) != 0) {
        fclose(fp);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo leer %s", safetensors_path);
        return FALSE;
    }

    g_autofree char *tmp_path = g_strdup_printf("%s.tmp", dense_path);
    FILE *out = g_fopen(tmp_path, "wb");
    if (out == NULL) {
        fclose(fp);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo guardar %s", dense_path);
        return FALSE;
    }
    gsize remaining = 1572864;
    char buffer[65536];
    gboolean wrote_all = TRUE;
    while (remaining > 0) {
        gsize chunk = remaining < sizeof(buffer) ? remaining : sizeof(buffer);
        if (fread(buffer, 1, chunk, fp) != chunk || fwrite(buffer, 1, chunk, out) != chunk) {
            wrote_all = FALSE;
            break;
        }
        remaining -= chunk;
    }
    int close_rc = fclose(out);
    fclose(fp);
    if (!wrote_all || close_rc != 0 || g_rename(tmp_path, dense_path) != 0) {
        g_unlink(tmp_path);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo guardar %s", dense_path);
        return FALSE;
    }
    return TRUE;
}

typedef struct {
    GtklipModelDownload *download;
    char *label;
    double fraction;
} ProgressMessage;

static void download_unref(GtklipModelDownload *download) {
    if (!g_atomic_int_dec_and_test(&download->refs)) {
        return;
    }
    gboolean join = FALSE;
    GThread *thread = NULL;
    g_mutex_lock(&download->mu);
    if (!download->joined) {
        download->joined = TRUE;
        join = TRUE;
        thread = download->thread;
    }
    g_mutex_unlock(&download->mu);
    if (join && thread != NULL) {
        g_thread_join(thread);
    }
    g_mutex_clear(&download->mu);
    g_free(download);
}

static gboolean emit_progress(gpointer data) {
    ProgressMessage *message = data;
    GtklipModelDownload *download = message->download;
    gboolean skip = FALSE;
    g_mutex_lock(&download->mu);
    skip = download->finalize;
    g_mutex_unlock(&download->mu);
    if (!skip && download->progress != NULL) {
        download->progress(message->label, message->fraction, download->user_data);
    }
    download_unref(download);
    g_free(message->label);
    g_free(message);
    return G_SOURCE_REMOVE;
}

static void post_progress(GtklipModelDownload *download, const char *label, double fraction) {
    g_mutex_lock(&download->mu);
    gboolean finalize = download->finalize;
    g_mutex_unlock(&download->mu);
    if (finalize) {
        return;
    }
    g_atomic_int_inc(&download->refs);
    ProgressMessage *message = g_new0(ProgressMessage, 1);
    message->download = download;
    message->label = g_strdup(label);
    message->fraction = fraction;
    g_idle_add(emit_progress, message);
}

typedef struct {
    GtklipModelDownload *download;
    gboolean ok;
    char *error_message;
} DoneMessage;

static gboolean emit_done(gpointer data) {
    DoneMessage *message = data;
    GtklipModelDownload *download = message->download;
    gboolean skip = FALSE;
    GtklipDownloadDone done = NULL;
    gpointer user_data = NULL;
    g_mutex_lock(&download->mu);
    skip = download->finalize;
    if (!skip) {
        done = download->done;
        user_data = download->user_data;
    }
    g_mutex_unlock(&download->mu);
    if (done != NULL) {
        done(message->ok, message->error_message, user_data);
    }
    download_unref(download);
    g_free(message->error_message);
    g_free(message);
    return G_SOURCE_REMOVE;
}

static gboolean download_cancelled(GtklipModelDownload *download) {
    g_mutex_lock(&download->mu);
    gboolean cancelled = download->cancelled;
    g_mutex_unlock(&download->mu);
    return cancelled;
}

/* Downloads url into path + ".part" and atomically renames it after the SHA-256 check. */
static gboolean fetch_item(GtklipModelDownload *download, SoupSession *session, const DownloadItem *item,
                           const char *path, const char *label, double fraction_base, double fraction_span,
                           GError **error) {
    if (download_cancelled(download)) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Descarga cancelada");
        return FALSE;
    }
    g_autofree char *tmp_path = g_strdup_printf("%s.part", path);
    g_unlink(tmp_path);

    g_autoptr(SoupMessage) message = soup_message_new(SOUP_METHOD_GET, item->url);
    if (message == NULL) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODELS_MISSING, "No se pudo preparar la descarga de %s", item->url);
        return FALSE;
    }
    GInputStream *stream = soup_session_send(session, message, NULL, error);
    if (stream == NULL) {
        g_unlink(tmp_path);
        return FALSE;
    }
    if (soup_message_get_status(message) != SOUP_STATUS_OK) {
        g_object_unref(stream);
        g_unlink(tmp_path);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODELS_MISSING, "La descarga de %s falló (%u)", item->filename,
                    soup_message_get_status(message));
        return FALSE;
    }

    FILE *out = g_fopen(tmp_path, "wb");
    if (out == NULL) {
        g_object_unref(stream);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo guardar %s", tmp_path);
        return FALSE;
    }

    guint64 total = 0;
    gboolean ok = FALSE;
    char buffer[65536];
    for (;;) {
        if (download_cancelled(download)) {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Descarga cancelada");
            break;
        }
        gssize got = g_input_stream_read(stream, buffer, sizeof(buffer), NULL, error);
        if (got < 0) {
            break;
        }
        if (got == 0) {
            ok = TRUE;
            break;
        }
        if (fwrite(buffer, 1, (gsize)got, out) != (gsize)got) {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo guardar %s", tmp_path);
            break;
        }
        total += (guint64)got;
        double fraction = item->expected_size > 0 ? (double)total / (double)item->expected_size : 0.0;
        if (fraction > 1.0) {
            fraction = 1.0;
        }
        post_progress(download, label, fraction_base + fraction_span * fraction);
    }
    int close_rc = fclose(out);
    g_object_unref(stream);

    if (!ok || close_rc != 0) {
        g_unlink(tmp_path);
        return FALSE;
    }
    if (total != item->expected_size) {
        g_unlink(tmp_path);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODELS_MISSING,
                    "La descarga de %s quedó incompleta (%llu de %llu bytes)", item->filename,
                    (unsigned long long)total, (unsigned long long)item->expected_size);
        return FALSE;
    }
    g_autofree char *file_hash = sha256_of_file(tmp_path);
    if (file_hash == NULL || g_ascii_strcasecmp(file_hash, item->sha256) != 0) {
        g_unlink(tmp_path);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODELS_MISSING, "La verificación de %s no coincide",
                    item->filename);
        return FALSE;
    }
    if (g_rename(tmp_path, path) != 0) {
        g_unlink(tmp_path);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo guardar %s", path);
        return FALSE;
    }
    return TRUE;
}

typedef struct {
    GtklipModelDownload *download;
    char *user_dir;
    GtklipModelKind kind;
} DownloadJob;

static gpointer job_thread(gpointer data) {
    DownloadJob *job = data;
    GtklipModelDownload *download = job->download;
    g_autoptr(GError) error = NULL;
    gboolean ok = TRUE;
    g_warning("[models] iniciando descarga kind=%d en %s", (int)job->kind, job->user_dir);

    const DownloadItem *sets[2];
    guint n_sets = 0;
    guint n_items[2] = {0, 0};
    if (job->kind == MODELS_VOICE) {
        sets[n_sets] = VOICE_ITEMS;
        n_items[n_sets] = G_N_ELEMENTS(VOICE_ITEMS);
        n_sets++;
    } else {
        sets[n_sets] = VISION_TEXT_ITEMS;
        n_items[n_sets] = G_N_ELEMENTS(VISION_TEXT_ITEMS);
        n_sets++;
        if (job->kind == MODELS_ALL) {
            sets[n_sets] = VOICE_ITEMS;
            n_items[n_sets] = G_N_ELEMENTS(VOICE_ITEMS);
            n_sets++;
        }
    }

    if (g_mkdir_with_parents(job->user_dir, 0700) != 0) {
        g_set_error(&error, GTKLIP_ERROR, GTKLIP_ERR_STORAGE, "No se pudo crear %s", job->user_dir);
        ok = FALSE;
    }

    g_autoptr(SoupSession) session = soup_session_new();
    double total_bytes = 0;
    for (guint s = 0; s < n_sets; s++) {
        for (guint i = 0; i < n_items[s]; i++) {
            total_bytes += (double)sets[s][i].expected_size;
        }
    }

    for (guint s = 0; ok && s < n_sets; s++) {
        for (guint i = 0; ok && i < n_items[s]; i++) {
            const DownloadItem *item = &sets[s][i];
            if (download_cancelled(download)) {
                g_set_error(&error, GTKLIP_ERROR, GTKLIP_ERR_CANCELLED, "Descarga cancelada");
                ok = FALSE;
                break;
            }
            g_autofree char *path = g_build_filename(job->user_dir, item->filename, NULL);
            if (file_matches(path, item->expected_size, item->sha256)) {
                continue;
            }
            g_autofree char *label = g_strdup_printf("Descargando %s…", item->filename);
            double base = 0;
            for (guint ps = 0; ps < s; ps++) {
                for (guint pi = 0; pi < n_items[ps]; pi++) {
                    base += (double)sets[ps][pi].expected_size / total_bytes;
                }
            }
            for (guint pi = 0; pi < i; pi++) {
                base += (double)sets[s][pi].expected_size / total_bytes;
            }
            double span = (double)item->expected_size / total_bytes;
            if (!fetch_item(download, session, item, path, label, base, span, &error)) {
                ok = FALSE;
            }
        }
    }

    if (ok && job->kind != MODELS_VOICE) {
        post_progress(download, "Preparando la búsqueda multilingüe…", 1.0);
        g_autofree char *dense_path = g_build_filename(job->user_dir, "mclip-dense.bin", NULL);
        g_autofree char *st_path = g_build_filename(job->user_dir, "mclip-dense.safetensors", NULL);
        GStatBuf st;
        if ((g_stat(dense_path, &st) != 0 || st.st_size != 1572864) &&
            !write_dense_bin(st_path, dense_path, &error)) {
            ok = FALSE;
        }
        g_unlink(st_path);
    }

    if (!ok) {
        g_warning("[models] descarga falló: %s", error != NULL ? error->message : "error desconocido");
    } else {
        g_warning("[models] descarga completa");
    }
    DoneMessage *done = g_new0(DoneMessage, 1);
    done->download = download;
    done->ok = ok;
    if (!ok && error != NULL) {
        done->error_message = g_strdup(error->message);
    }
    g_mutex_lock(&download->mu);
    gboolean finalize = download->finalize;
    g_mutex_unlock(&download->mu);
    g_free(job->user_dir);
    g_free(job);
    if (finalize) {
        g_free(done->error_message);
        g_free(done);
        download_unref(download);
        return NULL;
    }
    g_atomic_int_inc(&download->refs);
    g_idle_add(emit_done, done);
    return NULL;
}

GtklipModelDownload *gtklip_model_download_start(const char *user_dir, GtklipModelKind kind,
                                                 GtklipDownloadProgress progress, GtklipDownloadDone done,
                                                 gpointer user_data) {
    GtklipModelDownload *download = g_new0(GtklipModelDownload, 1);
    g_mutex_init(&download->mu);
    download->refs = 2; /* caller + the worker thread */
    download->progress = progress;
    download->done = done;
    download->user_data = user_data;

    DownloadJob *job = g_new0(DownloadJob, 1);
    job->download = download;
    job->user_dir = g_strdup(user_dir);
    job->kind = kind;

    g_mutex_lock(&download->mu);
    download->thread = g_thread_new("gtklip-model-download", job_thread, job);
    g_mutex_unlock(&download->mu);
    return download;
}

void gtklip_model_download_cancel(GtklipModelDownload *download) {
    if (download == NULL) {
        return;
    }
    g_mutex_lock(&download->mu);
    download->cancelled = TRUE;
    g_mutex_unlock(&download->mu);
}

void gtklip_model_download_free(GtklipModelDownload *download) {
    if (download == NULL) {
        return;
    }
    g_mutex_lock(&download->mu);
    download->finalize = TRUE;
    gboolean cancelled_needed = !download->cancelled;
    download->cancelled = TRUE;
    gboolean join = FALSE;
    GThread *thread = NULL;
    if (!download->joined && download->thread != NULL) {
        download->joined = TRUE;
        join = TRUE;
        thread = download->thread;
    }
    g_mutex_unlock(&download->mu);
    if (cancelled_needed) {
        /* the cancel flag is already set above */
    }
    if (join && thread != NULL) {
        g_thread_join(thread);
    }
    download_unref(download);
}
