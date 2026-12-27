#define G_LOG_DOMAIN "gtklip"
#include "search/ivf.h"

#include <sqlite3.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define IVF_META_STATE "ivf_state"
#define IVF_META_COUNT "ivf_n"
#define IVF_META_MIN_FRAMES "ivf_min_frames"
#define IVF_META_NPROBE "ivf_nprobe"
#define IVF_DEFAULT_MIN_FRAMES 4096
#define IVF_TRAIN_MAX 4096
#define IVF_ITERS 8
#define IVF_MAX_CENTROIDS 256
#define IVF_MIN_CENTROIDS 8

static float ivf_dot(const float *a, const float *b, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

static int ivf_argmax_cell(const float *centroids, int k, int dim, const float *v) {
    int best = 0;
    float best_score = -FLT_MAX;
    for (int c = 0; c < k; c++) {
        float score = ivf_dot(v, centroids + (size_t)c * dim, dim);
        if (score > best_score) {
            best_score = score;
            best = c;
        }
    }
    return best;
}

static int ivf_nlist_for(int n) {
    int k = (int)sqrt((double)n);
    if (k < IVF_MIN_CENTROIDS) {
        k = IVF_MIN_CENTROIDS;
    }
    if (k > IVF_MAX_CENTROIDS) {
        k = IVF_MAX_CENTROIDS;
    }
    return k < n ? k : n;
}

static int ivf_nprobe_for(int k) {
    int p = k / 8;
    if (p < 4) {
        p = 4;
    }
    if (p > 32) {
        p = 32;
    }
    return p < k ? p : k;
}

static gboolean ivf_exec(sqlite3 *sql, const char *text, GError **error) {
    char *errmsg = NULL;
    int rc = sqlite3_exec(sql, text, NULL, NULL, &errmsg);
    if (rc != SQLITE_OK) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_DB, "SQLite (%d): %s", rc,
                    errmsg != NULL ? errmsg : sqlite3_errmsg(sql));
        sqlite3_free(errmsg);
        return FALSE;
    }
    return TRUE;
}

static gboolean ivf_fail(sqlite3 *sql, int rc, GError **error) {
    g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_DB, "SQLite (%d): %s", rc, sqlite3_errmsg(sql));
    return FALSE;
}

/* Reservoir sample of embedding rows, capped at IVF_TRAIN_MAX. */
typedef struct {
    int dim;
    int cap;
    int seen;
    GRand *rng;
    float *data;
} IvfSample;

static void ivf_sample_push(IvfSample *sample, const float *v) {
    int dim = sample->dim;
    sample->seen++;
    if (sample->seen <= sample->cap) {
        memcpy(sample->data + (size_t)(sample->seen - 1) * dim, v, (size_t)dim * sizeof(float));
        return;
    }
    int j = g_rand_int_range(sample->rng, 0, sample->seen);
    if (j < sample->cap) {
        memcpy(sample->data + (size_t)j * dim, v, (size_t)dim * sizeof(float));
    }
}

/* Spherical k-means: kmeans++ seeding on the sample, then Lloyd iterations
   with cosine assignment. Centroids come out L2-normalized. */
static void ivf_kmeans(const float *sample, int m, int k, int dim, float *centroids, GRand *rng) {
    g_autofree double *d2 = g_new(double, (gsize)m);
    g_autofree int *counts = g_new(int, (gsize)k);
    g_autofree double *sums = g_new0(double, (gsize)k * dim);
    g_autofree float *best = g_new(float, (gsize)m);
    g_autofree int *chosen = g_new(int, (gsize)k);
    g_autofree float *row = g_new(float, (gsize)dim);

    int first = g_rand_int_range(rng, 0, m);
    memcpy(centroids, sample + (size_t)first * dim, (size_t)dim * sizeof(float));
    for (int i = 0; i < m; i++) {
        d2[i] = 1.0 - ivf_dot(sample + (size_t)i * dim, centroids, dim);
        if (d2[i] < 0.0) {
            d2[i] = 0.0;
        }
    }
    for (int c = 1; c < k; c++) {
        double total = 0.0;
        for (int i = 0; i < m; i++) {
            total += d2[i];
        }
        int pick;
        if (total <= 0.0) {
            pick = g_rand_int_range(rng, 0, m);
        } else {
            double r = g_rand_double(rng) * total;
            double acc = 0.0;
            pick = m - 1;
            for (int i = 0; i < m; i++) {
                acc += d2[i];
                if (acc >= r) {
                    pick = i;
                    break;
                }
            }
        }
        memcpy(centroids + (size_t)c * dim, sample + (size_t)pick * dim, (size_t)dim * sizeof(float));
        const float *center = centroids + (size_t)c * dim;
        for (int i = 0; i < m; i++) {
            double d = 1.0 - ivf_dot(sample + (size_t)i * dim, center, dim);
            if (d < 0.0) {
                d = 0.0;
            }
            if (d < d2[i]) {
                d2[i] = d;
            }
        }
    }

    for (int it = 0; it < IVF_ITERS; it++) {
        memset(sums, 0, (size_t)k * dim * sizeof(double));
        memset(counts, 0, (size_t)k * sizeof(int));
        for (int i = 0; i < m; i++) {
            const float *v = sample + (size_t)i * dim;
            int c = ivf_argmax_cell(centroids, k, dim, v);
            best[i] = ivf_dot(v, centroids + (size_t)c * dim, dim);
            counts[c]++;
            double *acc = sums + (size_t)c * dim;
            for (int j = 0; j < dim; j++) {
                acc[j] += v[j];
            }
        }
        int nchosen = 0;
        for (int c = 0; c < k; c++) {
            if (counts[c] == 0) {
                continue;
            }
            float *center = centroids + (size_t)c * dim;
            double inv = 1.0 / counts[c];
            for (int j = 0; j < dim; j++) {
                row[j] = (float)(sums[(size_t)c * dim + j] * inv);
            }
            gtklip_l2_normalize(row, dim);
            memcpy(center, row, (size_t)dim * sizeof(float));
        }
        for (int c = 0; c < k; c++) {
            if (counts[c] != 0) {
                continue;
            }
            int pick = -1;
            float pick_score = FLT_MAX;
            for (int i = 0; i < m; i++) {
                gboolean used = FALSE;
                for (int u = 0; u < nchosen; u++) {
                    if (chosen[u] == i) {
                        used = TRUE;
                        break;
                    }
                }
                if (!used && best[i] < pick_score) {
                    pick_score = best[i];
                    pick = i;
                }
            }
            if (pick < 0) {
                pick = g_rand_int_range(rng, 0, m);
            }
            chosen[nchosen++] = pick;
            memcpy(centroids + (size_t)c * dim, sample + (size_t)pick * dim,
                   (size_t)dim * sizeof(float));
        }
    }
}

gboolean ivf_rebuild(GtklipDb *db, GError **error) {
    sqlite3 *sql = db_handle(db);
    if (sql == NULL) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_DB, "Base no disponible");
        return FALSE;
    }
    int dim = GTKLIP_EMBED_DIM;

    IvfSample sample;
    memset(&sample, 0, sizeof(sample));
    sample.dim = dim;
    sample.cap = IVF_TRAIN_MAX;
    /* Fixed seed: the same frames always produce the same index. */
    sample.rng = g_rand_new_with_seed(0x9e3779b9u);
    sample.data = g_new(float, (gsize)sample.cap * dim);

    sqlite3_stmt *scan = NULL;
    int rc = sqlite3_prepare_v2(sql, "SELECT embedding FROM frames", -1, &scan, NULL);
    if (rc != SQLITE_OK) {
        ivf_fail(sql, rc, error);
        g_free(sample.data);
        g_rand_free(sample.rng);
        return FALSE;
    }
    int n = 0;
    while ((rc = sqlite3_step(scan)) == SQLITE_ROW) {
        const void *blob = sqlite3_column_blob(scan, 0);
        int nbytes = sqlite3_column_bytes(scan, 0);
        if (blob == NULL || nbytes != dim * (int)sizeof(float)) {
            sqlite3_finalize(scan);
            g_free(sample.data);
            g_rand_free(sample.rng);
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_DB,
                        "Embedding inválido en la base (%d bytes)", nbytes);
            return FALSE;
        }
        ivf_sample_push(&sample, (const float *)blob);
        n++;
    }
    sqlite3_finalize(scan);
    if (rc != SQLITE_DONE) {
        ivf_fail(sql, rc, error);
        g_free(sample.data);
        g_rand_free(sample.rng);
        return FALSE;
    }

    int m = sample.seen < sample.cap ? sample.seen : sample.cap;
    int k = ivf_nlist_for(n);

    g_autofree float *centroids = g_new(float, (gsize)(k > 0 ? k : 1) * dim);
    if (k > 0) {
        ivf_kmeans(sample.data, m, k, dim, centroids, sample.rng);
    }
    g_free(sample.data);
    g_rand_free(sample.rng);

    if (!ivf_exec(sql, "BEGIN IMMEDIATE;", error)) {
        return FALSE;
    }
    gboolean ok = ivf_exec(sql, "DELETE FROM ivf_cells; DELETE FROM ivf_centroids;", error);

    sqlite3_stmt *ins_centroid = NULL;
    sqlite3_stmt *ins_cell = NULL;
    sqlite3_stmt *ins_meta = NULL;
    sqlite3_stmt *scan_all = NULL;
    if (ok) {
        ok = sqlite3_prepare_v2(sql, "INSERT INTO ivf_centroids (vector) VALUES (?)", -1, &ins_centroid,
                                NULL) == SQLITE_OK &&
             sqlite3_prepare_v2(sql, "INSERT INTO ivf_cells (frame_id, cell) VALUES (?, ?)", -1, &ins_cell,
                                NULL) == SQLITE_OK &&
             sqlite3_prepare_v2(sql, "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", -1,
                                &ins_meta, NULL) == SQLITE_OK &&
             sqlite3_prepare_v2(sql, "SELECT id, embedding FROM frames", -1, &scan_all, NULL) ==
                 SQLITE_OK;
        if (!ok) {
            ivf_fail(sql, sqlite3_errcode(sql), error);
        }
    }
    if (ok) {
        for (int c = 0; c < k && ok; c++) {
            sqlite3_reset(ins_centroid);
            sqlite3_bind_blob(ins_centroid, 1, centroids + (size_t)c * dim,
                              dim * (int)sizeof(float), SQLITE_TRANSIENT);
            ok = sqlite3_step(ins_centroid) == SQLITE_DONE;
            if (!ok) {
                ivf_fail(sql, sqlite3_errcode(sql), error);
            }
        }
    }
    while (ok && (rc = sqlite3_step(scan_all)) == SQLITE_ROW) {
        sqlite3_int64 frame_id = sqlite3_column_int64(scan_all, 0);
        const void *blob = sqlite3_column_blob(scan_all, 1);
        int nbytes = sqlite3_column_bytes(scan_all, 1);
        if (blob == NULL || nbytes != dim * (int)sizeof(float)) {
            ivf_fail(sql, SQLITE_CORRUPT, error);
            ok = FALSE;
            break;
        }
        int cell = k > 0 ? ivf_argmax_cell(centroids, k, dim, (const float *)blob) : 0;
        sqlite3_reset(ins_cell);
        sqlite3_bind_int64(ins_cell, 1, frame_id);
        sqlite3_bind_int(ins_cell, 2, cell);
        ok = sqlite3_step(ins_cell) == SQLITE_DONE;
        if (!ok) {
            ivf_fail(sql, sqlite3_errcode(sql), error);
        }
    }
    if (ok && rc != SQLITE_DONE) {
        ivf_fail(sql, rc, error);
        ok = FALSE;
    }
    if (ok) {
        g_autofree char *count_text = g_strdup_printf("%d", n);
        sqlite3_reset(ins_meta);
        sqlite3_bind_text(ins_meta, 1, IVF_META_STATE, -1, SQLITE_STATIC);
        sqlite3_bind_text(ins_meta, 2, "ok", -1, SQLITE_STATIC);
        ok = sqlite3_step(ins_meta) == SQLITE_DONE;
        if (ok) {
            sqlite3_reset(ins_meta);
            sqlite3_bind_text(ins_meta, 1, IVF_META_COUNT, -1, SQLITE_STATIC);
            sqlite3_bind_text(ins_meta, 2, count_text, -1, SQLITE_TRANSIENT);
            ok = sqlite3_step(ins_meta) == SQLITE_DONE;
        }
        if (!ok) {
            ivf_fail(sql, sqlite3_errcode(sql), error);
        }
    }
    if (ins_centroid != NULL) {
        sqlite3_finalize(ins_centroid);
    }
    if (ins_cell != NULL) {
        sqlite3_finalize(ins_cell);
    }
    if (ins_meta != NULL) {
        sqlite3_finalize(ins_meta);
    }
    if (scan_all != NULL) {
        sqlite3_finalize(scan_all);
    }
    if (!ok) {
        ivf_exec(sql, "ROLLBACK;", NULL);
        return FALSE;
    }
    if (!ivf_exec(sql, "COMMIT;", error)) {
        ivf_exec(sql, "ROLLBACK;", NULL);
        return FALSE;
    }
    return TRUE;
}

typedef struct {
    float score;
    int index;
} IvfScored;

static int ivf_cmp_scored_desc(gconstpointer a, gconstpointer b) {
    const IvfScored *sa = a;
    const IvfScored *sb = b;
    if (sa->score < sb->score) {
        return 1;
    }
    if (sa->score > sb->score) {
        return -1;
    }
    return 0;
}

static int ivf_meta_int(GtklipDb *db, const char *key, int fallback) {
    g_autofree char *value = db_meta_get(db, key);
    if (value == NULL || value[0] == '\0') {
        return fallback;
    }
    return atoi(value);
}

static float *ivf_load_centroids(sqlite3 *sql, int *out_k) {
    sqlite3_stmt *count_stmt = NULL;
    int k = 0;
    if (sqlite3_prepare_v2(sql, "SELECT COUNT(*) FROM ivf_centroids", -1, &count_stmt, NULL) == SQLITE_OK &&
        sqlite3_step(count_stmt) == SQLITE_ROW) {
        k = sqlite3_column_int(count_stmt, 0);
    }
    sqlite3_finalize(count_stmt);
    if (k <= 0) {
        return NULL;
    }

    float *centroids = g_new(float, (gsize)k * GTKLIP_EMBED_DIM);
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(sql, "SELECT vector FROM ivf_centroids ORDER BY id", -1, &stmt, NULL) !=
        SQLITE_OK) {
        g_free(centroids);
        return NULL;
    }
    int i = 0;
    int rc;
    while (i < k && (rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        const void *blob = sqlite3_column_blob(stmt, 0);
        int nbytes = sqlite3_column_bytes(stmt, 0);
        if (blob == NULL || nbytes != GTKLIP_EMBED_DIM * (int)sizeof(float)) {
            i = -1;
            break;
        }
        memcpy(centroids + (size_t)i * GTKLIP_EMBED_DIM, blob,
               (size_t)GTKLIP_EMBED_DIM * sizeof(float));
        i++;
    }
    sqlite3_finalize(stmt);
    if (i != k) {
        g_free(centroids);
        return NULL;
    }
    for (int c = 0; c < k; c++) {
        gtklip_l2_normalize(centroids + (size_t)c * GTKLIP_EMBED_DIM, GTKLIP_EMBED_DIM);
    }
    *out_k = k;
    return centroids;
}

static GPtrArray *ivf_collect_cells(GtklipDb *db, const int *cells, int n_cells) {
    sqlite3 *sql = db_handle(db);
    GString *query = g_string_new(
        "SELECT f.file_path, f.timestamp_seconds, f.embedding, f.thumbnail_path "
        "FROM frames f JOIN ivf_cells c ON c.frame_id = f.id WHERE c.cell IN (");
    for (int i = 0; i < n_cells; i++) {
        if (i > 0) {
            g_string_append_c(query, ',');
        }
        g_string_append_c(query, '?');
    }
    g_string_append_c(query, ')');

    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(sql, query->str, -1, &stmt, NULL) != SQLITE_OK) {
        g_string_free(query, TRUE);
        return NULL;
    }
    g_string_free(query, TRUE);
    for (int i = 0; i < n_cells; i++) {
        sqlite3_bind_int(stmt, i + 1, cells[i]);
    }

    GPtrArray *rows = g_ptr_array_new();
    int rc;
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        const char *file_path = (const char *)sqlite3_column_text(stmt, 0);
        const char *thumb = (const char *)sqlite3_column_text(stmt, 3);
        const void *blob = sqlite3_column_blob(stmt, 2);
        int nbytes = sqlite3_column_bytes(stmt, 2);
        if (file_path == NULL || thumb == NULL || blob == NULL ||
            nbytes != GTKLIP_EMBED_DIM * (int)sizeof(float)) {
            g_warning("[ivf] fila de embedding inválida, se saltea");
            continue;
        }
        GtklipEmbedding *row = g_new0(GtklipEmbedding, 1);
        row->file_path = g_strdup(file_path);
        row->timestamp_seconds = sqlite3_column_double(stmt, 1);
        row->embedding_dim = GTKLIP_EMBED_DIM;
        row->embedding = g_memdup2(blob, (gsize)nbytes);
        row->thumbnail_path = g_strdup(thumb);
        g_ptr_array_add(rows, row);
    }
    sqlite3_finalize(stmt);
    if (rc != SQLITE_DONE) {
        for (guint i = 0; i < rows->len; i++) {
            gtklip_embedding_free(rows->pdata[i]);
        }
        g_ptr_array_free(rows, TRUE);
        return NULL;
    }
    return rows;
}

GPtrArray *ivf_candidates(GtklipDb *db, const float *query_embed) {
    if (db == NULL || query_embed == NULL) {
        return NULL;
    }
    sqlite3 *sql = db_handle(db);
    if (sql == NULL) {
        return NULL;
    }

    int n = db_frame_count(db);
    int min_frames = ivf_meta_int(db, IVF_META_MIN_FRAMES, IVF_DEFAULT_MIN_FRAMES);
    if (min_frames < 1) {
        min_frames = 1;
    }
    if (n < min_frames) {
        return NULL;
    }

    g_autofree char *state = db_meta_get(db, IVF_META_STATE);
    g_autofree char *built_n = db_meta_get(db, IVF_META_COUNT);
    gboolean fresh = state != NULL && strcmp(state, "ok") == 0 && built_n != NULL &&
                     atoi(built_n) == n;
    if (!fresh) {
        GError *rebuild_error = NULL;
        if (!ivf_rebuild(db, &rebuild_error)) {
            g_warning("[ivf] no se pudo armar el índice aproximado: %s",
                      rebuild_error != NULL ? rebuild_error->message : "error desconocido");
            if (rebuild_error != NULL) {
                g_error_free(rebuild_error);
            }
            return NULL;
        }
    }

    int k = 0;
    g_autofree float *centroids = ivf_load_centroids(sql, &k);
    if (centroids == NULL || k <= 0) {
        return NULL;
    }

    IvfScored *scored = g_new(IvfScored, (gsize)k);
    for (int c = 0; c < k; c++) {
        scored[c].score = ivf_dot(query_embed, centroids + (size_t)c * GTKLIP_EMBED_DIM,
                                  GTKLIP_EMBED_DIM);
        scored[c].index = c;
    }
    qsort(scored, (size_t)k, sizeof(IvfScored), ivf_cmp_scored_desc);

    int nprobe = ivf_meta_int(db, IVF_META_NPROBE, 0);
    if (nprobe <= 0 || nprobe > k) {
        nprobe = ivf_nprobe_for(k);
    }
    g_autofree int *cells = g_new(int, (gsize)nprobe);
    for (int i = 0; i < nprobe; i++) {
        cells[i] = scored[i].index;
    }
    g_free(scored);

    return ivf_collect_cells(db, cells, nprobe);
}
