#include "indexer/db.h"
#include "search/cosine_similarity.h"
#include "search/ivf.h"

#include <glib.h>
#include <glib/gstdio.h>
#include <stdio.h>
#include <string.h>

static int fails = 0;

static void check(int cond, const char *message) {
    if (!cond) {
        fprintf(stderr, "FAIL %s\n", message);
        fails++;
    }
}

#define DIM GTKLIP_EMBED_DIM
#define CLUSTERS 6
#define PER_CLUSTER 100
#define TOTAL (CLUSTERS * PER_CLUSTER)

static guint32 rng_state = 12345;

static float frand(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((rng_state >> 8) & 0xFFFFFF) * (1.0f / 16777216.0f);
}

/* Unit vector peaked at dimension `cluster`, with uniform noise elsewhere. */
static void make_embedding(float *v, int cluster) {
    for (int i = 0; i < DIM; i++) {
        v[i] = (frand() * 2.0f - 1.0f) * 0.04f;
    }
    v[cluster] += 1.0f;
    gtklip_l2_normalize(v, DIM);
}

typedef struct {
    float score;
    char *path;
} ScoredPath;

static int cmp_scored_desc(gconstpointer a, gconstpointer b) {
    const ScoredPath *sa = a;
    const ScoredPath *sb = b;
    if (sa->score < sb->score) {
        return 1;
    }
    if (sa->score > sb->score) {
        return -1;
    }
    return 0;
}

static void scored_path_free(gpointer data) {
    ScoredPath *sp = data;
    g_free(sp->path);
    g_free(sp);
}

static GPtrArray *ann_top(GPtrArray *candidates, const float *query, int k) {
    GPtrArray *scored = g_ptr_array_new_with_free_func(scored_path_free);
    for (guint i = 0; i < candidates->len; i++) {
        GtklipEmbedding *row = candidates->pdata[i];
        ScoredPath *sp = g_new0(ScoredPath, 1);
        sp->score = cosine_similarity(query, row->embedding, DIM);
        sp->path = g_strdup(row->file_path);
        g_ptr_array_add(scored, sp);
    }
    g_ptr_array_sort(scored, cmp_scored_desc);
    while (scored->len > (guint)k) {
        gpointer extra = g_ptr_array_steal_index(scored, scored->len - 1);
        scored_path_free(extra);
    }
    return scored;
}

static void free_rows(GPtrArray *rows) {
    for (guint i = 0; i < rows->len; i++) {
        gtklip_embedding_free(rows->pdata[i]);
    }
    g_ptr_array_free(rows, TRUE);
}

static void free_scored(GPtrArray *scored) {
    g_ptr_array_free(scored, TRUE);
}

int main(void) {
    g_autofree char *dir = g_dir_make_tmp("gtklip-ivf-XXXXXX", NULL);
    check(dir != NULL, "temp dir");
    if (dir == NULL) {
        return 1;
    }
    g_autofree char *path = g_build_filename(dir, "index.sqlite", NULL);
    GError *error = NULL;
    GtklipDb *db = db_init(path, &error);
    check(db != NULL, error != NULL ? error->message : "db_init");
    if (db == NULL) {
        return 1;
    }
    check(db_meta_set(db, "ivf_min_frames", "40", &error), "min frames meta");
    check(db_meta_set(db, "ivf_nprobe", "8", &error), "nprobe meta");

    g_autofree float *embedding = g_new(float, DIM);
    g_autofree char *file_path = g_new(char, 64);
    g_autofree char *thumb = g_strdup("/tmp/thumb.jpg");

    for (int i = 0; i < 10; i++) {
        make_embedding(embedding, i % CLUSTERS);
        g_snprintf(file_path, 64, "/v/c%d_small%02d.mp4", i % CLUSTERS, i);
        check(db_insert_embedding(db, file_path, i * 0.5, embedding, DIM, thumb, &error),
              "insert small batch");
    }
    GPtrArray *early = ivf_candidates(db, embedding);
    check(early == NULL, "ann stays off below min_frames");

    for (int i = 0; i < TOTAL; i++) {
        int cluster = i % CLUSTERS;
        make_embedding(embedding, cluster);
        g_snprintf(file_path, 64, "/v/c%d_%05d.mp4", cluster, i / CLUSTERS);
        if (!db_insert_embedding(db, file_path, i * 0.5, embedding, DIM, thumb, &error)) {
            check(FALSE, error != NULL ? error->message : "insert batch");
            break;
        }
    }
    check(db_frame_count(db) == 10 + TOTAL, "frame count");

    check(ivf_rebuild(db, &error), error != NULL ? error->message : "ivf_rebuild");

    float query[DIM];
    make_embedding(query, 0);

    GPtrArray *rows = db_get_all_embeddings(db, &error);
    check(rows != NULL && rows->len == 10 + TOTAL, "load all");
    GPtrArray *candidates = ivf_candidates(db, query);
    check(candidates != NULL, "ivf candidates");
    check(candidates != NULL && candidates->len > 0 && rows != NULL &&
              candidates->len < rows->len,
          "ann filters the scan");

    if (rows != NULL && candidates != NULL) {
        GPtrArray *ann = ann_top(candidates, query, 10);
        /* Cluster 0 dominates the exact ranking; ANN must surface the same
           cluster even if the exact top-10 picks different members. */
        int in_cluster = 0;
        for (guint i = 0; i < ann->len; i++) {
            if (strstr(((ScoredPath *)ann->pdata[i])->path, "/v/c0_") != NULL) {
                in_cluster++;
            }
        }
        check(in_cluster >= 8, "ann top-10 stays in the query cluster");
        check(strstr(((ScoredPath *)ann->pdata[0])->path, "/v/c0_") != NULL,
              "top hit is cluster 0");
        free_scored(ann);
    }
    free_rows(candidates);
    free_rows(rows);

    /* Inserts mark the index dirty; the next query rebuilds it. */
    for (int i = 0; i < 60; i++) {
        make_embedding(embedding, 1);
        g_snprintf(file_path, 64, "/v/c1_extra%03d.mp4", i);
        check(db_insert_embedding(db, file_path, 900.0 + i, embedding, DIM, thumb, &error),
              "insert extra");
    }
    g_autofree char *state = db_meta_get(db, "ivf_state");
    check(g_strcmp0(state, "dirty") == 0, "dirty flag after inserts");
    GPtrArray *again = ivf_candidates(db, query);
    check(again != NULL && again->len > 0, "rebuild on dirty index");
    g_autofree char *state2 = db_meta_get(db, "ivf_state");
    g_autofree char *built = db_meta_get(db, "ivf_n");
    check(g_strcmp0(state2, "ok") == 0, "state ok after rebuild");
    check(g_strcmp0(built, "670") == 0, "ivf_n tracks frame count");
    free_rows(again);

    /* Below the threshold the ANN layer stays out and the caller falls back. */
    g_autofree char *path2 = g_build_filename(dir, "small.sqlite", NULL);
    GtklipDb *small = db_init(path2, &error);
    check(small != NULL, "small db_init");
    if (small != NULL) {
        for (int i = 0; i < 5; i++) {
            make_embedding(embedding, i);
            g_snprintf(file_path, 64, "/s/%d.mp4", i);
            db_insert_embedding(small, file_path, i, embedding, DIM, thumb, &error);
        }
        GPtrArray *none = ivf_candidates(small, query);
        check(none == NULL, "no ann for tiny index");
        db_close(small);
    }

    db_close(db);
    g_unlink(path);
    g_unlink(path2);
    g_rmdir(dir);
    if (error != NULL) {
        fprintf(stderr, "error: %s\n", error->message);
        g_error_free(error);
        return 1;
    }
    if (fails != 0) {
        return 1;
    }
    printf("ivf ok\n");
    return 0;
}
