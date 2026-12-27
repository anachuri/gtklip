/* Manual benchmark harness, not part of `meson test`.
 *
 *   bench_index index   <videos_dir> [work_dir]   index frames of every video
 *   bench_index extract <video> <out_dir>          time frame_extractor only
 *   bench_index infer   <jpgs_dir>                 time clip_vision per JPEG
 *
 * work_dir holds index.sqlite and the JPEG cache; create it fresh per run.
 */
#include "indexer/db.h"
#include "indexer/frame_extractor.h"
#include "indexer/pipeline.h"
#include "inference/clip_vision.h"
#include "inference/mclip_text.h"
#include "paths.h"
#include "search/cosine_similarity.h"
#include "search/ivf.h"
#include "search/search.h"

#include <dirent.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void usage(void) {
    fprintf(stderr, "usage: bench_index index <videos_dir> [work_dir]\n"
                    "       bench_index extract <video> <out_dir>\n"
                    "       bench_index infer <jpgs_dir>\n"
                    "       bench_index ivfbench <n_embeddings>\n"
                    "       bench_index searchbench <db_path> [query]\n");
}

static int cmp_str(gconstpointer a, gconstpointer b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static GPtrArray *list_ext(const char *dir, const char **exts, int n_exts) {
    GPtrArray *out = g_ptr_array_new_with_free_func(g_free);
    DIR *d = opendir(dir);
    if (d == NULL) {
        return out;
    }
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') {
            continue;
        }
        for (int i = 0; i < n_exts; i++) {
            gsize len = strlen(ent->d_name);
            gsize elen = strlen(exts[i]);
            if (len > elen && g_ascii_strcasecmp(ent->d_name + len - elen, exts[i]) == 0) {
                g_ptr_array_add(out, g_build_filename(dir, ent->d_name, NULL));
                break;
            }
        }
    }
    closedir(d);
    g_ptr_array_sort(out, cmp_str);
    return out;
}

static void print_rss(const char *tag) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    fprintf(stderr, "[%s] maxrss_self=%ld kB\n", tag, (long)ru.ru_maxrss);
    getrusage(RUSAGE_CHILDREN, &ru);
    fprintf(stderr, "[%s] maxrss_children=%ld kB\n", tag, (long)ru.ru_maxrss);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        usage();
        return 2;
    }
    const char *mode = argv[1];
    GError *error = NULL;

    if (strcmp(mode, "extract") == 0) {
        if (argc < 4) {
            usage();
            return 2;
        }
        GPtrArray *frames = NULL;
        double t0 = now_sec();
        if (!frame_extractor_extract(argv[2], argv[3], 2.0, &frames, &error)) {
            fprintf(stderr, "extract FAIL: %s\n", error->message);
            return 1;
        }
        double dt = now_sec() - t0;
        printf("extract %s -> %u frames in %.2fs (%.1f fps)\n", argv[2], frames->len, dt,
               frames->len / dt);
        g_ptr_array_free(frames, TRUE);
        print_rss("extract");
        return 0;
    }

    if (strcmp(mode, "infer") == 0) {
        if (argc < 3) {
            usage();
            return 2;
        }
        g_autofree char *models = gtklip_models_dir();
        g_autofree char *model = g_build_filename(models, "clip-vision.onnx", NULL);
        ClipVision *vision = clip_vision_create(model, &error);
        if (vision == NULL) {
            fprintf(stderr, "model FAIL: %s\n", error->message);
            return 1;
        }
        const char *exts[] = {".jpg", ".jpeg"};
        GPtrArray *files = list_ext(argv[2], exts, 2);
        double t0 = now_sec();
        guint done = 0;
        for (guint i = 0; i < files->len; i++) {
            float embed[GTKLIP_EMBED_DIM];
            if (!clip_vision_embed_file(vision, files->pdata[i], embed, &error)) {
                fprintf(stderr, "embed FAIL %s: %s\n", (char *)files->pdata[i], error->message);
                g_error_free(error);
                error = NULL;
                continue;
            }
            done++;
        }
        double dt = now_sec() - t0;
        printf("infer %u/%u jpegs in %.2fs (%.3f s/frame)\n", done, files->len, dt, dt / (done ? done : 1));
        clip_vision_free(vision);
        g_ptr_array_free(files, TRUE);
        print_rss("infer");
        return 0;
    }

    if (strcmp(mode, "inferbatch") == 0) {
        if (argc < 3) {
            usage();
            return 2;
        }
        int batch = argc > 3 ? atoi(argv[3]) : 8;
        g_autofree char *models = gtklip_models_dir();
        g_autofree char *model = g_build_filename(models, "clip-vision.onnx", NULL);
        ClipVision *vision = clip_vision_create(model, &error);
        if (vision == NULL) {
            fprintf(stderr, "model FAIL: %s\n", error->message);
            return 1;
        }
        const char *exts[] = {".jpg", ".jpeg"};
        GPtrArray *files = list_ext(argv[2], exts, 2);
        g_autofree float *embeds = g_new(float, (size_t)files->len * GTKLIP_EMBED_DIM);
        double t0 = now_sec();
        guint done = 0;
        for (guint i = 0; i < files->len; i += (guint)batch) {
            guint n = files->len - i < (guint)batch ? files->len - i : (guint)batch;
            const char **paths = g_new(const char *, n);
            for (guint j = 0; j < n; j++) {
                paths[j] = files->pdata[i + j];
            }
            if (!clip_vision_embed_files(vision, paths, (int)n, embeds + (size_t)i * GTKLIP_EMBED_DIM,
                                         &error)) {
                fprintf(stderr, "batch FAIL n=%u: %s\n", n, error->message);
                g_error_free(error);
                error = NULL;
                g_free(paths);
                break;
            }
            g_free(paths);
            done += n;
        }
        /* Sanity: batch embeddings must match single-image runs. */
        if (done > 0) {
            float single[GTKLIP_EMBED_DIM];
            if (clip_vision_embed_file(vision, files->pdata[0], single, &error)) {
                float dot = 0.0f;
                for (int i = 0; i < GTKLIP_EMBED_DIM; i++) {
                    dot += single[i] * embeds[i];
                }
                printf("batch-vs-single cosine[0] = %.6f\n", dot);
            }
        }
        double dt = now_sec() - t0;
        printf("inferbatch %u/%u jpegs (batch=%d) in %.2fs (%.3f s/frame)\n", done, files->len, batch, dt,
               dt / (done ? done : 1));
        clip_vision_free(vision);
        g_ptr_array_free(files, TRUE);
        print_rss("inferbatch");
        return 0;
    }

    if (strcmp(mode, "ivfbench") == 0) {
        /* ANN scaling: N clustered synthetic embeddings, then rebuild + query
         * timings for the IVF index vs the exact full scan. */
        int n = argc > 2 ? atoi(argv[2]) : 50000;
        int clusters = 50;
        g_autofree char *work = g_dir_make_tmp("gtklip-ivfbench-XXXXXX", NULL);
        g_autofree char *db_path = g_build_filename(work, "index.sqlite", NULL);
        GtklipDb *db = db_init(db_path, &error);
        if (db == NULL) {
            fprintf(stderr, "db FAIL: %s\n", error->message);
            return 1;
        }
        db_meta_set(db, "ivf_min_frames", "100", &error);

        guint32 rng = 999;
        g_autofree float *emb = g_new(float, GTKLIP_EMBED_DIM);
        g_autofree char *fpath = g_new(char, 64);
        g_autofree char *thumb = g_strdup("/tmp/t.jpg");
        double t0 = now_sec();
        for (int i = 0; i < n; i++) {
            int cluster = i % clusters;
            for (int d = 0; d < GTKLIP_EMBED_DIM; d++) {
                rng = rng * 1664525u + 1013904223u;
                emb[d] = ((rng >> 8) & 0xFFFFFF) * (1.0f / 16777216.0f) * 0.08f - 0.04f;
            }
            emb[cluster] += 1.0f;
            gtklip_l2_normalize(emb, GTKLIP_EMBED_DIM);
            g_snprintf(fpath, 64, "/v/c%d_%08d.mp4", cluster, i);
            if (!db_insert_embedding(db, fpath, i * 0.5, emb, GTKLIP_EMBED_DIM, thumb, &error)) {
                fprintf(stderr, "insert FAIL: %s\n", error->message);
                return 1;
            }
        }
        double t_insert = now_sec() - t0;
        printf("insert %d embeddings: %.2fs (%.0f/s)\n", n, t_insert, n / t_insert);

        /* Query vector from cluster 0. */
        for (int d = 0; d < GTKLIP_EMBED_DIM; d++) {
            rng = rng * 1664525u + 1013904223u;
            emb[d] = ((rng >> 8) & 0xFFFFFF) * (1.0f / 16777216.0f) * 0.08f - 0.04f;
        }
        emb[0] += 1.0f;
        gtklip_l2_normalize(emb, GTKLIP_EMBED_DIM);

        t0 = now_sec();
        gboolean rebuilt = ivf_rebuild(db, &error);
        double t_rebuild = now_sec() - t0;
        printf("ivf_rebuild: %s %.2fs\n", rebuilt ? "ok" : "FAIL", t_rebuild);

        t0 = now_sec();
        GPtrArray *cand = ivf_candidates(db, emb);
        double t_cand = now_sec() - t0;
        printf("ivf_candidates: %u rows in %.1f ms\n", cand != NULL ? cand->len : 0, t_cand * 1000);

        t0 = now_sec();
        GPtrArray *all = db_get_all_embeddings(db, &error);
        double t_load = now_sec() - t0;
        t0 = now_sec();
        float best = -2.f;
        for (guint i = 0; i < all->len; i++) {
            GtklipEmbedding *row = all->pdata[i];
            float s = cosine_similarity(emb, row->embedding, GTKLIP_EMBED_DIM);
            if (s > best) {
                best = s;
            }
        }
        double t_scan = now_sec() - t0;
        printf("exact: load %.1f ms + scan %.1f ms (best %.3f)\n", t_load * 1000, t_scan * 1000, best);

        /* Rescore ANN candidates the way search.c does. */
        if (cand != NULL) {
            t0 = now_sec();
            float ann_best = -2.f;
            for (guint i = 0; i < cand->len; i++) {
                GtklipEmbedding *row = cand->pdata[i];
                float s = cosine_similarity(emb, row->embedding, GTKLIP_EMBED_DIM);
                if (s > ann_best) {
                    ann_best = s;
                }
            }
            printf("ann rescore %u rows: %.1f ms (best %.3f)\n", cand->len, (now_sec() - t0) * 1000, ann_best);
            for (guint i = 0; i < cand->len; i++) {
                gtklip_embedding_free(cand->pdata[i]);
            }
            g_ptr_array_free(cand, TRUE);
        }
        for (guint i = 0; i < all->len; i++) {
            gtklip_embedding_free(all->pdata[i]);
        }
        g_ptr_array_free(all, TRUE);
        db_close(db);
        return 0;
    }

    if (strcmp(mode, "searchbench") == 0) {
        /* Search latency breakdown on a real index: text embed, IVF candidates,
         * exact full scan and the full search_by_embedding path. */
        if (argc < 3) {
            usage();
            return 2;
        }
        const char *query = argc > 3 ? argv[3] : "una escena al aire libre";
        GtklipDb *db = db_init(argv[2], &error);
        if (db == NULL) {
            fprintf(stderr, "db FAIL: %s\n", error->message);
            return 1;
        }
        g_autofree char *models = gtklip_models_dir();
        g_autofree char *model = g_build_filename(models, "mclip-text.onnx", NULL);
        g_autofree char *vocab = g_build_filename(models, "mclip-vocab.txt", NULL);
        g_autofree char *dense = g_build_filename(models, "mclip-dense.bin", NULL);
        MclipText *text = mclip_text_create(model, vocab, dense, &error);
        if (text == NULL) {
            fprintf(stderr, "text model FAIL: %s\n", error->message);
            return 1;
        }
        int frames = db_frame_count(db);
        printf("db: %d frames, query '%s'\n", frames, query);

        /* Warm the model once (first embed pays lazy init). */
        float embed[GTKLIP_EMBED_DIM];
        if (!mclip_text_embed(text, query, embed, &error)) {
            fprintf(stderr, "embed FAIL: %s\n", error->message);
            return 1;
        }

        for (int rep = 0; rep < 3; rep++) {
            double t0 = now_sec();
            GPtrArray *hits = search_by_embedding(embed, db, 48, &error);
            double t_search = now_sec() - t0;
            guint nhits = hits != NULL ? hits->len : 0;
            for (guint i = 0; i < nhits; i++) {
                search_hit_free(hits->pdata[i]);
            }
            if (hits != NULL) {
                g_ptr_array_free(hits, TRUE);
            }

            t0 = now_sec();
            GPtrArray *cand = ivf_candidates(db, embed);
            double t_ivf = now_sec() - t0;
            guint ncand = cand != NULL ? cand->len : 0;
            if (cand != NULL) {
                for (guint i = 0; i < cand->len; i++) {
                    gtklip_embedding_free(cand->pdata[i]);
                }
                g_ptr_array_free(cand, TRUE);
            }

            t0 = now_sec();
            GPtrArray *all = db_get_all_embeddings(db, &error);
            double t_load = now_sec() - t0;
            t0 = now_sec();
            for (guint i = 0; i < all->len; i++) {
                GtklipEmbedding *row = all->pdata[i];
                volatile float s = cosine_similarity(embed, row->embedding, GTKLIP_EMBED_DIM);
                (void)s;
            }
            double t_scan = now_sec() - t0;
            for (guint i = 0; i < all->len; i++) {
                gtklip_embedding_free(all->pdata[i]);
            }
            g_ptr_array_free(all, TRUE);

            printf("rep%d: search_by_embedding %.1f ms | ivf_candidates %u rows %.1f ms | exact load %.1f + scan %.1f ms\n",
                   rep, t_search * 1000, ncand, t_ivf * 1000, t_load * 1000, t_scan * 1000);
        }

        /* Text embed alone (mclip forward pass). */
        double t0 = now_sec();
        mclip_text_embed(text, query, embed, &error);
        printf("mclip_text_embed: %.1f ms\n", (now_sec() - t0) * 1000);

        mclip_text_free(text);
        db_close(db);
        return 0;
    }

    /* index */
    if (argc < 3) {
        usage();
        return 2;
    }
    g_autofree char *work = argc > 3 ? g_strdup(argv[3]) : g_dir_make_tmp("gtklip-bench-XXXXXX", NULL);
    g_autofree char *db_path = g_build_filename(work, "index.sqlite", NULL);
    g_autofree char *cache = g_build_filename(work, "cache", NULL);
    g_mkdir_with_parents(work, 0700);

    const char *exts[] = {".mp4", ".mkv", ".webm"};
    GPtrArray *videos = list_ext(argv[2], exts, 3);
    if (videos->len == 0) {
        fprintf(stderr, "no videos in %s\n", argv[2]);
        return 1;
    }
    g_autofree char *models = gtklip_models_dir();
    GtklipDb *db = db_init(db_path, &error);
    if (db == NULL) {
        fprintf(stderr, "db FAIL: %s\n", error->message);
        return 1;
    }
    ClipVision *vision = NULL;
    IndexRequest request = {
        .db = db,
        .vision = &vision,
        .models_dir = models,
        .cache_dir = cache,
    };
    double t0 = now_sec();
    gboolean ok = index_videos(&request, videos, &error);
    double dt = now_sec() - t0;
    if (!ok) {
        fprintf(stderr, "index FAIL: %s\n", error->message);
        return 1;
    }
    printf("index %u videos, %d frames_ok %d failed, %d frames in %.2fs\n", videos->len, request.videos_ok,
           request.videos_failed, request.frames_indexed, dt);
    clip_vision_free(vision);
    db_close(db);
    g_ptr_array_free(videos, TRUE);
    print_rss("index");
    return 0;
}
