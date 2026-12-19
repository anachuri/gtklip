#include "indexer/db.h"
#include "indexer/pipeline.h"
#include "inference/mclip_text.h"
#include "paths.h"
#include "search/search.h"

#include <stdio.h>
#include <string.h>

static gboolean make_color_video(const char *path, const char *color, GError **error) {
    g_autofree char *spec = g_strdup_printf("color=c=%s:s=320x240:d=4:r=8", color);
    char *argv[] = {"ffmpeg", "-nostdin", "-y",       "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                    "-i",     spec,        "-pix_fmt", "yuv420p",      (char *)path, NULL};
    int status = 0;
    if (!g_spawn_sync(NULL, argv, NULL, G_SPAWN_SEARCH_PATH | G_SPAWN_STDOUT_TO_DEV_NULL, NULL, NULL, NULL, NULL,
                      &status, error)) {
        return FALSE;
    }
    return g_spawn_check_wait_status(status, error);
}

static float best_score(GPtrArray *hits, const char *fragment) {
    float best = -2.f;
    for (guint i = 0; i < hits->len; i++) {
        SearchHit *hit = hits->pdata[i];
        if (strstr(hit->video_path, fragment) != NULL && hit->score > best) {
            best = hit->score;
        }
    }
    return best;
}

static void free_hits(GPtrArray *hits) {
    if (hits == NULL) {
        return;
    }
    for (guint i = 0; i < hits->len; i++) {
        search_hit_free(hits->pdata[i]);
    }
    g_ptr_array_free(hits, TRUE);
}

int main(void) {
    g_autofree char *models = gtclip_models_dir();
    if (models == NULL || g_find_program_in_path("ffmpeg") == NULL) {
        fprintf(stderr, "SKIP models or ffmpeg missing\n");
        return 77;
    }

    g_autofree char *dir = g_dir_make_tmp("gtclip-sem-XXXXXX", NULL);
    g_autofree char *red = g_build_filename(dir, "red.mp4", NULL);
    g_autofree char *blue = g_build_filename(dir, "blue.mp4", NULL);
    g_autofree char *db_path = g_build_filename(dir, "index.sqlite", NULL);
    g_autofree char *cache = g_build_filename(dir, "cache", NULL);
    GError *error = NULL;
    if (!make_color_video(red, "red", &error) || !make_color_video(blue, "blue", &error)) {
        fprintf(stderr, "FAIL video: %s\n", error != NULL ? error->message : "ffmpeg");
        return 1;
    }

    GtclipDb *db = db_init(db_path, &error);
    if (db == NULL) {
        fprintf(stderr, "FAIL db: %s\n", error->message);
        return 1;
    }
    ClipVision *vision = NULL;
    IndexRequest request = {
        .db = db,
        .vision = &vision,
        .models_dir = models,
        .folder = dir,
        .cache_dir = cache,
    };
    if (!index_folder(&request, &error)) {
        fprintf(stderr, "FAIL index: %s\n", error->message);
        return 1;
    }
    printf("indexed videos=%d frames=%d\n", request.videos_ok, request.frames_indexed);
    clip_vision_free(vision);

    g_autofree char *text_model = g_build_filename(models, "mclip-text.onnx", NULL);
    g_autofree char *vocab = g_build_filename(models, "mclip-vocab.txt", NULL);
    g_autofree char *dense = g_build_filename(models, "mclip-dense.bin", NULL);
    if (!g_file_test(text_model, G_FILE_TEST_EXISTS) || !g_file_test(dense, G_FILE_TEST_EXISTS)) {
        fprintf(stderr, "SKIP multilingual text model missing\n");
        db_close(db);
        return 77;
    }
    MclipText *text = mclip_text_create(text_model, vocab, dense, &error);
    if (text == NULL) {
        fprintf(stderr, "FAIL text model: %s\n", error->message);
        return 1;
    }

    const char *queries[] = {"a solid red screen", "a solid blue screen", "una pantalla completamente roja",
                             "una pantalla completamente azul"};
    const char *winners[] = {"red.mp4", "blue.mp4", "red.mp4", "blue.mp4"};
    const char *losers[] = {"blue.mp4", "red.mp4", "blue.mp4", "red.mp4"};
    for (int q = 0; q < 4; q++) {
        GPtrArray *hits = search_query(text, db, queries[q], 10, &error);
        if (hits == NULL) {
            fprintf(stderr, "FAIL search: %s\n", error->message);
            return 1;
        }
        float win = best_score(hits, winners[q]);
        float lose = best_score(hits, losers[q]);
        printf("query '%s' %s=%.4f %s=%.4f\n", queries[q], winners[q], win, losers[q], lose);
        if (!(win > lose)) {
            fprintf(stderr, "FAIL ranking for '%s'\n", queries[q]);
            free_hits(hits);
            return 1;
        }
        free_hits(hits);
    }

    mclip_text_free(text);
    db_close(db);
    printf("semantic ok\n");
    return 0;
}
