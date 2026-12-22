#include "indexer/db.h"
#include "indexer/missing.h"
#include "paths.h"

#include <glib/gstdio.h>
#include <stdio.h>

static int fails = 0;

static void check(int cond, const char *message) {
    if (!cond) {
        fprintf(stderr, "FAIL %s\n", message);
        fails++;
    }
}

int main(void) {
    g_autofree char *dir = g_dir_make_tmp("gtklip-db-XXXXXX", NULL);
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

    float a[4] = {1.f, 0.f, 0.f, 0.5f};
    float b[4] = {0.f, 1.f, 0.f, -0.25f};
    check(db_insert_embedding(db, "/tmp/a.mp4", 1.5, a, 4, "/tmp/a.jpg", &error), "insert a");
    check(db_insert_embedding(db, "/tmp/b.mp4", 8.0, b, 4, "/tmp/b.jpg", &error), "insert b");
    check(db_frame_count(db) == 2, "count");
    check(db_meta_set(db, "folder", "/videos", &error), "meta set");
    g_autofree char *folder = db_meta_get(db, "folder");
    check(g_strcmp0(folder, "/videos") == 0, "meta get");

    GPtrArray *rows = db_get_all_embeddings(db, &error);
    check(rows != NULL && rows->len == 2, "get all");
    if (rows != NULL && rows->len == 2) {
        GtklipEmbedding *row = rows->pdata[0];
        check(g_strcmp0(row->file_path, "/tmp/a.mp4") == 0, "path");
        check(row->timestamp_seconds == 1.5, "timestamp");
        check(row->embedding_dim == 4, "dim");
        check(row->embedding[0] == 1.f && row->embedding[3] == 0.5f, "values");
        check(g_strcmp0(row->thumbnail_path, "/tmp/a.jpg") == 0, "thumb");
        for (guint i = 0; i < rows->len; i++) {
            gtklip_embedding_free(rows->pdata[i]);
        }
        g_ptr_array_free(rows, TRUE);
    }

    check(db_transcript_pending_count(db) == 2, "pending transcripts");
    check(db_insert_transcript(db, "/tmp/a.mp4", 1.5, 4.0, "una playa al atardecer", "/tmp/a.jpg", &error),
          "insert transcript");
    GPtrArray *said = db_search_transcripts(db, "playa", 10, &error);
    check(said != NULL && said->len == 1, "fts playa");
    if (said != NULL && said->len == 1) {
        GtklipTranscriptHit *hit = said->pdata[0];
        check(strstr(hit->text, "playa") != NULL, "fts text");
        check(hit->t0_seconds == 1.5, "fts t0");
    }
    if (said != NULL) {
        g_ptr_array_free(said, TRUE);
    }
    GPtrArray *miss = db_search_transcripts(db, "montaña", 10, &error);
    check(miss != NULL && miss->len == 0, "fts miss");
    if (miss != NULL) {
        g_ptr_array_free(miss, TRUE);
    }
    check(db_transcript_mark(db, "/tmp/a.mp4", "ok", &error), "mark a");
    check(db_transcript_is_done(db, "/tmp/a.mp4"), "done a");
    check(db_transcript_pending_count(db) == 1, "pending after mark");

    check(db_delete_file_frames(db, "/tmp/a.mp4", &error), "delete frames a");
    check(db_frame_count(db) == 1, "b frames remain");
    GPtrArray *still = db_search_transcripts(db, "playa", 10, &error);
    check(still != NULL && still->len == 1, "transcript survives vision delete");
    if (still != NULL) {
        g_ptr_array_free(still, TRUE);
    }
    check(db_delete_file_transcript(db, "/tmp/a.mp4", &error), "delete transcript a");
    check(!db_transcript_is_done(db, "/tmp/a.mp4"), "state cleared");
    GPtrArray *gone = db_search_transcripts(db, "playa", 10, &error);
    check(gone != NULL && gone->len == 0, "fts cleared");
    if (gone != NULL) {
        g_ptr_array_free(gone, TRUE);
    }
    check(db_frame_count(db) == 1, "b still indexed");

    check(db_file_remember(db, "/tmp/a.mp4", 12.5, 640, 360, "h264", NULL, 1000, 50, &error), "remember a");
    GtklipFileId id = {0};
    check(db_file_id(db, "/tmp/a.mp4", &id, &error) && id.present && id.fingerprinted, "file id");
    check(id.size_bytes == 1000 && id.mtime_seconds == 50, "video identity");
    check(db_frame_count_for(db, "/tmp/b.mp4") == 1, "frames for b");

    g_autofree char *live = g_build_filename(dir, "live.mp4", NULL);
    g_autofree char *dead = g_build_filename(dir, "dead.mp4", NULL);
    g_autofree char *cache = g_build_filename(dir, "cache", NULL);
    check(g_file_set_contents(live, "x", 1, NULL), "live file");
    g_autofree char *dead_frames = gtklip_frame_cache_dir(cache, dead);
    g_autofree char *live_frames = gtklip_frame_cache_dir(cache, live);
    check(g_mkdir_with_parents(dead_frames, 0700) == 0, "dead cache dir");
    check(g_mkdir_with_parents(live_frames, 0700) == 0, "live cache dir");
    g_autofree char *dead_jpeg = g_build_filename(dead_frames, "000001.jpg", NULL);
    g_autofree char *live_jpeg = g_build_filename(live_frames, "000001.jpg", NULL);
    check(g_file_set_contents(dead_jpeg, "j", 1, NULL), "dead jpeg");
    check(g_file_set_contents(live_jpeg, "j", 1, NULL), "live jpeg");
    check(db_insert_embedding(db, live, 1.0, a, 4, live_jpeg, &error), "insert live");
    check(db_insert_embedding(db, dead, 2.0, b, 4, dead_jpeg, &error), "insert dead");
    check(db_insert_transcript(db, dead, 0.0, 1.0, "frase huerfana del archivo", NULL, &error), "dead transcript");
    check(db_transcript_mark(db, dead, "ok", &error), "dead state");
    check(db_file_remember(db, dead, 1.0, 0, 0, NULL, NULL, 1, 1, &error), "dead file");
    GPtrArray *found = db_search_transcripts(db, "huerfana", 10, &error);
    check(found != NULL && found->len == 1, "dead transcript searchable");
    if (found != NULL) {
        g_ptr_array_free(found, TRUE);
    }
    check(index_drop_missing(db, cache, &error), "drop missing");
    check(db_frame_count_for(db, live) == 1, "live frame remains");
    check(db_frame_count_for(db, dead) == 0, "dead frames gone");
    check(!db_transcript_is_done(db, dead), "dead state gone");
    GtklipFileId dead_id = {0};
    check(db_file_id(db, dead, &dead_id, &error) && !dead_id.present, "dead file row gone");
    GPtrArray *orphan = db_search_transcripts(db, "huerfana", 10, &error);
    check(orphan != NULL && orphan->len == 0, "dead transcript gone");
    if (orphan != NULL) {
        g_ptr_array_free(orphan, TRUE);
    }
    check(!g_file_test(dead_frames, G_FILE_TEST_EXISTS), "dead cache gone");
    check(g_file_test(live_jpeg, G_FILE_TEST_IS_REGULAR), "live cache stays");
    check(index_drop_missing(db, cache, &error), "drop again");
    check(db_frame_count_for(db, live) == 1, "second drop keeps live");

    check(db_clear(db, &error), "clear");
    check(db_file_id(db, "/tmp/a.mp4", &id, &error) && !id.present, "file cleared");
    check(db_frame_count(db) == 0, "count after clear");
    check(db_transcript_pending_count(db) == 0, "pending after clear");
    db_close(db);
    g_unlink(path);
    g_rmdir(dir);
    if (error != NULL) {
        fprintf(stderr, "error: %s\n", error->message);
        g_error_free(error);
        return 1;
    }
    if (fails != 0) {
        return 1;
    }
    printf("db ok\n");
    return 0;
}
