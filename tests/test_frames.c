#include "indexer/frame_extractor.h"

#include <stdio.h>

static gboolean make_video(const char *path, GError **error) {
    char *argv[] = {"ffmpeg", "-nostdin", "-y",        "-hide_banner", "-loglevel", "error", "-f",
                    "lavfi",  "-i",        "color=c=red:s=160x120:d=3:r=8", "-pix_fmt", "yuv420p", (char *)path, NULL};
    int status = 0;
    if (!g_spawn_sync(NULL, argv, NULL, G_SPAWN_SEARCH_PATH | G_SPAWN_STDOUT_TO_DEV_NULL, NULL, NULL, NULL, NULL,
                      &status, error)) {
        return FALSE;
    }
    return g_spawn_check_wait_status(status, error);
}

int main(void) {
    if (g_find_program_in_path("ffmpeg") == NULL) {
        fprintf(stderr, "SKIP ffmpeg missing\n");
        return 77;
    }
    g_autofree char *dir = g_dir_make_tmp("gtklip-frames-XXXXXX", NULL);
    g_autofree char *video = g_build_filename(dir, "clip.mp4", NULL);
    g_autofree char *frames = g_build_filename(dir, "frames", NULL);
    GError *error = NULL;
    if (!make_video(video, &error)) {
        fprintf(stderr, "FAIL video: %s\n", error->message);
        return 1;
    }
    GPtrArray *out = NULL;
    if (!frame_extractor_extract(video, frames, 2.0, &out, &error)) {
        fprintf(stderr, "FAIL extract: %s\n", error->message);
        return 1;
    }
    if (out->len < 1) {
        fprintf(stderr, "FAIL no frames\n");
        return 1;
    }
    GtklipFrame *first = out->pdata[0];
    if (first->timestamp_seconds != 0.0 || !g_file_test(first->image_path, G_FILE_TEST_IS_REGULAR)) {
        fprintf(stderr, "FAIL first frame\n");
        return 1;
    }
    printf("frames ok (%u)\n", out->len);
    g_ptr_array_free(out, TRUE);
    return 0;
}
