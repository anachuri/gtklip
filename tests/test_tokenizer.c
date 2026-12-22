#include "inference/clip_text.h"
#include "paths.h"

#include <stdio.h>
#include <string.h>

static int expect_ids(ClipTokenizer *tokenizer, const char *text, const int64_t *want, int n_want) {
    int64_t ids[GTKLIP_CONTEXT_LENGTH];
    int64_t mask[GTKLIP_CONTEXT_LENGTH];
    GError *error = NULL;
    if (!clip_tokenizer_encode(tokenizer, text, ids, mask, &error)) {
        fprintf(stderr, "FAIL encode '%s': %s\n", text, error->message);
        g_error_free(error);
        return 1;
    }
    for (int i = 0; i < n_want; i++) {
        if (ids[i] != want[i]) {
            fprintf(stderr, "FAIL '%s' id[%d]=%lld want %lld\n", text, i, (long long)ids[i], (long long)want[i]);
            return 1;
        }
    }
    for (int i = n_want; i < GTKLIP_CONTEXT_LENGTH; i++) {
        if (ids[i] != 0) {
            fprintf(stderr, "FAIL '%s' padding id[%d]=%lld\n", text, i, (long long)ids[i]);
            return 1;
        }
        if (mask[i] != 0) {
            fprintf(stderr, "FAIL '%s' mask[%d]=%lld\n", text, i, (long long)mask[i]);
            return 1;
        }
    }
    if (mask[0] != 1 || mask[n_want - 1] != 1) {
        fprintf(stderr, "FAIL '%s' attention mask\n", text);
        return 1;
    }
    return 0;
}

int main(void) {
    g_autofree char *models = gtklip_models_dir();
    if (models == NULL) {
        fprintf(stderr, "SKIP models not downloaded\n");
        return 77;
    }
    g_autofree char *vocab = g_build_filename(models, "vocab.json", NULL);
    g_autofree char *merges = g_build_filename(models, "merges.txt", NULL);
    GError *error = NULL;
    ClipTokenizer *tokenizer = clip_tokenizer_create(vocab, merges, &error);
    if (tokenizer == NULL) {
        fprintf(stderr, "FAIL tokenizer: %s\n", error->message);
        return 1;
    }

    const int64_t hello[] = {49406, 3306, 49407};
    const int64_t cat[] = {49406, 320, 1125, 539, 320, 2368, 49407};
    int rc = 0;
    rc |= expect_ids(tokenizer, "a", (int64_t[]){49406, 320, 49407}, 3);
    rc |= expect_ids(tokenizer, "A", (int64_t[]){49406, 320, 49407}, 3);
    rc |= expect_ids(tokenizer, "hello", hello, 3);
    rc |= expect_ids(tokenizer, "a photo of a cat", cat, 7);
    rc |= expect_ids(tokenizer, "", (int64_t[]){49406, 49407}, 2);
    rc |= expect_ids(tokenizer, "   ", (int64_t[]){49406, 49407}, 2);
    rc |= expect_ids(tokenizer, "Hello, world!", (int64_t[]){49406, 3306, 267, 1002, 256, 49407}, 6);
    rc |= expect_ids(tokenizer, "cat.", (int64_t[]){49406, 2368, 269, 49407}, 4);
    rc |= expect_ids(tokenizer, "a photo of a dog", (int64_t[]){49406, 320, 1125, 539, 320, 1929, 49407}, 7);

    int64_t ids[GTKLIP_CONTEXT_LENGTH];
    int64_t mask[GTKLIP_CONTEXT_LENGTH];
    GError *encode_error = NULL;
    if (!clip_tokenizer_encode(tokenizer, "\xff", ids, mask, &encode_error)) {
        g_clear_error(&encode_error);
    } else {
        fprintf(stderr, "FAIL invalid utf-8 was accepted\n");
        rc = 1;
    }

    GString *long_text = g_string_new(NULL);
    for (int i = 0; i < 80; i++) {
        g_string_append(long_text, "photo ");
    }
    if (!clip_tokenizer_encode(tokenizer, long_text->str, ids, mask, &encode_error)) {
        fprintf(stderr, "FAIL long text: %s\n", encode_error->message);
        g_error_free(encode_error);
        rc = 1;
    } else if (ids[0] != 49406 || ids[GTKLIP_CONTEXT_LENGTH - 1] != 49407) {
        fprintf(stderr, "FAIL long text was not truncated to %d tokens (%lld .. %lld)\n", GTKLIP_CONTEXT_LENGTH,
                (long long)ids[0], (long long)ids[GTKLIP_CONTEXT_LENGTH - 1]);
        rc = 1;
    }
    g_string_free(long_text, TRUE);

    if (g_getenv("GTKLIP_DUMP_IDS") != NULL) {
        const char *extra[] = {"Hello, world!", "cat.", "a photo of a dog"};
        for (guint i = 0; i < G_N_ELEMENTS(extra); i++) {
            if (!clip_tokenizer_encode(tokenizer, extra[i], ids, mask, &encode_error)) {
                fprintf(stderr, "dump fail %s\n", encode_error->message);
                continue;
            }
            fprintf(stderr, "DUMP %s:", extra[i]);
            for (int j = 0; j < GTKLIP_CONTEXT_LENGTH && mask[j]; j++) {
                fprintf(stderr, " %lld", (long long)ids[j]);
            }
            fprintf(stderr, "\n");
        }
    }
    clip_tokenizer_free(tokenizer);
    if (rc == 0) {
        printf("tokenizer ok\n");
    }
    return rc;
}
