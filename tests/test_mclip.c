#include "inference/mclip_text.h"
#include "paths.h"

#include <stdio.h>

static int expect_ids(MclipVocab *vocab, const char *text, const int64_t *want, int n_want) {
    int64_t ids[MCLIP_MAX_LEN];
    int64_t mask[MCLIP_MAX_LEN];
    GError *error = NULL;
    if (!mclip_vocab_encode(vocab, text, ids, mask, &error)) {
        fprintf(stderr, "FAIL encode '%s': %s\n", text, error->message);
        g_error_free(error);
        return 1;
    }
    for (int i = 0; i < n_want; i++) {
        if (ids[i] != want[i] || mask[i] != 1) {
            fprintf(stderr, "FAIL '%s' id[%d]=%lld mask=%lld want %lld\n", text, i, (long long)ids[i],
                    (long long)mask[i], (long long)want[i]);
            return 1;
        }
    }
    for (int i = n_want; i < MCLIP_MAX_LEN; i++) {
        if (ids[i] != 0 || mask[i] != 0) {
            fprintf(stderr, "FAIL '%s' pad[%d] id=%lld mask=%lld\n", text, i, (long long)ids[i], (long long)mask[i]);
            return 1;
        }
    }
    return 0;
}

int main(void) {
    g_autofree char *models = gtklip_models_dir();
    if (models == NULL) {
        fprintf(stderr, "SKIP models missing\n");
        return 77;
    }
    g_autofree char *vocab_path = g_build_filename(models, "mclip-vocab.txt", NULL);
    if (!g_file_test(vocab_path, G_FILE_TEST_EXISTS)) {
        fprintf(stderr, "SKIP %s missing\n", vocab_path);
        return 77;
    }

    GError *error = NULL;
    MclipVocab *vocab = mclip_vocab_load(vocab_path, &error);
    if (vocab == NULL) {
        fprintf(stderr, "FAIL vocab: %s\n", error->message);
        return 1;
    }

    const int64_t playa[] = {101, 85462, 102};
    const int64_t hola[] = {101, 110516, 10113, 102};
    const int64_t roja[] = {101, 10153, 50435, 87548, 102};
    const int64_t nino[] = {101, 50289, 102};
    const int64_t red[] = {101, 169, 37751, 10680, 29963, 102};
    int failed = 0;
    failed |= expect_ids(vocab, "playa", playa, 3);
    failed |= expect_ids(vocab, "hola", hola, 4);
    failed |= expect_ids(vocab, "una pantalla roja", roja, 5);
    failed |= expect_ids(vocab, "niño", nino, 3);
    failed |= expect_ids(vocab, "a solid red screen", red, 6);
    mclip_vocab_free(vocab);
    if (failed) {
        return 1;
    }
    printf("mclip tokens ok\n");
    return 0;
}
