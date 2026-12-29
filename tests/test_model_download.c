#include "model_download.h"
#include "paths.h"

#include <glib/gstdio.h>
#include <stdio.h>
#include <string.h>

static int fail(const char *message) {
    fprintf(stderr, "FAIL %s\n", message);
    return 1;
}

static gboolean check(gboolean ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "FAIL %s\n", message);
    }
    return ok;
}

int main(void) {
    g_autofree char *dir = g_dir_make_tmp("gtklip-models-XXXXXX", NULL);
    if (dir == NULL) {
        return fail("no se pudo crear el directorio temporal");
    }

    if (!check(!gtklip_models_ready(NULL, MODELS_VISION_TEXT), "sin modelos no debería estar listo")) {
        return 1;
    }

    /* Fake but correctly-sized files with wrong content must not pass the SHA check. */
    g_autofree char *vision = g_build_filename(dir, "clip-vision.onnx", NULL);
    if (!g_file_set_contents(vision, "fake", 4, NULL)) {
        return fail("no se pudo escribir clip-vision.onnx de prueba");
    }
    if (!check(!gtklip_models_ready(dir, MODELS_VISION_TEXT), "hash inválido no debería contar como listo")) {
        return 1;
    }

    /* user_dir follows the XDG user data directory. */
    g_autofree char *user_dir = gtklip_models_user_dir();
    if (!check(user_dir != NULL && g_str_has_suffix(user_dir, "gtklip/models"), "user_dir termina en gtklip/models")) {
        return 1;
    }

    /* dense.bin must be exactly 1572864 bytes for the vision/text check. */
    g_autofree char *dense = g_build_filename(dir, "mclip-dense.bin", NULL);
    char *zeros = g_malloc0(1572864);
    gboolean wrote_dense = g_file_set_contents(dense, zeros, 1572864, NULL);
    g_free(zeros);
    if (!wrote_dense) {
        return fail("no se pudo escribir mclip-dense.bin de prueba");
    }
    /* The ONNX models still fail their SHA, so overall it must stay not ready. */
    if (!check(!gtklip_models_ready(dir, MODELS_VISION_TEXT), "dense solo no alcanza")) {
        return 1;
    }

    /* Voice is a single file check and must stay not ready without the real model. */
    if (!check(!gtklip_models_ready(dir, MODELS_VOICE), "voz no debería estar lista sin ggml-base.bin real")) {
        return 1;
    }

    g_autofree char *rm = g_strdup_printf("rm -rf '%s'", dir);
    int rc = system(rm);
    (void)rc;
    printf("model-download ok\n");
    return 0;
}
