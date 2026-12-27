#define G_LOG_DOMAIN "gtklip"
#include "inference/clip_vision.h"

#include "inference/ort_util.h"

#include <gdk-pixbuf/gdk-pixbuf.h>
#include <string.h>

/* CLIP ViT-B/32 normalization (preprocessor_config.json of the Xenova export). */
static const float k_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
static const float k_std[3] = {0.26862954f, 0.26130258f, 0.27577711f};

struct ClipVision {
    OrtModel *model;
};

ClipVision *clip_vision_create(const char *model_path, GError **error) {
    ClipVision *vision = g_new0(ClipVision, 1);
    vision->model = ort_model_load(model_path, error);
    if (vision->model == NULL) {
        g_free(vision);
        return NULL;
    }
    return vision;
}

void clip_vision_free(ClipVision *vision) {
    if (vision == NULL) {
        return;
    }
    ort_model_free(vision->model);
    g_free(vision);
}

#define CLIP_PIXELS (3 * 224 * 224)

static gboolean preprocess_pixbuf(GdkPixbuf *pixbuf, float *out, GError **error) {
    if (gdk_pixbuf_get_colorspace(pixbuf) != GDK_COLORSPACE_RGB || gdk_pixbuf_get_bits_per_sample(pixbuf) != 8) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_IMAGE_READ, "La imagen no es RGB de 8 bits");
        return FALSE;
    }
    int channels = gdk_pixbuf_get_n_channels(pixbuf);
    if (channels != 3 && channels != 4) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_IMAGE_READ, "La imagen tiene %d canales", channels);
        return FALSE;
    }
    if (gdk_pixbuf_get_width(pixbuf) != 224 || gdk_pixbuf_get_height(pixbuf) != 224) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_IMAGE_READ, "Se esperaba una imagen de 224x224");
        return FALSE;
    }

    int stride = gdk_pixbuf_get_rowstride(pixbuf);
    const guint8 *pixels = gdk_pixbuf_read_pixels(pixbuf);
    const int hw = 224 * 224;
    for (int y = 0; y < 224; y++) {
        const guint8 *row = pixels + y * stride;
        for (int x = 0; x < 224; x++) {
            const guint8 *px = row + x * channels;
            for (int c = 0; c < 3; c++) {
                float value = (float)px[c] / 255.0f;
                out[c * hw + y * 224 + x] = (value - k_mean[c]) / k_std[c];
            }
        }
    }
    return TRUE;
}

/* Same cover and center crop ffmpeg uses when it writes a frame. */
static GdkPixbuf *cover_square(GdkPixbuf *src, GError **error) {
    int sw = gdk_pixbuf_get_width(src);
    int sh = gdk_pixbuf_get_height(src);
    if (sw == 224 && sh == 224) {
        return g_object_ref(src);
    }
    if (sw <= 0 || sh <= 0) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_IMAGE_READ, "La imagen no tiene tamaño");
        return NULL;
    }
    double scale = MAX((double)224 / (double)sw, (double)224 / (double)sh);
    int nw = MAX(224, (int)((double)sw * scale + 0.999));
    int nh = MAX(224, (int)((double)sh * scale + 0.999));
    GdkPixbuf *scaled = gdk_pixbuf_scale_simple(src, nw, nh, GDK_INTERP_BILINEAR);
    if (scaled == NULL) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_IMAGE_READ, "No se pudo escalar la imagen a 224x224");
        return NULL;
    }
    int x = MAX(0, (gdk_pixbuf_get_width(scaled) - 224) / 2);
    int y = MAX(0, (gdk_pixbuf_get_height(scaled) - 224) / 2);
    GdkPixbuf *crop = gdk_pixbuf_new(GDK_COLORSPACE_RGB, gdk_pixbuf_get_has_alpha(scaled), 8, 224, 224);
    if (crop == NULL) {
        g_object_unref(scaled);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_IMAGE_READ, "No se pudo recortar la imagen a 224x224");
        return NULL;
    }
    gdk_pixbuf_fill(crop, 0x000000ff);
    int cw = MIN(224, gdk_pixbuf_get_width(scaled) - x);
    int ch = MIN(224, gdk_pixbuf_get_height(scaled) - y);
    if (cw > 0 && ch > 0) {
        gdk_pixbuf_copy_area(scaled, x, y, cw, ch, crop, 0, 0);
    }
    g_object_unref(scaled);
    return crop;
}

/* Loads, cover-crops and normalizes one image into out (CLIP_PIXELS floats). */
static gboolean load_preprocessed(const char *image_path, float *out, GError **error) {
    GError *load_error = NULL;
    GdkPixbuf *pixbuf = gdk_pixbuf_new_from_file(image_path, &load_error);
    if (pixbuf == NULL) {
        g_propagate_error(error, load_error);
        return FALSE;
    }
    GdkPixbuf *square = cover_square(pixbuf, error);
    g_object_unref(pixbuf);
    if (square == NULL) {
        return FALSE;
    }
    gboolean ok = preprocess_pixbuf(square, out, error);
    g_object_unref(square);
    return ok;
}

gboolean clip_vision_embed_file(ClipVision *vision, const char *image_path, float *out_embed, GError **error) {
    float *input = g_new(float, CLIP_PIXELS);
    if (!load_preprocessed(image_path, input, error)) {
        g_free(input);
        return FALSE;
    }

    OrtFeed feed = {
        .name = "pixel_values",
        .data = input,
        .nbytes = sizeof(float) * CLIP_PIXELS,
        .shape = {1, 3, 224, 224},
        .rank = 4,
        .type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    };
    gboolean ok = ort_model_embed(vision->model, &feed, 1, out_embed, error);
    g_free(input);
    return ok;
}

gboolean clip_vision_embed_files(ClipVision *vision, const char **image_paths, int n, float *out_embed,
                                 GError **error) {
    if (n <= 0) {
        return TRUE;
    }
    float *input = g_new(float, (size_t)n * CLIP_PIXELS);
    for (int i = 0; i < n; i++) {
        if (!load_preprocessed(image_paths[i], input + (size_t)i * CLIP_PIXELS, error)) {
            g_free(input);
            return FALSE;
        }
    }

    OrtFeed feed = {
        .name = "pixel_values",
        .data = input,
        .nbytes = sizeof(float) * (size_t)n * CLIP_PIXELS,
        .shape = {n, 3, 224, 224},
        .rank = 4,
        .type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    };
    float *data = NULL;
    int64_t dims[4] = {0};
    size_t rank = 0;
    gboolean ok = ort_model_run_primary(vision->model, &feed, 1, &data, dims, &rank, error);
    g_free(input);
    if (!ok) {
        return FALSE;
    }

    /* The projection output is (n, 512) for a dynamic batch axis. */
    int64_t count = 1;
    for (size_t i = 0; i < rank && i < 4; i++) {
        count *= dims[i];
    }
    if (count != (int64_t)n * GTKLIP_EMBED_DIM || rank < 1 || dims[rank - 1] != GTKLIP_EMBED_DIM) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME,
                    "La salida por lote no tiene la forma esperada (%" G_GINT64_FORMAT " floats)", count);
        g_free(data);
        return FALSE;
    }
    for (int i = 0; i < n; i++) {
        memcpy(out_embed + (size_t)i * GTKLIP_EMBED_DIM, data + (size_t)i * GTKLIP_EMBED_DIM,
               sizeof(float) * GTKLIP_EMBED_DIM);
        gtklip_l2_normalize(out_embed + (size_t)i * GTKLIP_EMBED_DIM, GTKLIP_EMBED_DIM);
    }
    g_free(data);
    return TRUE;
}
