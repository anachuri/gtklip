#define G_LOG_DOMAIN "gtklip"
#include "inference/ort_util.h"

#include <string.h>

struct OrtModel {
    const OrtApi *api;
    OrtEnv *env;
    OrtSession *session;
    OrtSessionOptions *options;
    OrtAllocator *allocator;
    OrtMemoryInfo *memory_info;
    char **input_names;
    size_t n_inputs;
    char **output_names;
    size_t n_outputs;
    int embed_output;
};

static gboolean ort_ok(const OrtApi *api, OrtStatus *status, GError **error) {
    if (status == NULL) {
        return TRUE;
    }
    g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "ONNX Runtime: %s", api->GetErrorMessage(status));
    api->ReleaseStatus(status);
    return FALSE;
}

static char *shape_string(const int64_t *dims, size_t n) {
    GString *s = g_string_new("[");
    for (size_t i = 0; i < n; i++) {
        if (i > 0) {
            g_string_append_c(s, ',');
        }
        g_string_append_printf(s, "%" G_GINT64_FORMAT, (gint64)dims[i]);
    }
    g_string_append_c(s, ']');
    return g_string_free(s, FALSE);
}

static gboolean output_meta(OrtModel *model, size_t index, ONNXTensorElementDataType *type, int64_t *dims,
                            size_t *n_dims, GError **error) {
    const OrtApi *api = model->api;
    OrtTypeInfo *info = NULL;
    if (!ort_ok(api, api->SessionGetOutputTypeInfo(model->session, index, &info), error)) {
        return FALSE;
    }
    const OrtTensorTypeAndShapeInfo *tensor = NULL;
    OrtStatus *status = api->CastTypeInfoToTensorInfo(info, &tensor);
    if (status != NULL || tensor == NULL) {
        if (status != NULL) {
            api->ReleaseStatus(status);
        }
        api->ReleaseTypeInfo(info);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "La salida %zu del modelo no es un tensor", index);
        return FALSE;
    }
    if (!ort_ok(api, api->GetTensorElementType(tensor, type), error)) {
        api->ReleaseTypeInfo(info);
        return FALSE;
    }
    if (!ort_ok(api, api->GetDimensionsCount(tensor, n_dims), error)) {
        api->ReleaseTypeInfo(info);
        return FALSE;
    }
    if (*n_dims > 4) {
        api->ReleaseTypeInfo(info);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "La salida %zu tiene rango %zu", index, *n_dims);
        return FALSE;
    }
    if (*n_dims > 0 && !ort_ok(api, api->GetDimensions(tensor, dims, *n_dims), error)) {
        api->ReleaseTypeInfo(info);
        return FALSE;
    }
    api->ReleaseTypeInfo(info);
    return TRUE;
}

static int find_embed_output(OrtModel *model, GError **error) {
    int by_name = -1;
    int by_shape = -1;
    for (size_t i = 0; i < model->n_outputs; i++) {
        g_autofree char *lower = g_ascii_strdown(model->output_names[i], -1);
        ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        int64_t dims[4] = {0};
        size_t n_dims = 0;
        if (!output_meta(model, i, &type, dims, &n_dims, error)) {
            return -1;
        }
        g_autofree char *shape = shape_string(dims, n_dims);
        g_debug("salida %s tipo=%d forma=%s", model->output_names[i], (int)type, shape);
        if (by_name < 0 && strstr(lower, "embed") != NULL) {
            by_name = (int)i;
        }
        if (by_shape < 0 && n_dims > 0 && n_dims <= 2 && dims[n_dims - 1] == GTKLIP_EMBED_DIM) {
            by_shape = (int)i;
        }
    }
    if (by_name >= 0) {
        return by_name;
    }
    if (by_shape >= 0) {
        return by_shape;
    }
    /* DistilBERT multilingual exports last_hidden_state, not a 512-d embedding.
     * Pooling and the projection to CLIP space happen in our code. */
    if (model->n_outputs > 0) {
        return 0;
    }
    GString *list = g_string_new(NULL);
    for (size_t i = 0; i < model->n_outputs; i++) {
        g_string_append_printf(list, "%s%s", i == 0 ? "" : ", ", model->output_names[i]);
    }
    g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME,
                "El modelo no expone un embedding de %d dimensiones (salidas: %s)", GTKLIP_EMBED_DIM, list->str);
    g_string_free(list, TRUE);
    return -1;
}

/* CreateSession takes char* paths on Linux but wchar_t* on Windows. */
static gboolean ort_create_session(OrtModel *model, const char *path, GError **error) {
#ifdef G_OS_WIN32
    g_autofree gunichar2 *wpath = g_utf8_to_utf16(path, -1, NULL, NULL, NULL);
    if (wpath == NULL) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "La ruta del modelo no es UTF-8 válida");
        return FALSE;
    }
    OrtStatus *status = model->api->CreateSession(model->env, (const wchar_t *)wpath, model->options, &model->session);
#else
    OrtStatus *status = model->api->CreateSession(model->env, path, model->options, &model->session);
#endif
    return ort_ok(model->api, status, error);
}

OrtModel *ort_model_load(const char *path, GError **error) {
    const OrtApiBase *base = OrtGetApiBase();
    if (base == NULL) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "OrtGetApiBase devolvió NULL");
        return NULL;
    }
    const OrtApi *api = base->GetApi(ORT_API_VERSION);
    if (api == NULL) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "Esta versión de ONNX Runtime no ofrece ORT_API_VERSION %u",
                    (unsigned)ORT_API_VERSION);
        return NULL;
    }

    OrtModel *model = g_new0(OrtModel, 1);
    model->api = api;
    model->embed_output = -1;

    if (!ort_ok(api, api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "gtklip", &model->env), error) ||
        !ort_ok(api, api->CreateSessionOptions(&model->options), error)) {
        ort_model_free(model);
        return NULL;
    }

    /* Batch-1 ViT-B/32 does not scale past ~4 intra-op threads on this
       hardware; extra threads only add sync overhead (measured: 4 threads
       ~0.029 s/frame vs 12 threads ~0.032 s/frame on a 12-thread CPU). */
    int threads = (int)g_get_num_processors();
    if (threads > 4) {
        threads = 4;
    }
    if (threads < 1) {
        threads = 1;
    }
    if (!ort_ok(api, api->SetIntraOpNumThreads(model->options, threads), error) ||
        !ort_ok(api, api->SetSessionGraphOptimizationLevel(model->options, ORT_ENABLE_EXTENDED), error) ||
        !ort_create_session(model, path, error) ||
        !ort_ok(api, api->GetAllocatorWithDefaultOptions(&model->allocator), error) ||
        !ort_ok(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &model->memory_info), error)) {
        ort_model_free(model);
        return NULL;
    }

    if (!ort_ok(api, api->SessionGetInputCount(model->session, &model->n_inputs), error) ||
        !ort_ok(api, api->SessionGetOutputCount(model->session, &model->n_outputs), error)) {
        ort_model_free(model);
        return NULL;
    }
    model->input_names = g_new0(char *, model->n_inputs);
    model->output_names = g_new0(char *, model->n_outputs);
    for (size_t i = 0; i < model->n_inputs; i++) {
        if (!ort_ok(api, api->SessionGetInputName(model->session, i, model->allocator, &model->input_names[i]),
                    error)) {
            ort_model_free(model);
            return NULL;
        }
        g_debug("entrada %s", model->input_names[i]);
    }
    for (size_t i = 0; i < model->n_outputs; i++) {
        if (!ort_ok(api, api->SessionGetOutputName(model->session, i, model->allocator, &model->output_names[i]),
                    error)) {
            ort_model_free(model);
            return NULL;
        }
    }

    model->embed_output = find_embed_output(model, error);
    if (model->embed_output < 0) {
        ort_model_free(model);
        return NULL;
    }
    g_message("Modelo %s, embedding = %s", path, model->output_names[model->embed_output]);
    return model;
}

void ort_model_free(OrtModel *model) {
    if (model == NULL) {
        return;
    }
    const OrtApi *api = model->api;
    if (api != NULL) {
        if (model->input_names != NULL) {
            for (size_t i = 0; i < model->n_inputs; i++) {
                if (model->input_names[i] != NULL && model->allocator != NULL) {
                    OrtStatus *status = api->AllocatorFree(model->allocator, model->input_names[i]);
                    if (status != NULL) {
                        api->ReleaseStatus(status);
                    }
                }
            }
        }
        if (model->output_names != NULL) {
            for (size_t i = 0; i < model->n_outputs; i++) {
                if (model->output_names[i] != NULL && model->allocator != NULL) {
                    OrtStatus *status = api->AllocatorFree(model->allocator, model->output_names[i]);
                    if (status != NULL) {
                        api->ReleaseStatus(status);
                    }
                }
            }
        }
        if (model->memory_info != NULL) {
            api->ReleaseMemoryInfo(model->memory_info);
        }
        if (model->session != NULL) {
            api->ReleaseSession(model->session);
        }
        if (model->options != NULL) {
            api->ReleaseSessionOptions(model->options);
        }
        if (model->env != NULL) {
            api->ReleaseEnv(model->env);
        }
    }
    g_free(model->input_names);
    g_free(model->output_names);
    g_free(model);
}

size_t ort_model_input_count(const OrtModel *model) {
    return model->n_inputs;
}

const char *ort_model_input_name(const OrtModel *model, size_t index) {
    return model->input_names[index];
}

gboolean ort_model_has_input(const OrtModel *model, const char *name) {
    for (size_t i = 0; i < model->n_inputs; i++) {
        if (g_strcmp0(model->input_names[i], name) == 0) {
            return TRUE;
        }
    }
    return FALSE;
}

gboolean ort_model_input_shape(const OrtModel *model, const char *name, int64_t dims[4], size_t *rank, GError **error) {
    const OrtApi *api = model->api;
    size_t index = model->n_inputs;
    for (size_t i = 0; i < model->n_inputs; i++) {
        if (g_strcmp0(model->input_names[i], name) == 0) {
            index = i;
            break;
        }
    }
    if (index == model->n_inputs) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "El modelo no tiene la entrada '%s'", name);
        return FALSE;
    }

    OrtTypeInfo *type_info = NULL;
    if (!ort_ok(api, api->SessionGetInputTypeInfo(model->session, index, &type_info), error)) {
        return FALSE;
    }
    const OrtTensorTypeAndShapeInfo *info = NULL;
    if (!ort_ok(api, api->CastTypeInfoToTensorInfo(type_info, &info), error)) {
        api->ReleaseTypeInfo(type_info);
        return FALSE;
    }
    size_t n_dims = 0;
    gboolean ok = ort_ok(api, api->GetDimensionsCount(info, &n_dims), error);
    if (ok && n_dims > 4) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "La entrada '%s' tiene rango %zu", name, n_dims);
        ok = FALSE;
    }
    if (ok && n_dims > 0) {
        ok = ort_ok(api, api->GetDimensions(info, dims, n_dims), error);
    }
    api->ReleaseTypeInfo(type_info);
    if (!ok) {
        return FALSE;
    }
    *rank = n_dims;
    return TRUE;
}

static const OrtFeed *find_feed(const OrtFeed *feeds, size_t n_feeds, const char *name) {
    for (size_t i = 0; i < n_feeds; i++) {
        if (g_strcmp0(feeds[i].name, name) == 0) {
            return &feeds[i];
        }
    }
    return NULL;
}

static gboolean run_primary(OrtModel *model, const OrtFeed *feeds, size_t n_feeds, float **out_data, int64_t *count_out,
                            int64_t dims_out[4], size_t *rank_out, GError **error) {
    const OrtApi *api = model->api;
    OrtValue **inputs = g_new0(OrtValue *, model->n_inputs);
    const char **names = g_new0(const char *, model->n_inputs);
    gboolean ok = FALSE;
    OrtValue *output = NULL;

    for (size_t i = 0; i < model->n_inputs; i++) {
        const OrtFeed *feed = find_feed(feeds, n_feeds, model->input_names[i]);
        if (feed == NULL && model->n_inputs == 1 && n_feeds == 1) {
            feed = &feeds[0];
        }
        if (feed == NULL) {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "Falta el tensor de entrada '%s'", model->input_names[i]);
            goto done;
        }
        names[i] = model->input_names[i];
        if (!ort_ok(api,
                    api->CreateTensorWithDataAsOrtValue(model->memory_info, feed->data, feed->nbytes, feed->shape,
                                                        feed->rank, feed->type, &inputs[i]),
                    error)) {
            goto done;
        }
    }

    const char *out_name = model->output_names[model->embed_output];
    if (!ort_ok(api, api->Run(model->session, NULL, names, (const OrtValue *const *)inputs, model->n_inputs,
                              &out_name, 1, &output),
                error)) {
        goto done;
    }

    OrtTensorTypeAndShapeInfo *info = NULL;
    if (!ort_ok(api, api->GetTensorTypeAndShape(output, &info), error)) {
        goto done;
    }
    size_t n_dims = 0;
    ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    int64_t dims[4] = {0};
    gboolean meta_ok = ort_ok(api, api->GetDimensionsCount(info, &n_dims), error) &&
                       ort_ok(api, api->GetTensorElementType(info, &type), error);
    if (meta_ok && n_dims > 4) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "El embedding tiene rango %zu", n_dims);
        meta_ok = FALSE;
    }
    if (meta_ok && n_dims > 0) {
        meta_ok = ort_ok(api, api->GetDimensions(info, dims, n_dims), error);
    }
    api->ReleaseTensorTypeAndShapeInfo(info);
    if (!meta_ok) {
        goto done;
    }
    if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "El embedding no es float32 (tipo ONNX %d)", (int)type);
        goto done;
    }
    for (size_t i = 0; i < 4; i++) {
        dims_out[i] = 0;
    }
    int64_t count = 1;
    for (size_t i = 0; i < n_dims; i++) {
        if (dims[i] <= 0 || count > INT64_MAX / dims[i]) {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "Dimensión de salida inválida");
            goto done;
        }
        count *= dims[i];
        dims_out[i] = dims[i];
    }
    if ((uint64_t)count > G_MAXSIZE / sizeof(float)) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "El embedding no entra en memoria");
        goto done;
    }
    float *data = NULL;
    if (!ort_ok(api, api->GetTensorMutableData(output, (void **)&data), error)) {
        goto done;
    }
    *out_data = g_memdup2(data, (gsize)count * sizeof(float));
    *count_out = count;
    *rank_out = n_dims;
    ok = TRUE;

done:
    if (output != NULL) {
        api->ReleaseValue(output);
    }
    for (size_t i = 0; i < model->n_inputs; i++) {
        if (inputs[i] != NULL) {
            api->ReleaseValue(inputs[i]);
        }
    }
    g_free(inputs);
    g_free(names);
    return ok;
}

gboolean ort_model_run_primary(OrtModel *model, const OrtFeed *feeds, size_t n_feeds, float **out_data,
                               int64_t dims[4], size_t *rank, GError **error) {
    int64_t count = 0;
    return run_primary(model, feeds, n_feeds, out_data, &count, dims, rank, error);
}

gboolean ort_model_embed(OrtModel *model, const OrtFeed *feeds, size_t n_feeds, float *out_embed, GError **error) {
    float *data = NULL;
    int64_t dims[4] = {0};
    size_t rank = 0;
    int64_t count = 0;
    if (!run_primary(model, feeds, n_feeds, &data, &count, dims, &rank, error)) {
        return FALSE;
    }
    if (count != GTKLIP_EMBED_DIM) {
        g_autofree char *shape = shape_string(dims, rank);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "Se esperaban %d floats y la salida tiene forma %s", GTKLIP_EMBED_DIM,
                    shape);
        g_free(data);
        return FALSE;
    }
    memcpy(out_embed, data, sizeof(float) * GTKLIP_EMBED_DIM);
    g_free(data);
    gtklip_l2_normalize(out_embed, GTKLIP_EMBED_DIM);
    return TRUE;
}
