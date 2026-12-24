#define G_LOG_DOMAIN "gtklip"
#include "inference/mclip_text.h"

#include "inference/ort_util.h"

#define MCLIP_DENSE_FLOATS ((size_t)GTKLIP_EMBED_DIM * (size_t)MCLIP_HIDDEN)

struct MclipVocab {
    GHashTable *tokens;
    int64_t cls;
    int64_t sep;
    int64_t unk;
    int64_t pad;
};

struct MclipText {
    OrtModel *model;
    MclipVocab *vocab;
    float *dense;
    int feed_len;
};

static gboolean is_control(gunichar cp) {
    if (cp == '\t' || cp == '\n' || cp == '\r') {
        return FALSE;
    }
    switch (g_unichar_type(cp)) {
    case G_UNICODE_CONTROL:
    case G_UNICODE_FORMAT:
    case G_UNICODE_SURROGATE:
    case G_UNICODE_PRIVATE_USE:
    case G_UNICODE_UNASSIGNED:
        return TRUE;
    default:
        return FALSE;
    }
}

static gboolean is_whitespace(gunichar cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') {
        return TRUE;
    }
    return g_unichar_type(cp) == G_UNICODE_SPACE_SEPARATOR;
}

static gboolean is_punctuation(gunichar cp) {
    if ((cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126)) {
        return TRUE;
    }
    switch (g_unichar_type(cp)) {
    case G_UNICODE_CONNECT_PUNCTUATION:
    case G_UNICODE_DASH_PUNCTUATION:
    case G_UNICODE_OPEN_PUNCTUATION:
    case G_UNICODE_CLOSE_PUNCTUATION:
    case G_UNICODE_INITIAL_PUNCTUATION:
    case G_UNICODE_FINAL_PUNCTUATION:
    case G_UNICODE_OTHER_PUNCTUATION:
        return TRUE;
    default:
        return FALSE;
    }
}

/* Same ranges as BERT's _is_chinese_char. */
static gboolean is_cjk(gunichar cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x20000 && cp <= 0x2A6DF) ||
           (cp >= 0x2A700 && cp <= 0x2B73F) || (cp >= 0x2B740 && cp <= 0x2B81F) || (cp >= 0x2B820 && cp <= 0x2CEAF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F);
}

static gboolean lookup_id(MclipVocab *vocab, const char *token, int64_t *id) {
    gpointer found = g_hash_table_lookup(vocab->tokens, token);
    if (found == NULL) {
        return FALSE;
    }
    *id = (int64_t)GPOINTER_TO_INT(found) - 1;
    return TRUE;
}

static gboolean require_special(MclipVocab *vocab, const char *token, int64_t *id, GError **error) {
    if (!lookup_id(vocab, token, id)) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "El vocabulario no tiene el token %s", token);
        return FALSE;
    }
    return TRUE;
}

MclipVocab *mclip_vocab_load(const char *vocab_path, GError **error) {
    char *contents = NULL;
    gsize length = 0;
    if (!g_file_get_contents(vocab_path, &contents, &length, error)) {
        return NULL;
    }
    MclipVocab *vocab = g_new0(MclipVocab, 1);
    vocab->tokens = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);

    gchar **lines = g_strsplit(contents, "\n", -1);
    g_free(contents);
    int n_lines = (int)g_strv_length(lines);
    if (n_lines > 0 && lines[n_lines - 1][0] == '\0') {
        n_lines--;
    }
    for (int i = 0; i < n_lines; i++) {
        char *line = lines[i];
        gsize len = strlen(line);
        if (len > 0 && line[len - 1] == '\r') {
            line[len - 1] = '\0';
        }
        g_hash_table_insert(vocab->tokens, g_strdup(line), GINT_TO_POINTER(i + 1));
    }
    g_strfreev(lines);

    if (!require_special(vocab, "[CLS]", &vocab->cls, error) || !require_special(vocab, "[SEP]", &vocab->sep, error) ||
        !require_special(vocab, "[UNK]", &vocab->unk, error) || !require_special(vocab, "[PAD]", &vocab->pad, error)) {
        mclip_vocab_free(vocab);
        return NULL;
    }
    return vocab;
}

void mclip_vocab_free(MclipVocab *vocab) {
    if (vocab == NULL) {
        return;
    }
    g_hash_table_unref(vocab->tokens);
    g_free(vocab);
}

static char *clean_text(const char *text) {
    GString *out = g_string_new(NULL);
    const char *p = text != NULL ? text : "";
    while (*p != '\0') {
        gunichar cp = g_utf8_get_char_validated(p, -1);
        if (cp == (gunichar)-1 || cp == (gunichar)-2) {
            p++;
            continue;
        }
        const char *next = g_utf8_next_char(p);
        if (cp == 0 || cp == 0xFFFD || is_control(cp)) {
            p = next;
            continue;
        }
        if (is_whitespace(cp)) {
            g_string_append_c(out, ' ');
        } else if (is_cjk(cp)) {
            g_string_append_c(out, ' ');
            g_string_append_len(out, p, (gssize)(next - p));
            g_string_append_c(out, ' ');
        } else {
            g_string_append_len(out, p, (gssize)(next - p));
        }
        p = next;
    }
    return g_string_free(out, FALSE);
}

/* Splits one whitespace token into word and punctuation pieces. The array owns the strings. */
static GPtrArray *split_punctuation(const char *word) {
    GPtrArray *parts = g_ptr_array_new_with_free_func(g_free);
    GString *buf = g_string_new(NULL);
    const char *p = word;
    while (*p != '\0') {
        gunichar cp = g_utf8_get_char(p);
        const char *next = g_utf8_next_char(p);
        if (is_punctuation(cp)) {
            if (buf->len > 0) {
                g_ptr_array_add(parts, g_string_free(buf, FALSE));
                buf = g_string_new(NULL);
            }
            g_ptr_array_add(parts, g_strndup(p, (gsize)(next - p)));
        } else {
            g_string_append_len(buf, p, (gssize)(next - p));
        }
        p = next;
    }
    if (buf->len > 0) {
        g_ptr_array_add(parts, g_string_free(buf, FALSE));
    } else {
        g_string_free(buf, TRUE);
    }
    return parts;
}

static void append_id(GArray *ids, int64_t id) {
    g_array_append_val(ids, id);
}

static void wordpiece(MclipVocab *vocab, const char *token, GArray *ids) {
    glong n_chars = g_utf8_strlen(token, -1);
    if (n_chars <= 0) {
        return;
    }
    if (n_chars > 100) {
        append_id(ids, vocab->unk);
        return;
    }

    g_autofree int *off = g_new(int, (gsize)n_chars + 1);
    const char *p = token;
    for (glong i = 0; i < n_chars; i++) {
        off[i] = (int)(p - token);
        p = g_utf8_next_char(p);
    }
    off[n_chars] = (int)(p - token);

    GArray *pieces = g_array_new(FALSE, FALSE, sizeof(int64_t));
    glong start = 0;
    gboolean bad = FALSE;
    while (start < n_chars) {
        glong end = n_chars;
        gboolean found = FALSE;
        int64_t id = vocab->unk;
        while (start < end) {
            int nbytes = off[end] - off[start];
            g_autofree char *piece = g_malloc((gsize)nbytes + 3);
            if (start > 0) {
                memcpy(piece, "##", 2);
                memcpy(piece + 2, token + off[start], (size_t)nbytes);
                piece[nbytes + 2] = '\0';
            } else {
                memcpy(piece, token + off[start], (size_t)nbytes);
                piece[nbytes] = '\0';
            }
            if (lookup_id(vocab, piece, &id)) {
                found = TRUE;
                break;
            }
            end--;
        }
        if (!found) {
            bad = TRUE;
            break;
        }
        append_id(pieces, id);
        start = end;
    }

    if (bad) {
        append_id(ids, vocab->unk);
    } else {
        for (guint i = 0; i < pieces->len; i++) {
            append_id(ids, g_array_index(pieces, int64_t, i));
        }
    }
    g_array_free(pieces, TRUE);
}

gboolean mclip_vocab_encode(MclipVocab *vocab, const char *text, int64_t *ids, int64_t *mask, GError **error) {
    (void)error;
    g_autofree char *clean = clean_text(text);
    GArray *tokens = g_array_new(FALSE, FALSE, sizeof(int64_t));
    append_id(tokens, vocab->cls);

    gchar **words = g_strsplit(clean, " ", -1);
    for (int w = 0; words[w] != NULL; w++) {
        if (words[w][0] == '\0') {
            continue;
        }
        GPtrArray *parts = split_punctuation(words[w]);
        for (guint i = 0; i < parts->len; i++) {
            wordpiece(vocab, parts->pdata[i], tokens);
        }
        g_ptr_array_free(parts, TRUE);
    }
    g_strfreev(words);

    if (tokens->len > MCLIP_MAX_LEN - 1) {
        g_array_set_size(tokens, MCLIP_MAX_LEN - 1);
    }
    append_id(tokens, vocab->sep);

    for (int i = 0; i < MCLIP_MAX_LEN; i++) {
        if (i < (int)tokens->len) {
            ids[i] = g_array_index(tokens, int64_t, (guint)i);
            mask[i] = 1;
        } else {
            ids[i] = vocab->pad;
            mask[i] = 0;
        }
    }
    g_array_free(tokens, TRUE);
    return TRUE;
}

static float *load_dense(const char *path, GError **error) {
    char *contents = NULL;
    gsize length = 0;
    if (!g_file_get_contents(path, &contents, &length, error)) {
        return NULL;
    }
    if (length != MCLIP_DENSE_FLOATS * sizeof(float)) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "%s debería tener %zu bytes (matriz %d×%d)", path,
                    MCLIP_DENSE_FLOATS * sizeof(float), GTKLIP_EMBED_DIM, MCLIP_HIDDEN);
        g_free(contents);
        return NULL;
    }
    return (float *)contents;
}

MclipText *mclip_text_create(const char *model_path, const char *vocab_path, const char *dense_path, GError **error) {
    MclipText *text = g_new0(MclipText, 1);
    text->feed_len = MCLIP_MAX_LEN;
    text->vocab = mclip_vocab_load(vocab_path, error);
    text->dense = text->vocab != NULL ? load_dense(dense_path, error) : NULL;
    text->model = text->dense != NULL ? ort_model_load(model_path, error) : NULL;
    if (text->model == NULL) {
        mclip_text_free(text);
        return NULL;
    }
    if (!ort_model_has_input(text->model, "input_ids") || !ort_model_has_input(text->model, "attention_mask")) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "El modelo de texto no tiene input_ids y attention_mask");
        mclip_text_free(text);
        return NULL;
    }
    int64_t shape[4] = {0};
    size_t rank = 0;
    if (!ort_model_input_shape(text->model, "input_ids", shape, &rank, error)) {
        mclip_text_free(text);
        return NULL;
    }
    if (rank >= 2 && shape[1] > 0) {
        if (shape[1] > MCLIP_MAX_LEN) {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "El modelo fija la secuencia en %lld, el máximo es %d",
                        (long long)shape[1], MCLIP_MAX_LEN);
            mclip_text_free(text);
            return NULL;
        }
        text->feed_len = (int)shape[1];
    }
    return text;
}

void mclip_text_free(MclipText *text) {
    if (text == NULL) {
        return;
    }
    ort_model_free(text->model);
    mclip_vocab_free(text->vocab);
    g_free(text->dense);
    g_free(text);
}

static void mean_pool(const float *hidden, int seq, int hidden_dim, const int64_t *mask, float *mean) {
    double denom = 0;
    for (int i = 0; i < hidden_dim; i++) {
        mean[i] = 0;
    }
    for (int t = 0; t < seq; t++) {
        if (mask[t] == 0) {
            continue;
        }
        denom += 1;
        const float *row = hidden + (size_t)t * (size_t)hidden_dim;
        for (int i = 0; i < hidden_dim; i++) {
            mean[i] += row[i];
        }
    }
    if (denom == 0) {
        return;
    }
    for (int i = 0; i < hidden_dim; i++) {
        mean[i] = (float)((double)mean[i] / denom);
    }
}

static void project(const float *dense, const float *mean, float *out) {
    for (int o = 0; o < GTKLIP_EMBED_DIM; o++) {
        const float *row = dense + (size_t)o * MCLIP_HIDDEN;
        double acc = 0;
        for (int i = 0; i < MCLIP_HIDDEN; i++) {
            acc += (double)mean[i] * (double)row[i];
        }
        out[o] = (float)acc;
    }
}

gboolean mclip_text_embed(MclipText *text, const char *query, float *out_embed, GError **error) {
    int64_t ids[MCLIP_MAX_LEN];
    int64_t mask[MCLIP_MAX_LEN];
    if (!mclip_vocab_encode(text->vocab, query, ids, mask, error)) {
        return FALSE;
    }

    int content = MCLIP_MAX_LEN;
    while (content > 0 && mask[content - 1] == 0) {
        content--;
    }
    int seq = text->feed_len;
    if (text->feed_len == MCLIP_MAX_LEN) {
        seq = content > 0 ? content : 1;
    }
    if (seq < content) {
        ids[seq - 1] = text->vocab->sep;
        mask[seq - 1] = 1;
        content = seq;
    } else if (seq > content) {
        for (int i = content; i < seq; i++) {
            ids[i] = text->vocab->pad;
            mask[i] = 0;
        }
    }
    if (seq > MCLIP_MAX_LEN) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "La secuencia del modelo (%d) supera %d", seq, MCLIP_MAX_LEN);
        return FALSE;
    }

    int64_t shape[2] = {1, seq};
    int64_t zeros[MCLIP_MAX_LEN] = {0};
    OrtFeed feeds[3];
    size_t n_feeds = 0;
    size_t n_inputs = ort_model_input_count(text->model);
    if (n_inputs > G_N_ELEMENTS(feeds)) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "El modelo de texto tiene demasiadas entradas");
        return FALSE;
    }
    for (size_t i = 0; i < n_inputs; i++) {
        const char *name = ort_model_input_name(text->model, i);
        OrtFeed *feed = &feeds[n_feeds];
        feed->name = name;
        feed->shape[0] = shape[0];
        feed->shape[1] = shape[1];
        feed->rank = 2;
        feed->type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        if (g_strcmp0(name, "input_ids") == 0) {
            feed->data = ids;
        } else if (g_strcmp0(name, "attention_mask") == 0) {
            feed->data = mask;
        } else if (g_strcmp0(name, "token_type_ids") == 0) {
            feed->data = zeros;
        } else {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "Entrada ONNX no soportada: %s", name);
            return FALSE;
        }
        feed->nbytes = (size_t)seq * sizeof(int64_t);
        n_feeds++;
    }

    float *hidden = NULL;
    int64_t dims[4] = {0};
    size_t rank = 0;
    if (!ort_model_run_primary(text->model, feeds, n_feeds, &hidden, dims, &rank, error)) {
        return FALSE;
    }

    int64_t count = 1;
    for (size_t i = 0; i < rank; i++) {
        count *= dims[i];
    }
    if (count == GTKLIP_EMBED_DIM) {
        memcpy(out_embed, hidden, sizeof(float) * GTKLIP_EMBED_DIM);
        g_free(hidden);
        gtklip_l2_normalize(out_embed, GTKLIP_EMBED_DIM);
        return TRUE;
    }

    int hidden_dim = rank > 0 ? (int)dims[rank - 1] : 0;
    int out_seq = rank >= 2 ? (int)dims[rank - 2] : 1;
    if (hidden_dim == GTKLIP_EMBED_DIM && out_seq == 1) {
        memcpy(out_embed, hidden, sizeof(float) * GTKLIP_EMBED_DIM);
        g_free(hidden);
        gtklip_l2_normalize(out_embed, GTKLIP_EMBED_DIM);
        return TRUE;
    }
    if (hidden_dim != MCLIP_HIDDEN || out_seq != seq) {
        g_autofree char *shape_text = g_strdup_printf("[%lld, %lld, %lld, %lld]", (long long)dims[0], (long long)dims[1],
                                                      (long long)dims[2], (long long)dims[3]);
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_MODEL_RUNTIME, "Salida de texto inesperada %s", shape_text);
        g_free(hidden);
        return FALSE;
    }

    float mean[MCLIP_HIDDEN];
    mean_pool(hidden, seq, MCLIP_HIDDEN, mask, mean);
    g_free(hidden);
    project(text->dense, mean, out_embed);
    gtklip_l2_normalize(out_embed, GTKLIP_EMBED_DIM);
    return TRUE;
}
