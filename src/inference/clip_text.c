#define G_LOG_DOMAIN "gtclip"
#include "inference/clip_text.h"

#include "inference/ort_util.h"

#include <string.h>

struct ClipTokenizer {
    GHashTable *vocab;
    GHashTable *ranks;
    gunichar byte_encoder[256];
    int sot_id;
    int eot_id;
};

struct ClipText {
    ClipTokenizer *tokenizer;
    OrtModel *model;
    gboolean pass_attention_mask;
};

static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') {
        p++;
    }
    return p;
}

static char *parse_json_string(const char **pp, GError **error) {
    const char *p = *pp;
    if (*p != '"') {
        g_set_error(error, GTCLIP_ERROR, 1, "vocab.json: se esperaba una cadena");
        return NULL;
    }
    p++;
    GString *out = g_string_new(NULL);
    while (*p != '\0' && *p != '"') {
        if (*p != '\\') {
            g_string_append_c(out, *p);
            p++;
            continue;
        }
        p++;
        if (*p == '\0') {
            g_string_free(out, TRUE);
            g_set_error(error, GTCLIP_ERROR, 1, "vocab.json: escape truncado");
            return NULL;
        }
        if (*p == 'u') {
            unsigned int cp = 0;
            for (int i = 0; i < 4; i++) {
                p++;
                int hex = g_ascii_xdigit_value(*p);
                if (hex < 0) {
                    g_string_free(out, TRUE);
                    g_set_error(error, GTCLIP_ERROR, 1, "vocab.json: \\u inválido");
                    return NULL;
                }
                cp = (cp << 4) | (unsigned int)hex;
            }
            g_string_append_unichar(out, cp);
            p++;
            continue;
        }
        char decoded = *p;
        if (*p == 'n') {
            decoded = '\n';
        } else if (*p == 't') {
            decoded = '\t';
        } else if (*p == 'r') {
            decoded = '\r';
        } else if (*p != '"' && *p != '\\' && *p != '/') {
            g_string_free(out, TRUE);
            g_set_error(error, GTCLIP_ERROR, 1, "vocab.json: escape \\%c desconocido", *p);
            return NULL;
        }
        g_string_append_c(out, decoded);
        p++;
    }
    if (*p != '"') {
        g_string_free(out, TRUE);
        g_set_error(error, GTCLIP_ERROR, 1, "vocab.json: cadena sin cerrar");
        return NULL;
    }
    *pp = p + 1;
    return g_string_free(out, FALSE);
}

static gboolean load_vocab(ClipTokenizer *tokenizer, const char *path, GError **error) {
    g_autofree char *contents = NULL;
    if (!g_file_get_contents(path, &contents, NULL, error)) {
        return FALSE;
    }
    const char *p = skip_ws(contents);
    if (*p != '{') {
        g_set_error(error, GTCLIP_ERROR, 1, "vocab.json no es un objeto JSON");
        return FALSE;
    }
    p++;
    tokenizer->vocab = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, g_free);
    while (TRUE) {
        p = skip_ws(p);
        if (*p == '}') {
            break;
        }
        g_autofree char *key = parse_json_string(&p, error);
        if (key == NULL) {
            return FALSE;
        }
        p = skip_ws(p);
        if (*p != ':') {
            g_set_error(error, GTCLIP_ERROR, 1, "vocab.json: falta ':'");
            return FALSE;
        }
        p++;
        p = skip_ws(p);
        char *end = NULL;
        long id = strtol(p, &end, 10);
        if (end == p) {
            g_set_error(error, GTCLIP_ERROR, 1, "vocab.json: id inválido para '%s'", key);
            return FALSE;
        }
        p = end;
        int *stored = g_new(int, 1);
        *stored = (int)id;
        g_hash_table_insert(tokenizer->vocab, g_steal_pointer(&key), stored);
        p = skip_ws(p);
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p == '}') {
            break;
        }
        g_set_error(error, GTCLIP_ERROR, 1, "vocab.json: se esperaba ',' o '}'");
        return FALSE;
    }

    int *sot = g_hash_table_lookup(tokenizer->vocab, "<|startoftext|>");
    int *eot = g_hash_table_lookup(tokenizer->vocab, "<|endoftext|>");
    if (sot == NULL || eot == NULL) {
        g_set_error(error, GTCLIP_ERROR, 1, "El vocabulario no tiene los tokens especiales de CLIP");
        return FALSE;
    }
    tokenizer->sot_id = *sot;
    tokenizer->eot_id = *eot;
    return TRUE;
}

static gboolean load_merges(ClipTokenizer *tokenizer, const char *path, GError **error) {
    g_autofree char *contents = NULL;
    if (!g_file_get_contents(path, &contents, NULL, error)) {
        return FALSE;
    }
    tokenizer->ranks = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, g_free);
    int rank = 0;
    gchar **lines = g_strsplit(contents, "\n", -1);
    for (guint i = 0; lines[i] != NULL; i++) {
        g_strchomp(lines[i]);
        if (lines[i][0] == '\0' || lines[i][0] == '#') {
            continue;
        }
        char *space = strchr(lines[i], ' ');
        if (space == NULL || space == lines[i] || space[1] == '\0') {
            continue;
        }
        *space = '\0';
        char *key = g_strdup_printf("%s %s", lines[i], space + 1);
        if (g_hash_table_contains(tokenizer->ranks, key)) {
            g_free(key);
            continue;
        }
        int *stored = g_new(int, 1);
        *stored = rank++;
        g_hash_table_insert(tokenizer->ranks, key, stored);
    }
    g_strfreev(lines);
    if (rank == 0) {
        g_set_error(error, GTCLIP_ERROR, 1, "merges.txt no tiene pares BPE");
        return FALSE;
    }
    return TRUE;
}

static void init_byte_encoder(gunichar encoder[256]) {
    gboolean present[256] = {0};
    for (int b = 33; b <= 126; b++) {
        present[b] = TRUE;
    }
    for (int b = 161; b <= 172; b++) {
        present[b] = TRUE;
    }
    for (int b = 174; b <= 255; b++) {
        present[b] = TRUE;
    }
    int extra = 0;
    for (int b = 0; b < 256; b++) {
        if (present[b]) {
            encoder[b] = (gunichar)b;
        } else {
            encoder[b] = (gunichar)(256 + extra);
            extra++;
        }
    }
}

ClipTokenizer *clip_tokenizer_create(const char *vocab_path, const char *merges_path, GError **error) {
    ClipTokenizer *tokenizer = g_new0(ClipTokenizer, 1);
    init_byte_encoder(tokenizer->byte_encoder);
    if (!load_vocab(tokenizer, vocab_path, error) || !load_merges(tokenizer, merges_path, error)) {
        clip_tokenizer_free(tokenizer);
        return NULL;
    }
    return tokenizer;
}

void clip_tokenizer_free(ClipTokenizer *tokenizer) {
    if (tokenizer == NULL) {
        return;
    }
    if (tokenizer->vocab != NULL) {
        g_hash_table_destroy(tokenizer->vocab);
    }
    if (tokenizer->ranks != NULL) {
        g_hash_table_destroy(tokenizer->ranks);
    }
    g_free(tokenizer);
}

static char *unescape_basic_html(const char *text) {
    GString *out = g_string_new(NULL);
    for (const char *p = text; *p != '\0';) {
        if (g_str_has_prefix(p, "&amp;")) {
            g_string_append_c(out, '&');
            p += 5;
        } else if (g_str_has_prefix(p, "&lt;")) {
            g_string_append_c(out, '<');
            p += 4;
        } else if (g_str_has_prefix(p, "&gt;")) {
            g_string_append_c(out, '>');
            p += 4;
        } else if (g_str_has_prefix(p, "&quot;")) {
            g_string_append_c(out, '"');
            p += 6;
        } else if (g_str_has_prefix(p, "&apos;") || g_str_has_prefix(p, "&#39;")) {
            g_string_append_c(out, '\'');
            p += (*p == '&' && p[1] == 'a') ? 6 : 5;
        } else {
            g_string_append_c(out, *p);
            p++;
        }
    }
    return g_string_free(out, FALSE);
}

/* Lowercase, collapse whitespace, and trim. CLIP also runs ftfy; that dependency is intentionally not pulled in. */
static char *normalize_text(const char *text) {
    g_autofree char *unescaped = unescape_basic_html(text);
    g_autofree char *lower = g_utf8_strdown(unescaped, -1);
    if (lower == NULL) {
        return g_strdup("");
    }
    GString *out = g_string_new(NULL);
    gboolean pending_space = FALSE;
    for (const char *p = lower; *p != '\0';) {
        gunichar c = g_utf8_get_char(p);
        const char *next = g_utf8_next_char(p);
        if (g_unichar_isspace(c)) {
            if (out->len > 0) {
                pending_space = TRUE;
            }
        } else {
            if (pending_space) {
                g_string_append_c(out, ' ');
                pending_space = FALSE;
            }
            g_string_append_unichar(out, c);
        }
        p = next;
    }
    if (out->len > 1000) {
        const char *end = out->str + 1000;
        end = g_utf8_find_prev_char(out->str, end);
        if (end == NULL) {
            end = out->str;
        }
        g_string_truncate(out, (gssize)(end - out->str));
    }
    return g_string_free(out, FALSE);
}

static const char *contractions[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d", NULL};

static char *next_piece(const char **pp) {
    const char *p = *pp;
    while (*p != '\0') {
        gunichar c = g_utf8_get_char(p);
        if (!g_unichar_isspace(c)) {
            break;
        }
        p = g_utf8_next_char(p);
    }
    if (*p == '\0') {
        *pp = p;
        return NULL;
    }
    if (g_str_has_prefix(p, "<|startoftext|>")) {
        *pp = p + strlen("<|startoftext|>");
        return g_strdup("<|startoftext|>");
    }
    if (g_str_has_prefix(p, "<|endoftext|>")) {
        *pp = p + strlen("<|endoftext|>");
        return g_strdup("<|endoftext|>");
    }
    for (int i = 0; contractions[i] != NULL; i++) {
        if (g_str_has_prefix(p, contractions[i])) {
            *pp = p + strlen(contractions[i]);
            return g_strdup(contractions[i]);
        }
    }

    const char *start = p;
    gunichar c = g_utf8_get_char(p);
    if (g_unichar_isalpha(c)) {
        while (*p != '\0' && g_unichar_isalpha(g_utf8_get_char(p))) {
            p = g_utf8_next_char(p);
        }
    } else if (g_unichar_isdigit(c)) {
        while (*p != '\0' && g_unichar_isdigit(g_utf8_get_char(p))) {
            p = g_utf8_next_char(p);
        }
    } else {
        while (*p != '\0') {
            gunichar n = g_utf8_get_char(p);
            if (g_unichar_isspace(n) || g_unichar_isalpha(n) || g_unichar_isdigit(n)) {
                break;
            }
            p = g_utf8_next_char(p);
        }
    }
    *pp = p;
    return g_strndup(start, (gsize)(p - start));
}

static int pair_rank(ClipTokenizer *tokenizer, const char *left, const char *right) {
    g_autofree char *key = g_strdup_printf("%s %s", left, right);
    int *rank = g_hash_table_lookup(tokenizer->ranks, key);
    return rank != NULL ? *rank : G_MAXINT;
}

static gboolean bpe_word(ClipTokenizer *tokenizer, const char *encoded, GArray *ids, GError **error) {
    if (encoded[0] == '\0') {
        return TRUE;
    }
    GPtrArray *word = g_ptr_array_new_with_free_func(g_free);
    for (const char *p = encoded; *p != '\0';) {
        const char *next = g_utf8_next_char(p);
        g_ptr_array_add(word, g_strndup(p, (gsize)(next - p)));
        p = next;
    }
    if (word->len == 0) {
        g_ptr_array_free(word, TRUE);
        return TRUE;
    }
    char *last = word->pdata[word->len - 1];
    word->pdata[word->len - 1] = g_strconcat(last, "</w>", NULL);
    g_free(last);

    int guard = (int)word->len * (int)word->len + 8;
    while (word->len >= 2 && guard-- > 0) {
        int best_rank = G_MAXINT;
        const char *best_left = NULL;
        const char *best_right = NULL;
        for (guint i = 0; i + 1 < word->len; i++) {
            const char *left = word->pdata[i];
            const char *right = word->pdata[i + 1];
            int rank = pair_rank(tokenizer, left, right);
            if (rank < best_rank) {
                best_rank = rank;
                best_left = left;
                best_right = right;
            }
        }
        if (best_left == NULL || best_rank == G_MAXINT) {
            break;
        }
        GPtrArray *merged = g_ptr_array_new_with_free_func(g_free);
        for (guint i = 0; i < word->len;) {
            const char *left = word->pdata[i];
            if (i + 1 < word->len && strcmp(left, best_left) == 0 &&
                strcmp(word->pdata[i + 1], best_right) == 0) {
                g_ptr_array_add(merged, g_strconcat(left, (const char *)word->pdata[i + 1], NULL));
                i += 2;
            } else {
                g_ptr_array_add(merged, g_strdup(left));
                i++;
            }
        }
        g_ptr_array_free(word, TRUE);
        word = merged;
    }

    for (guint i = 0; i < word->len; i++) {
        const char *symbol = word->pdata[i];
        int *id = g_hash_table_lookup(tokenizer->vocab, symbol);
        if (id == NULL) {
            g_set_error(error, GTCLIP_ERROR, 1, "Token BPE fuera del vocabulario: %s", symbol);
            g_ptr_array_free(word, TRUE);
            return FALSE;
        }
        g_array_append_val(ids, *id);
    }
    g_ptr_array_free(word, TRUE);
    return TRUE;
}

gboolean clip_tokenizer_encode(ClipTokenizer *tokenizer, const char *text, int64_t *ids, int64_t *attention_mask,
                               GError **error) {
    memset(ids, 0, sizeof(int64_t) * GTCLIP_CONTEXT_LENGTH);
    if (attention_mask != NULL) {
        memset(attention_mask, 0, sizeof(int64_t) * GTCLIP_CONTEXT_LENGTH);
    }
    if (!g_utf8_validate(text, -1, NULL)) {
        g_set_error(error, GTCLIP_ERROR, 1, "La consulta no es UTF-8 válido");
        return FALSE;
    }

    g_autofree char *normalized = normalize_text(text);
    GArray *body = g_array_new(FALSE, FALSE, sizeof(int));
    const char *cursor = normalized;
    gboolean ok = TRUE;
    while (ok) {
        g_autofree char *piece = next_piece(&cursor);
        if (piece == NULL) {
            break;
        }
        GString *encoded = g_string_new(NULL);
        for (const unsigned char *byte = (const unsigned char *)piece; *byte != 0; byte++) {
            g_string_append_unichar(encoded, tokenizer->byte_encoder[*byte]);
        }
        ok = bpe_word(tokenizer, encoded->str, body, error);
        g_string_free(encoded, TRUE);
    }
    if (!ok) {
        g_array_free(body, TRUE);
        return FALSE;
    }

    ids[0] = tokenizer->sot_id;
    int room = GTCLIP_CONTEXT_LENGTH - 2;
    int n = (int)body->len;
    if (n > room) {
        n = room;
    }
    for (int i = 0; i < n; i++) {
        ids[1 + i] = g_array_index(body, int, i);
    }
    int eot_at = 1 + n;
    ids[eot_at] = tokenizer->eot_id;
    if (attention_mask != NULL) {
        for (int i = 0; i <= eot_at; i++) {
            attention_mask[i] = 1;
        }
    }
    g_array_free(body, TRUE);
    return TRUE;
}

ClipText *clip_text_create(const char *model_path, const char *vocab_path, const char *merges_path, GError **error) {
    ClipText *text = g_new0(ClipText, 1);
    text->tokenizer = clip_tokenizer_create(vocab_path, merges_path, error);
    if (text->tokenizer == NULL) {
        g_free(text);
        return NULL;
    }
    text->model = ort_model_load(model_path, error);
    if (text->model == NULL) {
        clip_text_free(text);
        return NULL;
    }
    text->pass_attention_mask = ort_model_has_input(text->model, "attention_mask");
    return text;
}

void clip_text_free(ClipText *text) {
    if (text == NULL) {
        return;
    }
    clip_tokenizer_free(text->tokenizer);
    ort_model_free(text->model);
    g_free(text);
}

gboolean clip_text_embed(ClipText *text, const char *query, float *out_embed, GError **error) {
    int64_t ids[GTCLIP_CONTEXT_LENGTH];
    int64_t mask[GTCLIP_CONTEXT_LENGTH];
    if (!clip_tokenizer_encode(text->tokenizer, query, ids, mask, error)) {
        return FALSE;
    }

    OrtFeed feeds[2];
    size_t n_feeds = 1;
    feeds[0] = (OrtFeed){
        .name = "input_ids",
        .data = ids,
        .nbytes = sizeof(ids),
        .shape = {1, GTCLIP_CONTEXT_LENGTH},
        .rank = 2,
        .type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
    };
    if (text->pass_attention_mask) {
        feeds[1] = (OrtFeed){
            .name = "attention_mask",
            .data = mask,
            .nbytes = sizeof(mask),
            .shape = {1, GTCLIP_CONTEXT_LENGTH},
            .rank = 2,
            .type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        };
        n_feeds = 2;
    }
    return ort_model_embed(text->model, feeds, n_feeds, out_embed, error);
}
