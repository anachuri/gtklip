#include "search/cosine_similarity.h"

#include <math.h>

float cosine_similarity(const float *a, const float *b, int n) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) {
        return 0.0f;
    }
    return (float)(dot / (sqrt(na) * sqrt(nb)));
}
