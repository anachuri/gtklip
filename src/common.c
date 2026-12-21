#define G_LOG_DOMAIN "gtklip"
#include "common.h"

#include <math.h>

GQuark gtklip_error_quark(void) {
    return g_quark_from_static_string("gtklip-error");
}

void gtklip_l2_normalize(float *v, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += (double)v[i] * (double)v[i];
    }
    if (sum <= 0.0) {
        return;
    }
    float inv = (float)(1.0 / sqrt(sum));
    for (int i = 0; i < n; i++) {
        v[i] *= inv;
    }
}
