#include "search/cosine_similarity.h"

#include <math.h>
#include <stdio.h>

static int fails = 0;

static void expect_near(const char *name, float got, float want) {
    if (fabsf(got - want) > 0.0001f) {
        fprintf(stderr, "FAIL %s: got %f want %f\n", name, got, want);
        fails++;
    }
}

int main(void) {
    float a[] = {1.f, 0.f, 0.f};
    float b[] = {1.f, 0.f, 0.f};
    float c[] = {0.f, 1.f, 0.f};
    float d[] = {-1.f, 0.f, 0.f};
    expect_near("identical", cosine_similarity(a, b, 3), 1.f);
    expect_near("orthogonal", cosine_similarity(a, c, 3), 0.f);
    expect_near("opposite", cosine_similarity(a, d, 3), -1.f);
    float zero[] = {0.f, 0.f, 0.f};
    expect_near("zero", cosine_similarity(a, zero, 3), 0.f);
    if (fails != 0) {
        return 1;
    }
    printf("cosine ok\n");
    return 0;
}
