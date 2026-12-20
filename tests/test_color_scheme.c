#include "ui/color_scheme.h"

#include <stdio.h>

int main(void) {
    if (!gtclip_scheme_is_dark(1, "Adwaita") || gtclip_scheme_is_dark(2, "Adwaita-dark")) {
        fprintf(stderr, "FAIL explicit preference\n");
        return 1;
    }
    if (gtclip_scheme_is_dark(0, "Adwaita") || !gtclip_scheme_is_dark(0, "Adwaita-dark")) {
        fprintf(stderr, "FAIL theme fallback\n");
        return 1;
    }
    if (gtclip_scheme_is_dark(0, NULL)) {
        fprintf(stderr, "FAIL null theme\n");
        return 1;
    }
    printf("color scheme ok\n");
    return 0;
}
