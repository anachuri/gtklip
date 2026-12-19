#pragma once

#ifndef G_LOG_DOMAIN
#define G_LOG_DOMAIN "gtclip"
#endif

#include <glib.h>

#define GTCLIP_EMBED_DIM 512
#define GTCLIP_CONTEXT_LENGTH 77
/* One frame every two seconds. Enough for short clips without hours of inference. */
#define GTCLIP_FRAME_INTERVAL 2.0

GQuark gtclip_error_quark(void);
#define GTCLIP_ERROR (gtclip_error_quark())

void gtclip_l2_normalize(float *v, int n);
