#pragma once

#ifndef G_LOG_DOMAIN
#define G_LOG_DOMAIN "gtklip"
#endif

#include <glib.h>

#define GTKLIP_EMBED_DIM 512
#define GTKLIP_CONTEXT_LENGTH 77
/* One frame every two seconds. Enough for short clips without hours of inference. */
#define GTKLIP_FRAME_INTERVAL 2.0

GQuark gtklip_error_quark(void);
#define GTKLIP_ERROR (gtklip_error_quark())

void gtklip_l2_normalize(float *v, int n);
