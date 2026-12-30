#pragma once

#include <gtk/gtk.h>

typedef void (*GtklipOnboardingDone)(gpointer user_data);

GtkWidget *gtklip_onboarding_new(GtklipOnboardingDone done, gpointer user_data);
