// Tot el que és 2D: textos i caixes a dalt, i el quadern de viatge a baix.
#pragma once
#include <nds.h>
#include <stdbool.h>

#define PHOTO_SLOTS 4

typedef struct {
    bool taken;
    const char *caption;
    u16 pixels[256 * 192];
} Photo;

extern Photo album[PHOTO_SLOTS];

void ui_init(void);
void ui_present(void);  // cridar just després del VBlank

// Pantalla de dalt (capa sobre el 3D)
void ui_clear(void);
void ui_title(bool blink);
void ui_banner(const char *place, const char *detail);
void ui_dialog(int portrait_tex, const char *name, const char *text, int chars, bool arrow);
void ui_prompt(const char *text);
void ui_viewfinder(bool blink);

// Pantalla de baix
void ui_journal(int day);
void ui_photo_full(const Photo *p);
int ui_photo_at(int x, int y);  // foto tocada al quadern, o -1
