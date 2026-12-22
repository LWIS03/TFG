// Peces compartides pels escenaris (main.c no les fa servir).
#pragma once
#include "world.h"

extern u16 scene_tint;  // llum ambient que multiplica les textures

u16 scene_pal(int color);
u16 scene_lit(int color);  // color de la paleta afectat per la llum ambient
void scene_shadow(int32_t x, int32_t y, int32_t z, int32_t rx);

// Zones sòlides: x0, z0, x1, z1 en setzens de casella.
#define RECT(x0, z0, x1, z1) \
    { (int)((x0) * 16), (int)((z0) * 16), (int)((x1) * 16), (int)((z1) * 16) }
bool scene_hits(const int (*solids)[4], int count, int32_t x, int32_t z);

bool street_walkable(int32_t x, int32_t z);
void street_draw(const World *w, int32_t cx);

bool park_walkable(int32_t x, int32_t z);
int32_t park_height(int32_t x, int32_t z);
void park_draw(const World *w, int32_t cx, int32_t cz);
