// L'escenari (carrer del barri antic) i els personatges que hi viuen.
#pragma once
#include "gfx3d.h"

enum { DIR_DOWN, DIR_UP, DIR_LEFT, DIR_RIGHT };

typedef struct {
    int32_t x, z;
    int dir;
    int walk;  // fotogrames caminant; 0 = quiet
} Actor;

typedef struct {
    int32_t x, z, speed;  // speed < 0: cap a l'esquerra
    int color;
    bool braking;
} Moto;

#define MOTO_COUNT 4

typedef struct {
    Actor player, friend_;
    Moto motos[MOTO_COUNT];
    bool night;
    u32 frame;
} World;

#define VENDOR_X U(17.1)
#define VENDOR_Z U(5.4)
#define CAT_X U(11.2)
#define CAT_Z U(4.55)
#define PHO_X U(14.6)
#define PHO_Z U(5.35)

void world_init(World *w);
void world_move(World *w, int dx, int dz, bool run);  // dx, dz: -1, 0 o 1
void world_update(World *w);
void world_draw(const World *w);
void world_clear_color(const World *w);
