// Els escenaris i els personatges que hi viuen.
#pragma once
#include "gfx3d.h"

enum { DIR_DOWN, DIR_UP, DIR_LEFT, DIR_RIGHT };
enum { ZONE_PARK, ZONE_STREET };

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
    int zone;
    Actor player, friend_;
    Moto motos[MOTO_COUNT];
    bool night;
    u32 frame;
} World;

// Carrer
#define VENDOR_X U(17.1)
#define VENDOR_Z U(5.4)
#define CAT_X U(11.2)
#define CAT_Z U(4.55)
#define PHO_X U(14.6)
#define PHO_Z U(5.35)
// Jardí del temple
#define GARDENER_X U(19.5)
#define GARDENER_Z U(13.6)
#define BUFFALO_X U(22.0)
#define BUFFALO_Z U(15.8)
#define SIGN_X U(10.5)
#define SIGN_Z U(8.6)
#define TEMPLE_X U(16.0)
#define TEMPLE_Z U(6.9)
#define POND_X U(9.5)
#define POND_Z U(15.5)

void world_init(World *w);
void world_enter(World *w, int zone);  // posa els viatgers a l'entrada de la zona
int world_exit(const World *w);        // zona on s'està sortint, o -1
void world_move(World *w, int dx, int dz, bool run);  // dx, dz: -1, 0 o 1
void world_update(World *w);
void world_camera(const World *w, int32_t *cx, int32_t *cz);
void world_draw(const World *w, int32_t cx, int32_t cz);
void world_clear_color(const World *w);
