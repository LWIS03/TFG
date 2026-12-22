// Dibuix 3D. Coordenades del món en f32: ONE = 1 casella = 16 píxels.
// x cap a la dreta, y amunt, z cap a l'espectador (sud).
#pragma once
#include <nds.h>
#include <stdbool.h>
#include "assets.h"

#define ONE 4096
#define U(units) ((int32_t)((units) * ONE))  // només amb constants
#define PX(p) ((p) * 256)                     // píxels en horitzontal o en profunditat
// Alçada: s'estira 1/cos(52º) perquè 1 texel vertical = 1 píxel de pantalla.
#define UP(p) ((p) * 416)

#define WHITE RGB15(31, 31, 31)

void gfx_init(void);
void gfx_begin(int32_t cam_x, int32_t cam_z);  // càmera mirant a (cam_x, 0, cam_z)
void gfx_end(void);

u16 gfx_shade(u16 color, int percent);
void gfx_tex(int tex, u16 color);  // textura activa i color que la multiplica
void gfx_flat(u16 color);          // polígons sense textura
void gfx_alpha(int alpha, int poly_id);  // 31 = opac, 0 = filferro

// Quatre vèrtexs en ordre: dalt-esq, baix-esq, baix-dreta, dalt-dreta.
void gfx_quad(const int32_t v[4][3], int u0, int v0, int u1, int v1);
void gfx_floor(int32_t x0, int32_t z0, int32_t x1, int32_t z1, int32_t y,
               int u0, int v0, int u1, int v1);
void gfx_front(int32_t x0, int32_t x1, int32_t y0, int32_t y1, int32_t z,
               int u0, int v0, int u1, int v1);
void gfx_side(int32_t x, int32_t z0, int32_t z1, int32_t y0, int32_t y1,
              int u1, int v1);
// Sprite vertical; (x, y, z) és el centre de la base.
void gfx_billboard(int tex, int32_t x, int32_t y, int32_t z, bool flip, u16 color);
void gfx_box(int32_t x0, int32_t x1, int32_t y0, int32_t y1, int32_t z0, int32_t z1,
             u16 color);
void gfx_tri(const int32_t a[3], const int32_t b[3], const int32_t c[3]);
