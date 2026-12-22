#include <stdlib.h>
#include "world.h"

// ---------------------------------------------------------------- el carrer
// Les cases fan 2 caselles per mòdul. Planta baixa: d=porta s=botiga c=cafè.
// Pisos: w=porticons b=balcó a=arcs.
typedef struct {
    int x, modules, floors, color;  // color: 0 ocre, 1 menta, 2 corall, 3 blau, 4 rosa
    const char *layout[3];
    int sign, sign_w, awning;       // -1 si no en té
    bool tiles;                     // teulada de teules o terrat
} House;

static const House houses[] = {
    { 0,  2, 2, 0, { "dd", "ww" },       -1, 0, -1, true },
    { 4,  1, 3, 1, { "d", "b", "w" },    -1, 0, -1, false },
    { 6,  2, 2, 2, { "cd", "bw" },       TEX_SIGN_CAPHE, SIGN_CAPHE_W, TEX_AWNING_TEAL, true },
    { 10, 1, 2, 3, { "s", "a" },         -1, 0, -1, true },
    { 12, 2, 3, 4, { "dd", "bb", "ww" }, -1, 0, -1, false },
    { 16, 2, 2, 0, { "ss", "wb" },       TEX_SIGN_PHO, SIGN_PHO_W, TEX_AWNING_RED, true },
    { 20, 1, 2, 1, { "d", "a" },         -1, 0, -1, false },
    { 22, 2, 3, 3, { "cs", "wb", "aa" }, TEX_SIGN_BANHMI, SIGN_BANHMI_W, TEX_AWNING_YELLOW, false },
    { 26, 1, 2, 2, { "s", "w" },         -1, 0, -1, true },
    { 28, 2, 2, 4, { "dd", "ab" },       -1, 0, -1, true },
};

#define FACE_Z U(4)   // façana
#define BACK_Z U(1)
#define FLOOR_H 32    // píxels

static int module_tex(char kind, int color)
{
    static const int first[] = { TEX_WIN_OCHRE, TEX_WIN_MINT, TEX_WIN_CORAL,
                                 TEX_WIN_BLUE, TEX_WIN_PINK };
    // L'ordre dins de cada color és el de gen_assets.py
    int base = first[color];
    switch (kind)
    {
        case 'b': return base + 1;
        case 'a': return base + 2;
        case 'd': return base + 3;
        case 's': return base + 4;
        case 'c': return base + 5;
        default:  return base;
    }
}

static int side_tex(int color)
{
    static const int t[] = { TEX_SIDE_OCHRE, TEX_SIDE_MINT, TEX_SIDE_CORAL,
                             TEX_SIDE_BLUE, TEX_SIDE_PINK };
    return t[color];
}

// Zones sòlides: x0, z0, x1, z1 (en setzens de casella)
#define R(x0, z0, x1, z1) { (int)((x0) * 16), (int)((z0) * 16), (int)((x1) * 16), (int)((z1) * 16) }
static const int solids[][4] = {
    R(13.6, 4.7, 15.7, 5.8),   // carro de pho
    R(16.6, 5.0, 17.6, 5.8),   // venedora
    R(12.0, 5.0, 12.9, 5.7),   // tauleta
    R(3.8, 6.1, 4.6, 6.7),     // arbre
    R(26.6, 6.1, 27.4, 6.7),   // arbre
    R(10.4, 6.4, 10.8, 6.8),   // pal
    R(25.7, 6.4, 26.1, 6.8),   // pal
};

static bool walkable(int32_t x, int32_t z)
{
    if (x < U(2.5) || x > U(29.5) || z < U(4.4) || z > U(12.6))
        return false;
    const int32_t r = U(0.28);
    for (unsigned i = 0; i < sizeof(solids) / sizeof(solids[0]); i++)
    {
        if (x + r > solids[i][0] * 256 && x - r < solids[i][2] * 256 &&
            z + r / 2 > solids[i][1] * 256 && z - r / 2 < solids[i][3] * 256)
            return false;
    }
    return true;
}

// ------------------------------------------------------------------ moviment
#define TRAIL 26
static int32_t trail[TRAIL][2];
static int trail_pos;

void world_init(World *w)
{
    *w = (World){ 0 };
    w->player = (Actor){ U(15.9), U(6.9), DIR_DOWN, 0 };
    w->friend_ = (Actor){ U(14.4), U(6.9), DIR_DOWN, 0 };
    for (int i = 0; i < TRAIL; i++)
    {
        trail[i][0] = w->friend_.x + (w->player.x - w->friend_.x) * i / TRAIL;
        trail[i][1] = w->player.z;
    }
    w->motos[0] = (Moto){ U(3),  U(8.1),   U(0.070), 0, false };
    w->motos[1] = (Moto){ U(19), U(8.4),   U(0.070), 1, false };
    w->motos[2] = (Moto){ U(27), U(10.1), -U(0.058), 1, false };
    w->motos[3] = (Moto){ U(10), U(10.3), -U(0.058), 0, false };
}

static void face(Actor *a, int32_t dx, int32_t dz)
{
    if (abs(dx) > abs(dz))
        a->dir = dx < 0 ? DIR_LEFT : DIR_RIGHT;
    else if (dz)
        a->dir = dz < 0 ? DIR_UP : DIR_DOWN;
}

void world_move(World *w, int dx, int dz, bool run)
{
    Actor *p = &w->player;
    if (!dx && !dz)
    {
        p->walk = 0;
        w->friend_.walk = 0;
        return;
    }

    int32_t speed = run ? U(0.115) : U(0.065);
    if (dx && dz)
        speed = speed * 181 / 256;  // diagonal

    face(p, dx * 2 + 0, dz);
    bool moved = false;
    if (dx && walkable(p->x + dx * speed, p->z))
    {
        p->x += dx * speed;
        moved = true;
    }
    if (dz && walkable(p->x, p->z + dz * speed))
    {
        p->z += dz * speed;
        moved = true;
    }
    p->walk += run ? 2 : 1;

    if (!moved)
    {
        w->friend_.walk = 0;
        return;
    }
    // La parella de viatge segueix el mateix camí amb un petit retard.
    Actor *f = &w->friend_;
    int32_t ox = f->x, oz = f->z;
    f->x = trail[trail_pos][0];
    f->z = trail[trail_pos][1];
    trail[trail_pos][0] = p->x;
    trail[trail_pos][1] = p->z;
    trail_pos = (trail_pos + 1) % TRAIL;
    face(f, f->x - ox, f->z - oz);
    f->walk += run ? 2 : 1;
}

void world_update(World *w)
{
    w->frame++;
    for (int i = 0; i < MOTO_COUNT; i++)
    {
        Moto *m = &w->motos[i];
        // Frenen si algú travessa, com a Hanoi (bé, a la demo sí).
        int32_t ahead = (w->player.x - m->x) * (m->speed > 0 ? 1 : -1);
        m->braking = ahead > 0 && ahead < U(2.6) && abs(w->player.z - m->z) < U(0.9);
        if (!m->braking)
            m->x += m->speed;
        if (m->x > U(38))
            m->x = -U(6);
        if (m->x < -U(6))
            m->x = U(38);
    }
}

// -------------------------------------------------------------------- dibuix
static u16 tint;  // llum ambient

void world_clear_color(const World *w)
{
    if (w->night)
        glClearColor(4, 4, 10, 31);
    else
        glClearColor(21, 27, 30, 31);
}

static u16 pal(int color)
{
    return gfx_shade(master_palette[color], 100);
}

static u16 lit(int color)  // color afectat per la llum ambient
{
    u16 c = pal(color);
    int r = (c & 31) * (tint & 31) / 31;
    int g = ((c >> 5) & 31) * ((tint >> 5) & 31) / 31;
    int b = ((c >> 10) & 31) * ((tint >> 10) & 31) / 31;
    return RGB15(r, g, b);
}

static void shadow(int32_t x, int32_t z, int32_t rx)
{
    int32_t rz = rx / 2, y = U(0.03);
    const int32_t v[4][3] = { { x - rx, y, z }, { x, y, z + rz }, { x + rx, y, z },
                              { x, y, z - rz } };
    gfx_alpha(11, 1);
    gfx_flat(RGB15(3, 2, 6));
    gfx_quad(v, 0, 0, 0, 0);
    gfx_alpha(31, 0);
}

static void draw_strip(int tex, int32_t z0, int32_t z1, int first, int last, int tv)
{
    gfx_tex(tex, tint);
    for (int x = first; x < last; x += 4)
        gfx_floor(U(x), z0, U(x + 4), z1, 0, 0, 0, 64, tv);
}

static void draw_ground(const World *w, int first, int last)
{
    for (int z = 3; z < 7; z++)
        draw_strip(TEX_PAVE, U(z), U(z + 1), first, last, 16);
    draw_strip(TEX_CURB, U(7), U(7.5), first, last, 16);
    draw_strip(TEX_ROAD, U(7.5), U(8.5), first, last, 16);
    draw_strip(TEX_ROAD_LINE, U(8.5), U(9.5), first, last, 16);
    draw_strip(TEX_ROAD, U(9.5), U(10.5), first, last, 16);
    draw_strip(TEX_CURB, U(10.5), U(11), first, last, 16);
    draw_strip(TEX_PAVE, U(11), U(12), first, last, 16);
    draw_strip(TEX_PAVE, U(12), U(13), first, last, 16);

    // pas de vianants davant de la paradeta
    gfx_tex(TEX_ZEBRA, tint);
    gfx_floor(U(17), U(7.5), U(19), U(10.5), U(0.01), 0, 0, 32, 48);

    // llac amb l'aigua en moviment
    int off = (w->frame / 8) % 32;
    int wob = (w->frame / 32) % 2;
    gfx_tex(TEX_WATER, tint);
    for (int z = 13; z < 21; z += 2)
        for (int x = first; x < last; x += 4)
            gfx_floor(U(x), U(z), U(x + 4), U(z + 2), -U(0.25),
                      off, wob, off + 64, wob + 32);
    gfx_flat(lit(COL_PAVE_DK));
    gfx_front(U(first), U(last), -U(0.25), 0, U(13), 0, 0, 0, 0);

    static const struct { int16_t x, z; } lotus[] = {
        { 80, 222 }, { 134, 236 }, { 230, 218 }, { 300, 230 }, { 395, 221 } };
    gfx_tex(TEX_LOTUS, tint);
    for (int i = 0; i < 5; i++)
        gfx_floor(PX(lotus[i].x), PX(lotus[i].z), PX(lotus[i].x + 16),
                  PX(lotus[i].z + 16), -U(0.2), 0, 0, 16, 16);

    for (int x = first; x < last; x += 2)
    {
        gfx_tex(TEX_LAKE_RAIL, tint);
        gfx_front(U(x), U(x + 2), 0, UP(16), U(12.95), 0, 0, 32, 16);
    }
}

static void draw_house(const World *w, const House *h)
{
    int32_t x0 = U(h->x), x1 = U(h->x + h->modules * 2);
    int32_t top = UP(FLOOR_H * h->floors);
    u16 warm = w->night ? RGB15(31, 27, 20) : WHITE;

    for (int f = 0; f < h->floors; f++)
    {
        int32_t y0 = UP(FLOOR_H * f), y1 = UP(FLOOR_H * (f + 1));
        for (int m = 0; m < h->modules; m++)
        {
            char kind = h->layout[f][m];
            int32_t mx = x0 + U(2) * m;
            // De nit, botigues i cafès queden il·luminats.
            bool open = kind == 's' || kind == 'c';
            gfx_tex(module_tex(kind, h->color), open ? warm : tint);
            gfx_front(mx, mx + U(2), y0, y1, FACE_Z, 0, 0, 32, 32);

            if (kind == 'b')  // balcó sortint
            {
                gfx_box(mx + PX(2), mx + PX(30), y0 - UP(1), y0 + UP(2),
                        FACE_Z, U(4.45), lit(COL_CREAM));
                gfx_tex(TEX_RAIL, tint);
                gfx_front(mx + PX(2), mx + PX(30), y0 + UP(2), y0 + UP(16),
                          U(4.45), 2, 0, 30, 14);
            }
        }
    }

    // mitgeres
    gfx_tex(side_tex(h->color), tint);
    gfx_side(x0, BACK_Z, FACE_Z, 0, top, 48, FLOOR_H * h->floors);
    gfx_side(x1, BACK_Z, FACE_Z, 0, top, 48, FLOOR_H * h->floors);

    int width_px = h->modules * 32;
    if (h->tiles)
    {
        const int32_t roof[4][3] = {
            { x0, top + UP(14), U(2.2) }, { x0, top - UP(2), U(4.3) },
            { x1, top - UP(2), U(4.3) }, { x1, top + UP(14), U(2.2) } };
        gfx_tex(TEX_ROOF_TILE, tint);
        gfx_quad(roof, 0, 0, width_px, 32);
        gfx_tex(TEX_ROOF_FLAT, tint);
        gfx_floor(x0, BACK_Z - U(3), x1, U(2.2), top + UP(14), 0, 0, width_px, 64);
    }
    else
    {
        gfx_tex(TEX_ROOF_FLAT, tint);
        gfx_floor(x0, BACK_Z - U(3), x1, FACE_Z, top, 0, 0, width_px, 96);
        gfx_tex(TEX_CORNICE, tint);
        gfx_front(x0, x1, top - UP(2), top + UP(6), U(4.06), 0, 0, width_px, 8);
        // dipòsit d'aigua, molt de Vietnam
        int32_t cx = (x0 + x1) / 2;
        gfx_box(cx - PX(9), cx + PX(3), top, top + UP(11), U(2.6), U(3.3), lit(COL_METAL));
    }

    if (h->awning >= 0)
    {
        const int32_t awn[4][3] = {
            { x0 + PX(1), UP(31), FACE_Z }, { x0 + PX(1), UP(24), U(4.8) },
            { x1 - PX(1), UP(24), U(4.8) }, { x1 - PX(1), UP(31), FACE_Z } };
        gfx_tex(h->awning, tint);
        gfx_quad(awn, 0, 0, width_px - 2, 16);
    }
    if (h->sign >= 0)
    {
        int32_t cx = (x0 + x1) / 2;
        gfx_tex(h->sign, w->night ? WHITE : tint);
        gfx_front(cx - PX(h->sign_w) / 2, cx + PX(h->sign_w) / 2, UP(27), UP(42),
                  U(4.86), 0, 0, h->sign_w, 15);
    }
}

static void draw_lantern_string(const World *w, int32_t x0, int32_t x1, int32_t z)
{
    gfx_flat(pal(COL_OUTLINE));
    gfx_front(x0, x1, UP(38), UP(38) + UP(1), z, 0, 0, 0, 0);
    int i = 0;
    for (int32_t x = x0 + U(0.5); x < x1; x += U(1.1), i++)
    {
        int sway = ((w->frame / 24 + i) & 1) ? PX(1) : 0;
        int tex = i & 1 ? TEX_LANTERN_YELLOW : TEX_LANTERN_RED;
        gfx_billboard(tex, x + sway, UP(24), z, false, w->night ? WHITE : tint);
        if (w->night)  // resplendor
        {
            gfx_alpha(7, 3 + (i & 3));
            gfx_flat(i & 1 ? RGB15(31, 26, 8) : RGB15(31, 12, 6));
            const int32_t g[4][3] = {
                { x + sway - PX(9), UP(30), z + U(0.05) }, { x + sway, UP(19), z + U(0.05) },
                { x + sway + PX(9), UP(30), z + U(0.05) }, { x + sway, UP(41), z + U(0.05) } };
            gfx_quad(g, 0, 0, 0, 0);
            gfx_alpha(31, 0);
        }
    }
}

static void draw_tree(int32_t x, int32_t z)
{
    shadow(x, z, U(1.4));
    gfx_box(x - PX(3), x + PX(3), 0, UP(26), z - U(0.2), z, lit(COL_WOOD_DK));
    gfx_billboard(TEX_CANOPY, x, UP(10), z + U(0.05), false, tint);
}

static void draw_stool(int32_t x, int32_t z, int color)
{
    shadow(x, z + U(0.1), U(0.35));
    gfx_box(x - PX(4), x - PX(2), 0, UP(5), z - PX(3), z + PX(3), lit(color));
    gfx_box(x + PX(2), x + PX(4), 0, UP(5), z - PX(3), z + PX(3), lit(color));
    gfx_box(x - PX(4), x + PX(4), UP(5), UP(7), z - PX(3), z + PX(3), lit(color));
}

static void draw_pho_cart(const World *w)
{
    int32_t x = PHO_X, z = PHO_Z;
    shadow(x, z + U(0.35), U(1.3));

    gfx_box(x - PX(16), x + PX(16), UP(3), UP(17), z - U(0.45), z + U(0.35), lit(COL_WOOD));
    gfx_tex(TEX_CART, w->night ? WHITE : tint);
    gfx_front(x - PX(16), x + PX(16), UP(3), UP(19), z + U(0.36), 0, 0, 32, 16);
    for (int s = -1; s <= 1; s += 2)  // rodes i pals
    {
        gfx_box(x + s * PX(11) - PX(3), x + s * PX(11) + PX(3), 0, UP(5),
                z + U(0.2), z + U(0.4), lit(COL_OUTLINE));
        gfx_box(x + s * PX(15) - PX(1), x + s * PX(15), UP(17), UP(38),
                z - U(0.1), z - U(0.05), lit(COL_METAL_DK));
    }

    // para-sol de 8 cares
    static const int16_t ring[9][2] = {
        { 256, 0 }, { 181, 181 }, { 0, 256 }, { -181, 181 }, { -256, 0 },
        { -181, -181 }, { 0, -256 }, { 181, -181 }, { 256, 0 } };
    const int32_t apex[3] = { x, UP(48), z };
    for (int i = 0; i < 8; i++)
    {
        const int32_t a[3] = { x + ring[i][0] * 22, UP(37), z + ring[i][1] * 11 };
        const int32_t b[3] = { x + ring[i + 1][0] * 22, UP(37), z + ring[i + 1][1] * 11 };
        gfx_flat(gfx_shade(lit(i & 1 ? COL_WHITE : COL_RED), i < 4 ? 92 : 100));
        gfx_tri(apex, a, b);
    }

    // vapor del brou
    gfx_flat(WHITE);
    for (int i = 0; i < 3; i++)
    {
        int t = (w->frame / 2 + i * 14) % 42;
        int32_t sx = x - PX(5) + PX(((t / 7) & 1) * 2 + i * 2);
        gfx_alpha(16 - t / 3, 8 + i);
        gfx_front(sx, sx + PX(3), UP(18 + t / 3), UP(21 + t / 3), z + U(0.38), 0, 0, 0, 0);
    }
    gfx_alpha(31, 0);
}

static void draw_actor(const Actor *a, int first_tex, u16 color)
{
    static const int cycle[4] = { 1, 0, 2, 0 };
    int frame = a->walk ? cycle[(a->walk / 8) & 3] : 0;
    int view = a->dir == DIR_DOWN ? 0 : a->dir == DIR_UP ? 3 : 6;

    shadow(a->x, a->z, U(0.5));
    gfx_billboard(first_tex + view + frame, a->x, -UP(1), a->z, a->dir == DIR_LEFT, color);
}

static void draw_poles(void)
{
    static const int32_t px[2] = { U(10.6), U(25.9) };
    for (int i = 0; i < 2; i++)
    {
        gfx_box(px[i] - PX(2), px[i] + PX(2), 0, UP(92), U(6.5), U(6.7), lit(COL_WOOD_DK));
        gfx_box(px[i] - PX(10), px[i] + PX(10), UP(82), UP(85), U(6.55), U(6.65),
                lit(COL_WOOD_DK));
    }
    // cables: en filferro (alpha 0) la DS dibuixa línies d'1 píxel
    gfx_alpha(0, 0);
    gfx_flat(pal(COL_OUTLINE));
    // Cap vèrtex pot quedar a més de 32 caselles de la càmera.
    static const int32_t span[4] = { U(-3), U(10.6), U(25.9), U(36) };
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 3; k++)
        {
            int32_t h = UP(84 - k * 3), dz = U(6.6) + PX(k * 5 - 5);
            const int32_t a[3] = { span[i], h, dz };
            const int32_t m[3] = { (span[i] + span[i + 1]) / 2, h - UP(7 + k), dz };
            const int32_t b[3] = { span[i + 1], h, dz };
            gfx_tri(a, m, m);
            gfx_tri(m, b, b);
        }
    gfx_alpha(31, 0);
}

static bool near_cam(int32_t x, int first, int last)
{
    return x > U(first - 2) && x < U(last + 2);
}

void world_draw(const World *w)
{
    tint = w->night ? RGB15(14, 14, 24) : WHITE;
    gfx_alpha(31, 0);

    int center = w->player.x / ONE;
    center = center < 10 ? 10 : center > 22 ? 22 : center;
    int first = (center - 12) & ~3, last = first + 28;

    draw_ground(w, first, last);
    for (unsigned i = 0; i < sizeof(houses) / sizeof(houses[0]); i++)
    {
        const House *h = &houses[i];
        if (h->x + h->modules * 2 > first && h->x < last)
            draw_house(w, h);
    }
    // parets extremes, més enllà del mapa
    gfx_tex(TEX_SIDE_MINT, tint);
    if (first < 0)
        gfx_front(U(first), 0, 0, UP(64), FACE_Z, 0, 0, -first * 16, 64);
    if (last > 32)
        gfx_front(U(32), U(last), 0, UP(64), FACE_Z, 0, 0, (last - 32) * 16, 64);

    draw_lantern_string(w, U(10), U(16), U(4.9));
    draw_lantern_string(w, U(26), U(31), U(4.9));

    gfx_tex(TEX_FLAG, tint);
    gfx_front(U(4.5), U(4.5) + PX(16), UP(56), UP(68), U(4.1), 0, 0, 16, 12);

    static const int32_t plants[] = { U(2.7), U(5.6), U(9.6), U(20.5), U(27.6), U(29.3) };
    for (int i = 0; i < 6; i++)
        if (near_cam(plants[i], first, last))
            gfx_billboard(TEX_PLANT, plants[i], -UP(1), U(4.3), false, tint);

    gfx_billboard((w->frame / 40) % 2 ? TEX_CAT_1 : TEX_CAT_0, CAT_X, -UP(1), CAT_Z,
                  false, tint);

    // tauleta i tamborets de plàstic
    gfx_box(U(12.05), U(12.85), UP(8), UP(10), U(5.15), U(5.65), lit(COL_METAL));
    gfx_box(U(12.4), U(12.5), 0, UP(8), U(5.35), U(5.45), lit(COL_METAL_DK));
    draw_stool(U(11.55), U(5.45), COL_RED);
    draw_stool(U(13.25), U(5.35), COL_BLUE_SH);
    draw_stool(U(12.5), U(6.0), COL_RED);

    draw_pho_cart(w);
    shadow(VENDOR_X, VENDOR_Z, U(0.5));
    gfx_billboard((w->frame % 150) < 6 ? TEX_VENDOR_1 : TEX_VENDOR_0, VENDOR_X, -UP(1),
                  VENDOR_Z, false, tint);

    draw_poles();
    if (near_cam(U(4.2), first, last))
        draw_tree(U(4.2), U(6.4));
    if (near_cam(U(27), first, last))
        draw_tree(U(27), U(6.4));

    // bancs i jardineres vora el llac
    for (int x = first + 3; x < last; x += 8)
    {
        gfx_box(U(x), U(x + 1.6), UP(4), UP(6), U(12.2), U(12.6), lit(COL_WOOD));
        gfx_box(U(x), U(x + 1.6), UP(9), UP(13), U(12.6), U(12.65), lit(COL_WOOD));
        gfx_billboard(TEX_PLANT, U(x + 3), 0, U(12.7), false, tint);
    }

    u16 people = w->night ? RGB15(22, 21, 27) : WHITE;
    draw_actor(&w->friend_, TEX_P2_DOWN_0, people);
    draw_actor(&w->player, TEX_P1_DOWN_0, people);

    for (int i = 0; i < MOTO_COUNT; i++)
    {
        const Moto *m = &w->motos[i];
        if (!near_cam(m->x, first, last))
            continue;
        int anim = m->braking ? 0 : (w->frame / 4) & 1;
        shadow(m->x, m->z, U(1.0));
        gfx_billboard((m->color ? TEX_MOTO1_0 : TEX_MOTO0_0) + anim, m->x, -UP(1), m->z,
                      m->speed < 0, people);
        if (w->night)  // far
        {
            int dir = m->speed > 0 ? 1 : -1;
            const int32_t a[3] = { m->x + dir * PX(13), UP(12), m->z + U(0.05) };
            const int32_t b[3] = { m->x + dir * PX(52), UP(1), m->z - U(0.4) };
            const int32_t c[3] = { m->x + dir * PX(52), UP(1), m->z + U(0.4) };
            gfx_alpha(6, 12 + i);
            gfx_flat(RGB15(31, 29, 14));
            gfx_tri(a, b, c);
            gfx_alpha(31, 0);
        }
    }
}
