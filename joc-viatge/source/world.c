// Estat comú: viatgers, moviment, col·lisions, càmera i canvi d'escenari.
#include <stdlib.h>
#include "scene.h"

u16 scene_tint;

// ---------------------------------------------------------------- col·lisions
bool scene_hits(const int (*solids)[4], int count, int32_t x, int32_t z)
{
    const int32_t r = U(0.28);
    for (int i = 0; i < count; i++)
    {
        if (x + r > solids[i][0] * 256 && x - r < solids[i][2] * 256 &&
            z + r / 2 > solids[i][1] * 256 && z - r / 2 < solids[i][3] * 256)
            return true;
    }
    return false;
}

static bool walkable(const World *w, int32_t x, int32_t z)
{
    return w->zone == ZONE_PARK ? park_walkable(x, z) : street_walkable(x, z);
}

static int32_t height(const World *w, const Actor *a)
{
    return w->zone == ZONE_PARK ? park_height(a->x, a->z) : 0;
}

// ------------------------------------------------------------------ moviment
#define TRAIL 26
static int32_t trail[TRAIL][2];
static int trail_pos;

static void place(World *w, int32_t x, int32_t z, int32_t fx, int dir)
{
    w->player = (Actor){ x, z, dir, 0 };
    w->friend_ = (Actor){ fx, z, dir, 0 };
    for (int i = 0; i < TRAIL; i++)
    {
        trail[i][0] = fx + (x - fx) * i / TRAIL;
        trail[i][1] = z;
    }
    trail_pos = 0;
}

void world_enter(World *w, int zone)
{
    w->zone = zone;
    if (zone == ZONE_STREET)
        place(w, U(15.9), U(6.9), U(14.4), DIR_DOWN);
    else
        place(w, U(16.4), U(21.2), U(15.3), DIR_UP);
}

int world_exit(const World *w)
{
    if (w->zone == ZONE_PARK)
        return w->player.z > U(22.4) ? ZONE_STREET : -1;
    return w->player.x > U(29.3) || w->player.x < U(2.7) ? ZONE_PARK : -1;
}

void world_init(World *w)
{
    *w = (World){ 0 };
    w->zone = ZONE_PARK;
    place(w, U(16.5), U(8.4), U(15.0), DIR_DOWN);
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

    face(p, dx * 2, dz);
    bool moved = false;
    if (dx && walkable(w, p->x + dx * speed, p->z))
    {
        p->x += dx * speed;
        moved = true;
    }
    if (dz && walkable(w, p->x, p->z + dz * speed))
    {
        p->z += dz * speed;
        moved = true;
    }
    // Anant amunt o avall a prop de l'escala, rellisca cap al mig en lloc de
    // quedar-se encallat a la vora.
    int32_t off = U(16) - p->x;
    if (!moved && !dx && w->zone == ZONE_PARK && abs(off) < U(2) && abs(off) > speed &&
        abs(p->z - U(11.5)) < U(1.6))
    {
        int32_t step = off > 0 ? speed : -speed;
        if (walkable(w, p->x + step, p->z))
        {
            p->x += step;
            moved = true;
        }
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
    if (w->zone != ZONE_STREET)
        return;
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

// ------------------------------------------------------------------- càmera
static int32_t clamp(int32_t v, int32_t lo, int32_t hi)
{
    return v < lo ? lo : v > hi ? hi : v;
}

void world_camera(const World *w, int32_t *cx, int32_t *cz)
{
    int32_t x = w->player.x, z = w->player.z - U(1.1);
    if (w->zone == ZONE_PARK)
    {
        // Pujar a la terrassa desplaça la mirada: y / tan(52º). I a prop del
        // temple es mira una mica més amunt perquè se'n vegi la teulada.
        z -= height(w, &w->player) * 25 / 32;
        z -= clamp((U(11) - w->player.z) * 3 / 5, 0, U(1.8));
        *cx = clamp(x, U(10.5), U(21.5));
        *cz = clamp(z, U(3.8), U(19.5));
    }
    else
    {
        *cx = clamp(x, U(9.5), U(22.5));
        *cz = clamp(z, U(5.2), U(8.6));
    }
}

// -------------------------------------------------------------------- dibuix
void world_clear_color(const World *w)
{
    if (w->night)
        glClearColor(4, 4, 10, 31);
    else if (w->zone == ZONE_PARK)
        glClearColor(9, 19, 12, 31);
    else
        glClearColor(21, 27, 30, 31);
}

u16 scene_pal(int color)
{
    return gfx_shade(master_palette[color], 100);
}

u16 scene_lit(int color)
{
    u16 c = scene_pal(color);
    int r = (c & 31) * (scene_tint & 31) / 31;
    int g = ((c >> 5) & 31) * ((scene_tint >> 5) & 31) / 31;
    int b = ((c >> 10) & 31) * ((scene_tint >> 10) & 31) / 31;
    return RGB15(r, g, b);
}

// Ombra rodona i suau sota els peus: tres quads amb el mateix ID no se sumen.
void scene_shadow(int32_t x, int32_t y, int32_t z, int32_t rx)
{
    static const int16_t ring[8][2] = {
        { 256, 0 }, { 181, 181 }, { 0, 256 }, { -181, 181 },
        { -256, 0 }, { -181, -181 }, { 0, -256 }, { 181, -181 } };
    static const uint8_t quads[3][4] = { { 0, 1, 2, 3 }, { 0, 3, 4, 7 }, { 4, 5, 6, 7 } };
    int32_t rz = rx * 5 / 8;

    gfx_alpha(10, 1);
    gfx_flat(RGB15(3, 3, 8));
    for (int q = 0; q < 3; q++)
    {
        int32_t v[4][3];
        for (int i = 0; i < 4; i++)
        {
            const int16_t *p = ring[quads[q][i]];
            v[i][0] = x + p[0] * rx / 256;
            v[i][1] = y;
            v[i][2] = z + p[1] * rz / 256;
        }
        gfx_quad(v, 0, 0, 0, 0);
    }
    gfx_alpha(31, 0);
}

static void draw_actor(const World *w, const Actor *a, int first_tex, u16 color)
{
    static const int cycle[4] = { 1, 0, 2, 0 };
    int frame = a->walk ? cycle[(a->walk / 8) & 3] : 0;
    int view = a->dir == DIR_DOWN ? 0 : a->dir == DIR_UP ? 3 : 6;
    int32_t y = height(w, a);

    scene_shadow(a->x, y + U(0.03), a->z, U(0.55));
    gfx_billboard(first_tex + view + frame, a->x, y - UP(1), a->z, a->dir == DIR_LEFT,
                  color);
}

void world_draw(const World *w, int32_t cx, int32_t cz)
{
    scene_tint = w->night ? RGB15(14, 14, 24) : WHITE;
    gfx_alpha(31, 0);

    if (w->zone == ZONE_PARK)
        park_draw(w, cx, cz);
    else
        street_draw(w, cx);

    u16 people = w->night ? RGB15(22, 21, 27) : WHITE;
    draw_actor(w, &w->friend_, TEX_P2_DOWN_0, people);
    draw_actor(w, &w->player, TEX_P1_DOWN_0, people);
}
