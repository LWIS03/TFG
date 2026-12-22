// Jardí d'un temple: gespa, boscos, un desnivell amb escales, estany i arrossar.
// És una zona inventada per provar l'estil, no un lloc del viatge.
#include "scene.h"

#define tint scene_tint
#define pal scene_pal
#define lit scene_lit

// T arbre   P palmera   . gespa   , flors   = camí   ~ estany   R arrossar
// # temple  X cartell
#define MAP_W 32
#define MAP_D 24
static const char map[MAP_D][MAP_W + 1] = {
    "TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT",  // 0
    "TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT",
    "TTTTTTTTTTT..........TTTTTTTTTTT",
    "TTTTTTTTTTT.########.TTTTTTTTTTT",
    "TTTTTTTTTT..########..TTTTTTTTTT",  // 4
    "TTTTTTTTTT..########..TTTTTTTTTT",
    "TTTTTTTTT,,.########.,,TTTTTTTTT",
    "TTTTTTTTT,,....==....,,TTTTTTTTT",
    "TTTTTTTTT.X....==......TTTTTTTTT",  // 8
    "TTTTTTTTT......==....,,TTTTTTTTT",
    "TTTTTTTT.,,....==.......TTTTTTTT",
    "TTTTTT.........==.........TTTTTT",  // 11: a partir d'aquí, la part baixa
    "TTTTTT.........==.........TTTTTT",
    "TTTTTT..,,.....==....RRRR.TTTTTT",
    "TTTTTT.~~~~....==....RRRR.TTTTTT",
    "TTTTTT.~~~~~.======..RRRR.TTTTTT",
    "TTTTTT.~~~~~.======..RRRR.TTTTTT",  // 16
    "TTTTTT..~~~....==....RRRR.TTTTTT",
    "TTTTTTP........==........PTTTTTT",
    "TTTTTT..,,.....==.....,,..TTTTTT",
    "TTTTTTTP.......==.......PTTTTTTT",  // 20
    "TTTTTTTTTTTT...==...TTTTTTTTTTTT",
    "TTTTTTTTTTTTTTT==TTTTTTTTTTTTTTT",
    "TTTTTTTTTTTTTTT==TTTTTTTTTTTTTTT",
};

#define HIGH UP(24)        // alçada de la terrassa
#define CLIFF_ROW 11       // a partir d'aquesta fila el terreny és baix
#define CLIFF_Z U(CLIFF_ROW)
#define STAIR_X0 U(15)
#define STAIR_X1 U(17)
#define STAIR_Z1 U(12.5)   // peu de l'escala

static char tile(int x, int z)
{
    if (x < 0 || x >= MAP_W || z < 0 || z >= MAP_D)
        return (z >= MAP_D - 3 && (x == 15 || x == 16)) ? '=' : 'T';
    return map[z][x];
}

// --------------------------------------------------------------- col·lisions
static const int solids[][4] = {
    RECT(11.6, 2.5, 20.4, 6.8),    // temple
    RECT(12.6, 7.3, 13.4, 7.9),    // fanals de pedra
    RECT(18.6, 7.3, 19.4, 7.9),
    RECT(0, 10.7, 15.0, 11.3),     // desnivell
    RECT(17.0, 10.7, 32, 11.3),
    RECT(14.5, 11.0, 15.0, 12.6),  // vores de l'escala
    RECT(17.0, 11.0, 17.5, 12.6),
    RECT(19.1, 13.2, 19.9, 13.9),  // jardiner
};

static bool solid_tile(char c)
{
    return c == 'T' || c == 'P' || c == '~' || c == 'R' || c == 'X' || c == '#';
}

bool park_walkable(int32_t x, int32_t z)
{
    if (x < U(1) || x > U(31) || z < U(2) || z > U(23))
        return false;
    // Fora del camí no es baixa del tot: els arbres del sud taparien els viatgers.
    if (z > U(20.1) && (x < U(15.2) || x > U(16.8)))
        return false;
    const int32_t rx = U(0.25), rz = U(0.12);
    for (int i = 0; i < 4; i++)
        if (solid_tile(tile((x + (i & 1 ? rx : -rx)) / ONE, (z + (i & 2 ? rz : -rz)) / ONE)))
            return false;
    return !scene_hits(solids, sizeof(solids) / sizeof(solids[0]), x, z);
}

int32_t park_height(int32_t x, int32_t z)
{
    if (z < CLIFF_Z)
        return HIGH;
    if (x >= STAIR_X0 && x < STAIR_X1 && z < STAIR_Z1)
        return HIGH * (STAIR_Z1 - z) / (STAIR_Z1 - CLIFF_Z);
    return 0;
}

// --------------------------------------------------------------------- terra
// Quins veïns són del mateix terreny: 1=N 2=E 4=S 8=O (per triar la vora).
static int neighbours(int x, int z, char c)
{
    return (tile(x, z - 1) == c) | (tile(x + 1, z) == c) << 1 |
           (tile(x, z + 1) == c) << 2 | (tile(x - 1, z) == c) << 3;
}

static int ground_tex(int x, int z)
{
    switch (tile(x, z))
    {
        case '=': return TEX_PATH_0 + neighbours(x, z, '=');
        case '~': return TEX_POND_0 + neighbours(x, z, '~');
        case 'R': return TEX_PADDY_0 + neighbours(x, z, 'R');
        case ',': return TEX_FLOWERS;
        case 'T':
        case 'P': return TEX_GRASS_SHADE;
        default:  return ((z * 7 + (x >> 2) * 3) & 3) == 0 ? TEX_GRASS_1 : TEX_GRASS_0;
    }
}

static void draw_ground(int x0, int x1, int z0, int z1)
{
    for (int z = z0; z < z1; z++)
    {
        int32_t y = z < CLIFF_ROW ? HIGH : 0;
        for (int x = x0, n; x < x1; x += n)
        {
            // Les caselles iguals seguides es dibuixen amb un sol polígon.
            int tex = ground_tex(x, z);
            for (n = 1; x + n < x1 && ground_tex(x + n, z) == tex; n++)
                ;
            gfx_tex(tex, tint);
            gfx_floor(U(x), U(z), U(x + n), U(z + 1), y, 0, 0, 16 * n, 16);
        }
    }
}

static void draw_cliff(int x0, int x1)
{
    gfx_tex(TEX_CLIFF, tint);
    for (int x = x0; x < x1; x++)
        if (x != 15 && x != 16)
        {
            int u = (x & 1) * 16;
            gfx_front(U(x), U(x + 1), 0, HIGH, CLIFF_Z, u, 0, u + 16, 24);
        }
    // ombra al peu de la paret
    gfx_alpha(8, 2);
    gfx_flat(RGB15(3, 3, 8));
    gfx_floor(U(x0), CLIFF_Z, U(15), CLIFF_Z + U(0.4), U(0.02), 0, 0, 0, 0);
    gfx_floor(U(17), CLIFF_Z, U(x1), CLIFF_Z + U(0.4), U(0.02), 0, 0, 0, 0);
    gfx_alpha(31, 0);
}

static void draw_stairs(void)
{
    u16 stone = scene_lit(COL_CURB);
    gfx_flat(stone);  // tapa l'escletxa entre la terrassa i el primer graó
    gfx_front(STAIR_X0, STAIR_X1, HIGH * 3 / 4, HIGH, CLIFF_Z, 0, 0, 0, 0);
    for (int i = 0; i < 4; i++)
    {
        int32_t z = CLIFF_Z + i * U(0.375);
        gfx_box(STAIR_X0, STAIR_X1, 0, HIGH * (7 - 2 * i) / 8, z, z + U(0.375), stone);
    }
    u16 post = lit(COL_PAVE_DK);
    for (int i = 0; i < 2; i++)
    {
        int32_t x = i ? U(17.15) : U(14.85);
        gfx_box(x - PX(3), x + PX(3), 0, HIGH + UP(6), U(10.9), U(11.3), post);
        gfx_box(x - PX(3), x + PX(3), 0, UP(9), U(12.2), U(12.6), post);
    }
}

// -------------------------------------------------------------------- temple
static u16 gold(const World *w)
{
    return w->night ? gfx_shade(pal(COL_YELLOW_DK), 90) : lit(COL_YELLOW);
}

// Teulada de quatre vessants amb les puntes aixecades.
static void draw_roof(const World *w, int32_t x0, int32_t x1, int32_t zb, int32_t ztop,
                      int32_t zf, int32_t y0, int32_t y1, int32_t inset)
{
    const int32_t a = x0 + inset, b = x1 - inset;

    const int32_t front[4][3] = { { a, y1, ztop }, { x0, y0, zf }, { x1, y0, zf },
                                  { b, y1, ztop } };
    gfx_tex(TEX_TEMPLE_ROOF, tint);
    gfx_quad(front, 0, 0, (x1 - x0) / 256, 32);

    const int32_t left[4][3] = { { a, y1, zb }, { x0, y0, zb }, { x0, y0, zf },
                                 { a, y1, ztop } };
    const int32_t right[4][3] = { { b, y1, ztop }, { x1, y0, zf }, { x1, y0, zb },
                                  { b, y1, zb } };
    gfx_tex(TEX_TEMPLE_ROOF, gfx_shade(tint, 72));
    gfx_quad(left, 0, 0, 48, 32);
    gfx_quad(right, 0, 0, 48, 32);
    gfx_tex(TEX_TEMPLE_ROOF, gfx_shade(tint, 85));
    gfx_floor(a, zb, b, ztop, y1, 0, 0, (b - a) / 256, (ztop - zb) / 256);

    // carener i ràfec daurats
    gfx_box(a - PX(2), b + PX(2), y1, y1 + UP(3), ztop - U(0.2), ztop, gold(w));
    gfx_flat(gold(w));
    gfx_front(x0, x1, y0 - UP(3), y0, zf, 0, 0, 0, 0);
    for (int s = -1; s <= 1; s += 2)
    {
        int32_t x = s < 0 ? x0 : x1;
        const int32_t tip[3] = { x + s * PX(11), y0 + UP(9), zf };
        const int32_t p[3] = { x, y0 - UP(3), zf };
        const int32_t q[3] = { x - s * PX(8), y0 + UP(1), zf };
        gfx_tri(tip, p, q);
        const int32_t r[3] = { b + (s < 0 ? a - b : 0), y1 + UP(3), ztop };
        const int32_t t[3] = { r[0] + s * PX(5), y1 + UP(10), ztop };
        const int32_t u[3] = { r[0] - s * PX(5), y1 + UP(3), ztop };
        gfx_tri(t, r, u);
    }
}

static void draw_temple(const World *w)
{
    u16 warm = w->night ? RGB15(31, 27, 20) : tint;

    // basament i graons
    gfx_box(U(11.6), U(20.4), HIGH, HIGH + UP(5), U(3.0), U(6.6), lit(COL_CURB));
    gfx_box(U(14.6), U(17.4), HIGH, HIGH + UP(3), U(6.6), U(7.1), lit(COL_CURB));

    const int32_t floor = HIGH + UP(5), top = floor + UP(22);
    static const int16_t walls[4] = { TEX_TEMPLE_WALL, TEX_TEMPLE_DOOR,
                                      TEX_TEMPLE_DOOR, TEX_TEMPLE_WALL };
    for (int i = 0; i < 4; i++)
    {
        gfx_tex(walls[i], warm);
        gfx_front(U(12) + U(2) * i, U(14) + U(2) * i, floor, top, U(5.6), 0, 0, 32, 32);
    }
    gfx_tex(TEX_TEMPLE_WALL, gfx_shade(tint, 75));
    gfx_side(U(12), U(3.4), U(5.6), floor, top, 48, 32);
    gfx_side(U(20), U(3.4), U(5.6), floor, top, 48, 32);

    static const int32_t columns[4] = { U(12.2), U(13.9), U(18.1), U(19.8) };
    for (int i = 0; i < 4; i++)
    {
        gfx_box(columns[i] - PX(2), columns[i] + PX(2), floor, top, U(6.2), U(6.45),
                lit(COL_RED));
        gfx_box(columns[i] - PX(3), columns[i] + PX(3), floor, floor + UP(3), U(6.15),
                U(6.5), lit(COL_METAL));
    }

    draw_roof(w, U(11), U(21), U(3.2), U(4.9), U(6.9), top, top + UP(9), PX(20));

    // pis de dalt
    const int32_t f2 = top + UP(7), t2 = f2 + UP(6);
    gfx_box(U(13.2), U(18.8), f2, t2, U(3.4), U(4.8), lit(COL_RED_DK));
    draw_roof(w, U(12.2), U(19.8), U(2.8), U(3.6), U(5.3), t2, t2 + UP(5), PX(22));

    // escut: un lotus daurat sobre fons vermell
    const int32_t cy = f2 + UP(2);
    for (int i = 0; i < 2; i++)
    {
        int32_t rx = i ? PX(3) : PX(7), ry = i ? UP(2) : UP(5), z = U(5.42) + i * PX(1);
        const int32_t d[4][3] = { { U(16), cy + ry, z }, { U(16) - rx, cy, z },
                                  { U(16), cy - ry, z }, { U(16) + rx, cy, z } };
        gfx_flat(i ? lit(COL_RED) : gold(w));
        gfx_quad(d, 0, 0, 0, 0);
    }

    // fanalets a banda i banda de la porta
    for (int i = 0; i < 2; i++)
        gfx_billboard(TEX_LANTERN_RED, i ? U(17.95) : U(14.05), floor + UP(9), U(6.6),
                      false, w->night ? WHITE : tint);
}

static void draw_stone_lantern(const World *w, int32_t x)
{
    int32_t z = U(7.6);
    scene_shadow(x, HIGH + U(0.02), z, U(0.5));
    gfx_box(x - PX(5), x + PX(5), HIGH, HIGH + UP(3), z - U(0.25), z + U(0.25),
            lit(COL_METAL_DK));
    gfx_box(x - PX(2), x + PX(2), HIGH + UP(3), HIGH + UP(9), z - U(0.1), z + U(0.1),
            lit(COL_METAL));
    gfx_box(x - PX(5), x + PX(5), HIGH + UP(9), HIGH + UP(16), z - U(0.2), z + U(0.2),
            lit(COL_METAL));
    gfx_flat(w->night ? pal(COL_YELLOW) : lit(COL_OUTLINE));  // finestreta
    gfx_front(x - PX(2), x + PX(2), HIGH + UP(10), HIGH + UP(14), z + U(0.21),
              0, 0, 0, 0);
    gfx_box(x - PX(8), x + PX(8), HIGH + UP(16), HIGH + UP(19), z - U(0.4), z + U(0.4),
            lit(COL_METAL_DK));
    gfx_box(x - PX(2), x + PX(2), HIGH + UP(19), HIGH + UP(22), z - U(0.1), z + U(0.1),
            lit(COL_METAL_DK));
}

// ------------------------------------------------------------------ vegetació
static void draw_forest(int x0, int x1, int z0, int z1)
{
    for (int z = z0; z < z1; z++)
    {
        int32_t y = z < CLIFF_ROW ? HIGH : 0;
        for (int x = x0; x < x1; x++)
        {
            char c = tile(x, z);
            if (c == 'P')
            {
                scene_shadow(U(x) + ONE / 2, y + U(0.02), U(z) + U(0.7), U(0.7));
                gfx_billboard(TEX_PALM, U(x) + ONE / 2, y - UP(1), U(z) + U(0.7), x > 16,
                              tint);
            }
            // Arbres al portell: una casella de cada dues, en files alternes.
            else if (c == 'T' && !(z & 1) && !((x + (z >> 1)) & 1) &&
                     tile(x - 1, z) != '=' && tile(x + 1, z) != '=')
                gfx_billboard(TEX_TREE, U(x) + ONE / 2, y - UP(2), U(z) + U(0.9), false,
                              tint);
        }
    }
}

void park_draw(const World *w, int32_t cx, int32_t cz)
{
    int x0 = cx / ONE - 12, x1 = x0 + 25;
    int z0 = cz / ONE - 10, z1 = cz / ONE + 10;

    draw_ground(x0, x1, z0, z1);
    draw_cliff(x0, x1);
    draw_stairs();
    draw_temple(w);
    draw_stone_lantern(w, U(13));
    draw_stone_lantern(w, U(19));
    draw_forest(x0, x1, z0, z1);

    // cartell
    scene_shadow(SIGN_X, HIGH + U(0.02), SIGN_Z, U(0.45));
    gfx_billboard(TEX_SIGNPOST, SIGN_X, HIGH - UP(1), SIGN_Z, false, tint);

    // lotus i reflexos a l'estany
    static const struct { int16_t x, z; } lotus[] = {
        { 130, 230 }, { 165, 252 }, { 118, 260 } };
    gfx_tex(TEX_LOTUS, tint);
    for (int i = 0; i < 3; i++)
        gfx_floor(PX(lotus[i].x), PX(lotus[i].z), PX(lotus[i].x + 16),
                  PX(lotus[i].z + 16), U(0.03), 0, 0, 16, 16);
    gfx_flat(w->night ? RGB15(20, 22, 28) : WHITE);
    for (int i = 0; i < 4; i++)
    {
        int t = (w->frame / 6 + i * 9) % 36;
        if (t < 6)
        {
            int32_t x = U(8) + PX((i * 37) % 56), z = U(14.6) + PX((i * 23) % 40);
            gfx_floor(x, z, x + PX(2 + t % 3), z + PX(1), U(0.03), 0, 0, 0, 0);
        }
    }

    // el búfal, amb les potes dins l'aigua, i el jardiner
    gfx_billboard(TEX_BUFFALO, BUFFALO_X, -UP(4) + ((w->frame / 60) & 1) * UP(1),
                  BUFFALO_Z, false, tint);
    scene_shadow(GARDENER_X, U(0.02), GARDENER_Z, U(0.5));
    gfx_billboard(TEX_GARDENER, GARDENER_X, -UP(1), GARDENER_Z, false, tint);
}
