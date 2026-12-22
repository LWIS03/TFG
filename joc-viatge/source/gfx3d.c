#include "gfx3d.h"

// Els vèrtexs de la DS només arriben a ±8: es dibuixa relatiu a la càmera i a
// escala 1/4 (±32 caselles al voltant del punt que es mira).
static int32_t cam_x, cam_z;
static int tex_name[TEX_COUNT];

void gfx_init(void)
{
    videoSetMode(MODE_5_3D);
    vramSetBankA(VRAM_A_TEXTURE);
    vramSetBankB(VRAM_B_TEXTURE);
    vramSetBankF(VRAM_F_TEX_PALETTE);

    glInit();
    glEnable(GL_TEXTURE_2D);
    glEnable(GL_BLEND);
    glEnable(GL_ANTIALIAS);
    glClearPolyID(63);
    glClearDepth(GL_MAX_DEPTH);
    glViewport(0, 0, 255, 191);

    glGenTextures(TEX_COUNT, tex_name);
    for (int i = 0; i < TEX_COUNT; i++)
    {
        glBindTexture(GL_TEXTURE_2D, tex_name[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB256, textures[i].w, textures[i].h, 0,
                     TEXGEN_TEXCOORD | GL_TEXTURE_WRAP_S | GL_TEXTURE_WRAP_T |
                     GL_TEXTURE_COLOR0_TRANSPARENT, textures[i].data);
        if (i == 0)
            glColorTableEXT(GL_TEXTURE_2D, 0, 256, 0, 0, master_palette);
        else
            glAssignColorTable(GL_TEXTURE_2D, tex_name[0]);
    }
}

void gfx_begin(int32_t x, int32_t z)
{
    // S'arrodoneix a píxels sencers perquè els sprites no tremolin.
    cam_x = x & ~255;
    cam_z = (z / 383) * 383;

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluPerspective(30, 256.0f / 192.0f, 0.5f, 20.0f);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    // Distància 22,4 caselles, inclinació 42º (dividit per 4).
    gluLookAt(0.0f, 3.746f, 4.160f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f);
}

void gfx_end(void)
{
    glFlush(0);
}

u16 gfx_shade(u16 c, int percent)
{
    int r = (c & 31) * percent / 100;
    int g = ((c >> 5) & 31) * percent / 100;
    int b = ((c >> 10) & 31) * percent / 100;
    return RGB15(r > 31 ? 31 : r, g > 31 ? 31 : g, b > 31 ? 31 : b);
}

void gfx_tex(int tex, u16 color)
{
    glBindTexture(GL_TEXTURE_2D, tex_name[tex]);
    glColor(color);
}

void gfx_flat(u16 color)
{
    glBindTexture(GL_TEXTURE_2D, 0);
    glColor(color);
}

void gfx_alpha(int alpha, int poly_id)
{
    glPolyFmt(POLY_ALPHA(alpha) | POLY_CULL_NONE | POLY_ID(poly_id));
}

static inline void vertex(int32_t x, int32_t y, int32_t z)
{
    glVertex3v16((x - cam_x) >> 2, y >> 2, (z - cam_z) >> 2);
}

void gfx_quad(const int32_t v[4][3], int u0, int v0, int u1, int v1)
{
    const int uv[4][2] = { { u0, v0 }, { u0, v1 }, { u1, v1 }, { u1, v0 } };

    glBegin(GL_QUADS);
    for (int i = 0; i < 4; i++)
    {
        glTexCoord2t16(inttot16(uv[i][0]), inttot16(uv[i][1]));
        vertex(v[i][0], v[i][1], v[i][2]);
    }
    glEnd();
}

void gfx_floor(int32_t x0, int32_t z0, int32_t x1, int32_t z1, int32_t y,
               int u0, int v0, int u1, int v1)
{
    const int32_t v[4][3] = { { x0, y, z0 }, { x0, y, z1 }, { x1, y, z1 }, { x1, y, z0 } };
    gfx_quad(v, u0, v0, u1, v1);
}

void gfx_front(int32_t x0, int32_t x1, int32_t y0, int32_t y1, int32_t z,
               int u0, int v0, int u1, int v1)
{
    const int32_t v[4][3] = { { x0, y1, z }, { x0, y0, z }, { x1, y0, z }, { x1, y1, z } };
    gfx_quad(v, u0, v0, u1, v1);
}

void gfx_side(int32_t x, int32_t z0, int32_t z1, int32_t y0, int32_t y1,
              int u1, int v1)
{
    const int32_t v[4][3] = { { x, y1, z0 }, { x, y0, z0 }, { x, y0, z1 }, { x, y1, z1 } };
    gfx_quad(v, 0, 0, u1, v1);
}

void gfx_billboard(int tex, int32_t x, int32_t y, int32_t z, bool flip, u16 color)
{
    int w = textures[tex].w, h = textures[tex].h;

    gfx_tex(tex, color);
    gfx_front(x - PX(w) / 2, x + PX(w) / 2, y, y + UP(h), z,
              flip ? w : 0, 0, flip ? 0 : w, h);
}

void gfx_box(int32_t x0, int32_t x1, int32_t y0, int32_t y1, int32_t z0, int32_t z1,
             u16 color)
{
    gfx_flat(color);                                  // davant
    gfx_front(x0, x1, y0, y1, z1, 0, 0, 0, 0);
    gfx_flat(gfx_shade(color, 118));                  // sobre
    gfx_floor(x0, z0, x1, z1, y1, 0, 0, 0, 0);
    gfx_flat(gfx_shade(color, 70));                   // costats
    gfx_side(x0, z0, z1, y0, y1, 0, 0);
    gfx_side(x1, z0, z1, y0, y1, 0, 0);
}

void gfx_tri(const int32_t a[3], const int32_t b[3], const int32_t c[3])
{
    glBegin(GL_TRIANGLES);
    vertex(a[0], a[1], a[2]);
    vertex(b[0], b[1], b[2]);
    vertex(c[0], c[1], c[2]);
    glEnd();
}
