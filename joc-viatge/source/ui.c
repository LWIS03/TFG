#include <stdio.h>
#include <string.h>
#include "assets.h"
#include "ui.h"

Photo album[PHOTO_SLOTS];

static u8 top[256 * 192] __attribute__((aligned(32)));
static u16 bottom[256 * 192] __attribute__((aligned(32)));
static bool top_dirty, bottom_dirty;
static int bg_top, bg_bottom;

void ui_init(void)
{
    vramSetBankE(VRAM_E_MAIN_BG);
    bg_top = bgInit(3, BgType_Bmp8, BgSize_B8_256x256, 0, 0);
    bgSetPriority(bg_top, 0);  // per davant del 3D
    bgSetPriority(0, 1);
    bgUpdate();
    for (int i = 0; i < 256; i++)
        BG_PALETTE[i] = master_palette[i];

    videoSetModeSub(MODE_5_2D);
    vramSetBankC(VRAM_C_SUB_BG);
    bg_bottom = bgInitSub(3, BgType_Bmp16, BgSize_B16_256x256, 0, 0);
    top_dirty = bottom_dirty = true;
}

void ui_present(void)
{
    if (top_dirty)
    {
        DC_FlushRange(top, sizeof(top));
        dmaCopy(top, bgGetGfxPtr(bg_top), sizeof(top));
        top_dirty = false;
    }
    if (bottom_dirty)
    {
        DC_FlushRange(bottom, sizeof(bottom));
        dmaCopy(bottom, bgGetGfxPtr(bg_bottom), sizeof(bottom));
        bottom_dirty = false;
    }
}

// ------------------------------------------------------------- primitives
typedef struct {
    u8 *p8;    // pantalla de dalt: índexs de la paleta
    u16 *p16;  // pantalla de baix: color directe
} Canvas;

static const Canvas TOP = { top, NULL };
static const Canvas BOT = { NULL, bottom };

static void fill(Canvas c, int x, int y, int w, int h, int col)
{
    // Retallat una sola vegada i per files: ha de cabre en un fotograma.
    if (x < 0)
    {
        w += x;
        x = 0;
    }
    if (y < 0)
    {
        h += y;
        y = 0;
    }
    if (x + w > 256)
        w = 256 - x;
    if (y + h > 192)
        h = 192 - y;
    if (w <= 0)
        return;
    for (int j = y; j < y + h; j++)
    {
        if (c.p8)
            memset(c.p8 + j * 256 + x, col, w);
        else
            for (int i = 0; i < w; i++)
                c.p16[j * 256 + x + i] = master_palette[col] | BIT(15);
    }
}

static void panel(Canvas c, int x, int y, int w, int h, int bg, int edge)
{
    fill(c, x + 1, y, w - 2, h, edge);
    fill(c, x, y + 1, w, h - 2, edge);
    fill(c, x + 1, y + 1, w - 2, h - 2, bg);
}

// ------------------------------------------------------------------ text
static uint32_t utf8_next(const char **s)
{
    const uint8_t *p = (const uint8_t *)*s;
    uint32_t c = *p++;
    if (c >= 0xE0)
    {
        c = (c & 15) << 12 | (p[0] & 63) << 6 | (p[1] & 63);
        p += 2;
    }
    else if (c >= 0xC0)
    {
        c = (c & 31) << 6 | (p[0] & 63);
        p += 1;
    }
    *s = (const char *)p;
    return c;
}

static const Glyph *glyph(uint32_t code)
{
    int lo = 0, hi = font_glyph_count - 1;
    while (lo <= hi)
    {
        int mid = (lo + hi) / 2;
        if (font_glyphs[mid].code == code)
            return &font_glyphs[mid];
        if (font_glyphs[mid].code < code)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return glyph('?');
}

static int text_width(const char *s, int scale)
{
    int w = 0;
    while (*s)
        w += glyph(utf8_next(&s))->adv * scale;
    return w;
}

// Dibuixa com a molt `max` caràcters; '\n' salta de línia.
static void text_n(Canvas c, int x, int y, const char *s, int col, int scale, int max)
{
    int start = x;
    while (*s && max-- > 0)
    {
        uint32_t code = utf8_next(&s);
        if (code == '\n')
        {
            x = start;
            y += 12 * scale;
            continue;
        }
        const Glyph *g = glyph(code);
        for (int row = 0; row < GLYPH_H; row++)
            for (int bit = 0; bit < 8; bit++)
                if (g->rows[row] >> bit & 1)
                    fill(c, x + (bit - g->first) * scale, y + (row - GLYPH_ABOVE) * scale,
                         scale, scale, col);
        x += g->adv * scale;
    }
}

static void text(Canvas c, int x, int y, const char *s, int col)
{
    text_n(c, x, y, s, col, 1, 1000);
}

static void text_center(Canvas c, int cx, int y, const char *s, int col, int scale)
{
    text_n(c, cx - text_width(s, scale) / 2, y, s, col, scale, 1000);
}

// --------------------------------------------------------- pantalla de dalt
void ui_clear(void)
{
    memset(top, 0, sizeof(top));
    top_dirty = true;
}

void ui_title(bool blink)
{
    ui_clear();
    panel(TOP, 40, 22, 176, 66, COL_CREAM, COL_OUTLINE);
    panel(TOP, 43, 25, 170, 60, COL_CREAM, COL_RED);
    text_center(TOP, 129, 36, "20 DIES", COL_OUTLINE, 3);
    text_center(TOP, 128, 35, "20 DIES", COL_RED, 3);
    text_center(TOP, 128, 70, "Vietnam i Tailàndia", COL_TEAL_DK, 1);
    if (blink)
    {
        const char *s = "Prem A per començar";
        int w = text_width(s, 1) + 14;
        panel(TOP, 128 - w / 2, 164, w, 16, COL_OUTLINE, COL_OUTLINE);
        text_center(TOP, 128, 169, s, COL_WHITE, 1);
    }
}

void ui_banner(const char *place, const char *detail)
{
    int a = text_width(place, 1), b = text_width(detail, 1);
    int w = (a > b ? a : b) + 16;
    panel(TOP, 4, 4, w, 30, COL_WOOD, COL_OUTLINE);
    panel(TOP, 6, 6, w - 4, 26, COL_CREAM, COL_WOOD_DK);
    text(TOP, 12, 11, place, COL_OUTLINE);
    text(TOP, 12, 22, detail, COL_RED_DK);
}

static void portrait(int tex, int x, int y)
{
    // El cap i les espatlles de l'sprite, al doble de mida: primer es busca on
    // comença el dibuix i quin és el seu centre.
    const Tex *t = &textures[tex];
    int top_row = t->h, left = t->w, right = 0;
    for (int j = 0; j < t->h; j++)
        for (int i = 0; i < t->w; i++)
            if (t->data[j * t->w + i])
            {
                top_row = j < top_row ? j : top_row;
                left = i < left ? i : left;
                right = i > right ? i : right;
            }
    int first = (left + right + 1) / 2 - 10;

    for (int j = 0; j < 17 && top_row + j < t->h; j++)
        for (int i = 0; i < 20; i++)
        {
            int u = first + i;
            if (u < 0 || u >= t->w)
                continue;
            int col = t->data[(top_row + j) * t->w + u];
            if (col)
                fill(TOP, x + i * 2, y + j * 2, 2, 2, col);
        }
}

void ui_dialog(int portrait_tex, const char *name, const char *str, int chars, bool arrow)
{
    ui_clear();
    panel(TOP, 4, 136, 248, 52, COL_WHITE, COL_OUTLINE);
    panel(TOP, 6, 138, 244, 48, COL_WHITE, COL_TEAL);
    int w = text_width(name, 1) + 14;
    panel(TOP, 10, 126, w, 15, COL_TEAL_DK, COL_OUTLINE);
    text(TOP, 17, 130, name, COL_WHITE);
    portrait(portrait_tex, 10, 150);
    text_n(TOP, 56, 148, str, COL_OUTLINE, 1, chars);
    if (arrow)
        for (int i = 0; i < 4; i++)
            fill(TOP, 236 + i, 176 + i, 8 - i * 2, 1, COL_RED);
}

void ui_prompt(const char *str)
{
    int w = text_width(str, 1) + 30;
    int x = 252 - w;
    panel(TOP, x, 172, w, 16, COL_CREAM, COL_OUTLINE);
    panel(TOP, x + 3, 174, 12, 12, COL_RED, COL_OUTLINE);
    text(TOP, x + 6, 176, "A", COL_WHITE);
    text(TOP, x + 20, 177, str, COL_OUTLINE);
}

void ui_viewfinder(bool blink)
{
    ui_clear();
    const int x0 = 24, y0 = 20, x1 = 231, y1 = 163;
    for (int s = 0; s < 4; s++)
    {
        int x = s & 1 ? x1 : x0, y = s & 2 ? y1 : y0;
        fill(TOP, s & 1 ? x - 17 : x, y, 18, 2, COL_WHITE);
        fill(TOP, x, s & 2 ? y - 17 : y, 2, 18, COL_WHITE);
    }
    fill(TOP, 122, 92, 12, 1, COL_WHITE);
    fill(TOP, 128, 86, 1, 12, COL_WHITE);
    panel(TOP, 30, 25, 40, 14, COL_OUTLINE, COL_OUTLINE);
    if (blink)
        panel(TOP, 34, 28, 7, 7, COL_RED, COL_RED);
    text(TOP, 44, 29, "FOTO", COL_WHITE);
    panel(TOP, 44, 170, 168, 17, COL_OUTLINE, COL_OUTLINE);
    text_center(TOP, 128, 175, "A o X: disparar    B: sortir", COL_WHITE, 1);
}

// ---------------------------------------------------------- pantalla de baix
static const int slot_x[PHOTO_SLOTS] = { 50, 136, 50, 136 };
static const int slot_y[PHOTO_SLOTS] = { 50, 50, 115, 115 };
#define SLOT_W 70
#define SLOT_H 62

static void thumbnail(int x, int y, const u16 *src)
{
    for (int j = 0; j < 48; j++)
        for (int i = 0; i < 64; i++)
            bottom[(y + j) * 256 + x + i] = src[(j * 4 + 2) * 256 + i * 4 + 2] | BIT(15);
}

void ui_journal(int day)
{
    fill(BOT, 0, 0, 256, 192, COL_CREAM);
    for (int y = 46; y < 192; y += 12)
        fill(BOT, 18, y, 238, 1, COL_PAVE);
    fill(BOT, 0, 0, 14, 192, COL_WOOD);
    fill(BOT, 14, 0, 2, 192, COL_WOOD_DK);
    for (int y = 10; y < 192; y += 18)
        panel(BOT, 9, y, 14, 5, COL_METAL, COL_OUTLINE);

    text_n(BOT, 27, 7, "20 DIES", COL_RED, 2, 100);
    char buf[24];
    snprintf(buf, sizeof(buf), "DIA %d · Hanoi", day);
    text(BOT, 249 - text_width(buf, 1), 10, buf, COL_OUTLINE);

    // línia del viatge: 10 dies a Vietnam i 10 a Tailàndia
    for (int d = 0; d < 20; d++)
    {
        int x = 27 + d * 11 + (d >= 10 ? 4 : 0);
        int col = d + 1 == day ? COL_YELLOW : d < day ? (d < 10 ? COL_RED : COL_TEAL) : COL_PAVE;
        panel(BOT, x, 25, 10, 7, col, COL_OUTLINE);
    }
    text(BOT, 27, 36, "Vietnam", COL_RED_DK);
    text(BOT, 249 - text_width("Tailàndia", 1), 36, "Tailàndia", COL_TEAL_DK);

    int got = 0;
    for (int i = 0; i < PHOTO_SLOTS; i++)
    {
        int x = slot_x[i], y = slot_y[i];
        fill(BOT, x + 2, y + 2, SLOT_W, SLOT_H, COL_PAVE_DK);  // ombra
        panel(BOT, x, y, SLOT_W, SLOT_H, COL_WHITE, COL_OUTLINE);
        if (album[i].taken)
        {
            got++;
            thumbnail(x + 3, y + 3, album[i].pixels);
            text_center(BOT, x + SLOT_W / 2, y + 53, album[i].caption, COL_OUTLINE, 1);
            fill(BOT, x + 26, y - 3, 18, 6, COL_YELLOW);  // cinta adhesiva
        }
        else
        {
            fill(BOT, x + 3, y + 3, 64, 48, COL_PAVE);
            text_center(BOT, x + 35, y + 20, "?", COL_PAVE_DK, 2);
        }
    }
    snprintf(buf, sizeof(buf), "%d/%d", got, PHOTO_SLOTS);
    text_center(BOT, 232, 92, buf, COL_OUTLINE, 2);
    text_center(BOT, 232, 112, "fotos", COL_OUTLINE, 1);

    fill(BOT, 16, 180, 240, 12, COL_OUTLINE);
    text_center(BOT, 136, 183, "A parlar  X foto  Y nit/dia  B córrer", COL_WHITE, 1);
    bottom_dirty = true;
}

void ui_photo_full(const Photo *p)
{
    for (int i = 0; i < 256 * 192; i++)
        bottom[i] = p->pixels[i] | BIT(15);
    int w = text_width(p->caption, 1) + 20;
    panel(BOT, 128 - w / 2, 166, w, 20, COL_WHITE, COL_OUTLINE);
    text_center(BOT, 128, 173, p->caption, COL_OUTLINE, 1);
    bottom_dirty = true;
}

int ui_photo_at(int x, int y)
{
    for (int i = 0; i < PHOTO_SLOTS; i++)
        if (album[i].taken && x >= slot_x[i] && x < slot_x[i] + SLOT_W &&
            y >= slot_y[i] && y < slot_y[i] + SLOT_H)
            return i;
    return -1;
}
