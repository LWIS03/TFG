// 20 dies — demo d'estil. Vietnam i Tailàndia en una Nintendo DS.
#include <nds.h>
#include <stdlib.h>
#include <string.h>
#include "gfx3d.h"
#include "ui.h"
#include "world.h"

enum { ST_TITLE, ST_WALK, ST_DIALOG, ST_CAMERA, ST_FADE };

typedef struct {
    int portrait;
    const char *name;
    const char *lines[4];  // acaba en NULL
} Talk;

static const Talk talk_vendor = { TEX_VENDOR_0, "Venedora", {
    "Xin chào! Benvinguts a Hanoi!",
    "El brou fa hores que bull.\nVoleu un bol de pho?",
    "Feu-li una foto, que quan\ntorneu a casa l'enyorareu." } };
static const Talk talk_friend = { TEX_P2_DOWN_0, "Parella de viatge", {
    "Quina olor més bona!",
    "Apunta-ho: fer fotos de tot\nel que ens cridi l'atenció." } };
static const Talk talk_friend_park = { TEX_P2_DOWN_0, "Parella de viatge", {
    "Mira quines teulades!",
    "Apunta-ho: fer fotos de tot\nel que ens cridi l'atenció." } };
static const Talk talk_cat = { TEX_CAT_0, "Gat de la botiga", {
    "Miau.",
    "(Sembla que vigila les llaunes.)" } };
static const Talk talk_gardener = { TEX_GARDENER, "Jardiner", {
    "Xin chào! Benvinguts\nal jardí del temple.",
    "El búfal és de casa.\nNo li agraden les presses.",
    "Des de dalt, la foto\nqueda molt més bonica." } };
static const Talk talk_buffalo = { TEX_BUFFALO_FACE, "Búfal", {
    "Mmmuuu.",
    "(Rumia i et mira sense\ncap mena de pressa.)" } };
static const Talk talk_sign = { TEX_SIGNPOST, "Cartell", {
    "Dalt: el temple.\nAvall: el barri antic." } };
static const Talk talk_done = { TEX_P2_DOWN_0, "Parella de viatge", {
    "Ja tenim quatre records!",
    "I això només és el primer dia.\nEn queden dinou!" } };

static World world;
static int state = ST_TITLE;
static const Talk *talk;
static int talk_line, talk_chars;
static int beep_id = -1, beep_time;
static int flash;
static int banner_time;
static int next_slot;
static bool album_done_said;
static int viewing = -1;  // foto ampliada a baix
static int fade, next_zone = -1;

static void beep(int freq, int volume, int frames)
{
    if (beep_id >= 0)
        soundKill(beep_id);
    beep_id = soundPlayPSG(DutyCycle_25, freq, volume, 64);
    beep_time = frames;
}

static int utf8_length(const char *s)
{
    int n = 0;
    for (; *s; s++)
        n += (*s & 0xC0) != 0x80;
    return n;
}

static void start_talk(const Talk *t)
{
    talk = t;
    talk_line = 0;
    talk_chars = 0;
    state = ST_DIALOG;
    world_move(&world, 0, 0, false);
}

static bool close_to(int32_t x, int32_t z, int32_t range)
{
    return abs(world.player.x - x) < range && abs(world.player.z - z) < range;
}

static const Talk *target(const char **verb)
{
    *verb = "Parlar";
    if (world.zone == ZONE_STREET)
    {
        if (close_to(VENDOR_X, VENDOR_Z, U(1.5)))
            return &talk_vendor;
        if (close_to(CAT_X, CAT_Z, U(1.1)))
        {
            *verb = "Acariciar";
            return &talk_cat;
        }
    }
    else
    {
        if (close_to(GARDENER_X, GARDENER_Z, U(1.4)))
            return &talk_gardener;
        if (close_to(BUFFALO_X, BUFFALO_Z, U(2.2)))
            return &talk_buffalo;
        if (close_to(SIGN_X, SIGN_Z, U(1.3)))
        {
            *verb = "Llegir";
            return &talk_sign;
        }
    }
    if (close_to(world.friend_.x, world.friend_.z, U(1.3)) && !world.player.walk)
    {
        *verb = "Parlar";
        return world.zone == ZONE_PARK ? &talk_friend_park : &talk_friend;
    }
    return NULL;
}

static const char *photo_subject(void)
{
    if (world.zone == ZONE_PARK)
    {
        if (close_to(BUFFALO_X, BUFFALO_Z, U(3.5)))
            return "El búfal";
        if (close_to(POND_X, POND_Z, U(3.5)))
            return "Els lotus";
        if (world.player.z < U(11))
            return "El temple";
        return world.night ? "La nit" : "El jardí";
    }
    if (close_to(CAT_X, CAT_Z, U(1.8)))
        return "El gat";
    if (close_to(PHO_X, PHO_Z, U(2.6)))
        return "El pho";
    if (world.player.z > U(11))
        return "El llac";
    for (int i = 0; i < MOTO_COUNT; i++)
        if (close_to(world.motos[i].x, world.motos[i].z, U(2.8)))
            return "Les motos";
    return world.night ? "Fanalets" : "El carrer";
}

// Foto de veritat: la DS copia el que dibuixa el 3D a la memòria de vídeo D.
static void take_photo(void)
{
    Photo *p = &album[next_slot];

    vramSetBankD(VRAM_D_LCD);
    swiWaitForVBlank();
    REG_DISPCAPCNT = DCAP_ENABLE | DCAP_BANK(DCAP_BANK_VRAM_D) |
                     DCAP_SIZE(DCAP_SIZE_256x192) | DCAP_SRC_A(DCAP_SRC_A_3DONLY) |
                     DCAP_MODE(DCAP_MODE_A);
    while (REG_DISPCAPCNT & DCAP_ENABLE)
        swiWaitForVBlank();
    memcpy(p->pixels, VRAM_D, sizeof(p->pixels));

    p->taken = true;
    p->caption = photo_subject();
    next_slot = (next_slot + 1) % PHOTO_SLOTS;

    soundPlayNoise(5000, 90, 64);
    flash = 16;
    viewing = -1;
    ui_journal(1);
}

static void update_camera(int32_t *cx, int32_t *cz)
{
    if (state != ST_TITLE)
    {
        world_camera(&world, cx, cz);
        return;
    }
    // Al títol, passeig lent pel jardí: del temple a l'estany i tornar.
    int t = world.frame % 1800;
    if (t >= 900)
        t = 1800 - t;
    *cx = U(16) - t * (U(3) / 900);
    *cz = U(5.4) + t * (U(10) / 900);
}

static void draw_overlay(void)
{
    static int last_key = -1;
    int key = 0;
    const char *verb = NULL;
    bool blink = (world.frame / 30) & 1;

    switch (state)
    {
        case ST_TITLE:
            key = 1 + blink;
            break;
        case ST_WALK:
            key = 10 + (target(&verb) ? verb[0] : 0) * 4 + (banner_time > 0) +
                  world.zone * 2;
            break;
        case ST_DIALOG:
        {
            bool done = talk_chars >= utf8_length(talk->lines[talk_line]);
            key = 1000 + talk_line * 1000 + talk_chars * 2 + (done && blink);
            break;
        }
        case ST_CAMERA:
            key = 5 + blink;
            break;
        case ST_FADE:
            key = 7;
            break;
    }
    if (key == last_key)
        return;
    last_key = key;

    switch (state)
    {
        case ST_TITLE:
            ui_title(blink);
            break;
        case ST_WALK:
            ui_clear();
            if (banner_time > 0 && world.zone == ZONE_STREET)
                ui_banner("Barri antic de Hanoi", "Vietnam · Dia 1 de 20");
            else if (banner_time > 0)
                ui_banner("Jardí del temple", "Zona inventada de prova");
            if (target(&verb))
                ui_prompt(verb);
            break;
        case ST_DIALOG:
        {
            const char *line = talk->lines[talk_line];
            ui_dialog(talk->portrait, talk->name, line, talk_chars,
                      blink && talk_chars >= utf8_length(line));
            break;
        }
        case ST_CAMERA:
            ui_viewfinder(blink);
            break;
        case ST_FADE:
            ui_clear();
            break;
    }
}

int main(void)
{
    gfx_init();
    ui_init();
    soundEnable();
    world_init(&world);
    ui_journal(1);

    while (1)
    {
        swiWaitForVBlank();
        ui_present();
        setBrightness(1, flash ? flash : -fade);
        if (flash > 0)
            flash -= 1;
        if (beep_time > 0 && --beep_time == 0)
        {
            soundKill(beep_id);
            beep_id = -1;
        }

        scanKeys();
        int down = keysDown(), held = keysHeld();

        switch (state)
        {
            case ST_TITLE:
                if (down & (KEY_A | KEY_START | KEY_TOUCH))
                {
                    state = ST_WALK;
                    banner_time = 240;
                    beep(880, 60, 6);
                    down = 0;
                }
                break;

            case ST_WALK:
            {
                int dx = !!(held & KEY_RIGHT) - !!(held & KEY_LEFT);
                int dz = !!(held & KEY_DOWN) - !!(held & KEY_UP);
                world_move(&world, dx, dz, held & KEY_B);
                if (banner_time > 0)
                    banner_time--;
                if (down & KEY_Y)
                {
                    world.night = !world.night;
                    beep(world.night ? 330 : 660, 50, 8);
                }
                if (down & KEY_A)
                {
                    const char *verb;
                    const Talk *t = target(&verb);
                    if (t)
                    {
                        start_talk(t);
                        down = 0;
                    }
                }
                if (down & KEY_X)
                {
                    state = ST_CAMERA;
                    world_move(&world, 0, 0, false);
                    down = 0;
                }
                if (state == ST_WALK && (next_zone = world_exit(&world)) >= 0)
                {
                    state = ST_FADE;
                    world_move(&world, 0, 0, false);
                }
                break;
            }

            case ST_FADE:  // fosa a negre, canvi d'escenari i tornada
                if (next_zone >= 0)
                {
                    if (++fade == 16)
                    {
                        world_enter(&world, next_zone);
                        next_zone = -1;
                        banner_time = 180;
                    }
                }
                else if (--fade == 0)
                    state = ST_WALK;
                break;

            case ST_DIALOG:
            {
                int length = utf8_length(talk->lines[talk_line]);
                if (talk_chars < length)
                {
                    talk_chars++;
                    if (talk_chars % 3 == 1)
                        beep(talk->portrait == TEX_CAT_0 ? 1500 : 720, 25, 2);
                    if (down & (KEY_A | KEY_B))
                        talk_chars = length;
                }
                else if (down & (KEY_A | KEY_B))
                {
                    if (talk->lines[talk_line + 1])
                    {
                        talk_line++;
                        talk_chars = 0;
                    }
                    else
                        state = ST_WALK;
                }
                break;
            }

            case ST_CAMERA:
                if (down & KEY_B)
                    state = ST_WALK;
                else if (down & (KEY_A | KEY_X))
                {
                    take_photo();
                    state = ST_WALK;
                    banner_time = 0;
                    if (!album_done_said && album[PHOTO_SLOTS - 1].taken)
                    {
                        album_done_said = true;
                        start_talk(&talk_done);
                    }
                }
                break;
        }

        // Pantalla tàctil: toca una foto per ampliar-la.
        if (down & KEY_TOUCH)
        {
            touchPosition touch;
            touchRead(&touch);
            if (viewing >= 0)
            {
                viewing = -1;
                ui_journal(1);
                beep(520, 40, 4);
            }
            else if ((viewing = ui_photo_at(touch.px, touch.py)) >= 0)
            {
                ui_photo_full(&album[viewing]);
                beep(780, 40, 4);
            }
        }

        world_update(&world);
        draw_overlay();

        int32_t cx, cz;
        update_camera(&cx, &cz);
        world_clear_color(&world);
        gfx_begin(cx, cz);
        world_draw(&world, cx, cz);
        gfx_end();
    }
}
