# 20 dies — instruccions per continuar el joc

Joc pixel art per a **Nintendo DS** (nativa, `.nds`) sobre un viatge de 20 dies: 10 a Vietnam
i 10 a Tailàndia. L'usuari parla català (barrejat amb castellà): respon en català.

Guia visual amb els esbossos (llegeix-la abans de dibuixar res):
https://claude.ai/artifact/3RR2xp7YpHB2SCfeqqNQ1n
Demo jugable al navegador: https://claude.ai/artifact/RJChLdtegRMoZJPygAVGXP

## El joc que s'ha de fer

Demanat per l'usuari:

- **20 minijocs, un per dia.** Idees seves: a Hanoi, un joc tipus cursa sense fi amb el tren
  que passa entre les cases; fer un cafè d'ou; comprar regatejant.
- En acabar cada minijoc es **recupera una foto real** del viatge (les té al seu ordinador).
- **Selector de nivells**: un mapa de Vietnam i Tailàndia a l'estil del mapa de Mario World
  (amb dibuix propi, res de Mario).
- Personatges **chibi, d'anime, molt monos**, i estil 3D + 2D com Pokémon Platino (art propi).

De tot això només hi ha **esbossos** (l'usuari va demanar no implementar-ho encara):
`disseny/*.png`, generats per `tools/esbossos.py`, i les pàgines Mapa, Minijocs i Dies de la
guia. Les 17 idees que no són seves estan marcades «a confirmar»: no són records.

### Ordre de feina proposat

1. Marc comú: estats títol → mapa → presentació del dia → minijoc → foto → àlbum → mapa,
   amb el progrés en una màscara de 20 bits.
2. Mapa (`map.c`): dalt la targeta del dia, baix el mapa tàctil. Creueta o llapis, A juga.
   Els dies s'obren en ordre i es poden repetir. Del 10 a l'11, avió.
3. Un mòdul per minijoc (`source/games/`), primer el tren, el cafè i el regateig:

   ```c
   typedef struct {
       const char *title, *hint;      // català, línies de 30 caràcters
       void (*init)(void);
       int  (*update)(void);          // en joc, guanyat o perdut
       void (*draw3d)(void);          // NULL si és 2D
       void (*draw2d)(void);
   } Minigame;
   ```

4. Fotos reals (vegeu més avall), desar la partida (libfat/DLDI: necessita flashcart; al
   navegador no es desa) i música (maxmod).

Proposta per confirmar: cap minijoc bloqueja; després de 3 intents es pot saltar.

### Fotos reals

- No són al núvol. Cal que l'usuari les passi o que obri la sessió al seu ordinador
  (`Documentos\FOTOS VIETNAM I THAILANDIA` dins OneDrive).
- Un guió (per escriure) les retalla a 4:3, 256×192, RGB15, cap a `nitrofs/fotos/diaNN.bin`
  (96 KB cada una), i el `.nds` les porta a NitroFS. Cal provar que NitroFS funciona a
  l'emulador i al navegador.
- `fotos/` i `nitrofs/fotos/` són al `.gitignore`: **no les pugis mai** al repositori.
- `web/rom.js` conté la ROM sencera. Si la ROM porta fotos, actualitzar la demo del
  navegador les puja a claude.ai: demana-ho abans.

## Estat actual

- **Demo d'estil** amb dues zones connectades: un jardí amb temple (inventat) i un carrer de
  Hanoi. Dos viatgers, venedora, jardiner, gat, búfal, motos, dia/nit, diàlegs i un àlbum
  amb 4 fotos fetes pel motor 3D.
- **Tot el contingut és provisional**: l'aspecte dels viatgers, els llocs i els diàlegs són
  inventats. No s'han vist les fotos ni s'han explicat les anècdotes.
- Provada a l'emulador DeSmuME i al navegador, a 60 fps. **No s'ha provat en una consola real.**

## Com treballar amb l'usuari

1. Demana fotos i anècdotes, dia a dia (fitxa: dia i lloc, què va passar, qui hi era,
   menjar o objecte, foto, quin minijoc hi encaixa).
2. No inventis records, llocs ni persones. Si falta una dada, pregunta o marca-la com a
   provisional.
3. Després de cada canvi visual, compila, executa a l'emulador i ensenya captures.
4. Art, personatges, interfície i música **originals**. "Estil Platino" vol dir càmera
   inclinada i sprites 2D en un món 3D, mai copiar res de Pokémon. El mateix amb Mario i
   amb Subway Surfers: només el gènere, res del seu art ni dels seus noms.

## Compilar i provar

```sh
dockerd >/tmp/dockerd.log 2>&1 &        # si Docker no està en marxa
pip install py-desmume pillow
./build.sh                               # genera els assets i crea 20dies.nds
python3 -I tools/test_demo.py 20dies.nds /tmp/captures
python3 tools/make_web.py                # versió navegador: web/rom.js i web/core/
python3 tools/esbossos.py                # torna a dibuixar disseny/*.png
```

La imatge és `skylyrac/blocksds:slim-latest` (BlocksDS 2.0.2), baixada de `mirror.gcr.io`
perquè Docker Hub limita les descàrregues. `test_demo.py` prem botons amb temps fixos: si
canvies el mapa, ajusta'l. `make_web.py` necessita `npm` i `py7zr` el primer cop. La demo del
navegador fa servir l'emulador `@emulatorjs/core-desmume2015` (DeSmuME, GPL-2).

## Codi

| Fitxer | Què fa |
|---|---|
| `tools/gen_assets.py` | Paleta, textures, sprites, tipografia i icona. Genera `source/assets.*` (no els editis) |
| `tools/esbossos.py` | Esbossos del mapa i els minijocs; serveixen de referència de composició |
| `source/gfx3d.*` | Dibuix 3D i càmera |
| `source/world.*` | Zones, moviment, col·lisions, seguidor i càmera |
| `source/park.c`, `source/street.c` | El jardí del temple i el carrer de Hanoi |
| `source/scene.h` | Ajudes compartides pels escenaris |
| `source/ui.*` | Diàlegs, cartells, visor i quadern de la pantalla de baix |
| `source/main.c` | Estats, diàlegs, fotos i entrada |
| `web/index.html` | Pàgina que executa la ROM al navegador |

## Regles d'estil

- 1 casella = 16 px. Mòdul de façana 32×32.
- Personatges en llenç 32×32, dibuix de 22×25: cap de 17 files, cos diminut, ulls de 3×4 amb
  dos reflexos, galtetes rosades i aurèola de llum als cabells.
- Càmera: 52° d'inclinació, camp de visió 30°, 22,4 caselles. Les alçades passen per `UP()` i
  les mides horitzontals per `PX()`, perquè 1 texel sigui 1 píxel.
- Una sola paleta (`PALETTE`). Contorn `#301E34`, mai negre pur. 2 o 3 tons per material.
- Diàlegs: 3 línies com a màxim, uns 30 caràcters per línia. Peus de foto de 12 caràcters.
- La tipografia només té els caràcters definits a `FONT`: afegeix-hi els que facin falta
  (vietnamita, tailandès no: escriu les paraules tai en alfabet llatí).

## Límits de la DS que ja afecten aquest codi

- Els vèrtexs (`v16`) no poden quedar a més de **±32 caselles** de la càmera: si no, donen
  la volta i surten polígons estranys.
- Màxim 2048 polígons i 6144 vèrtexs per fotograma: dibuixa només el que hi ha a prop. La
  demo en fa servir uns 400 i 1600.
- Textures amb costats potència de 2 (8 a 1024). Paleta de 256 colors.
- La perspectiva fa créixer molt els objectes alts: mantén edificis i arbres baixos.
- La interfície s'ha de dibuixar en menys d'un fotograma (`fill` per files, no píxel a píxel).
- VRAM: A i B textures, C quadern, D captura de fotos, E capa de dalt, F paletes.

## Pendent de decidir

Aspecte i noms dels viatgers, llocs i ordre dels dies, quin minijoc va a cada dia, quina foto
es recupera cada dia, anècdotes imprescindibles, música.

## Privacitat

Aquest repositori (`lwis03/tfg`) és **públic** i és el del TFG de l'usuari. **No hi pugis
fotos, noms ni anècdotes personals** sense avisar-lo abans. El millor és moure el joc a un
repositori privat propi abans d'afegir-hi el contingut real.
