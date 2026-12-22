# 20 dies — instruccions per continuar el joc

Aventura pixel art per a **Nintendo DS** (nativa, `.nds`) sobre un viatge de 20 dies:
10 a Vietnam i 10 a Tailàndia. L'usuari parla català (barrejat amb castellà): respon en català.

Guia visual (llegeix-la abans de dibuixar res):
https://claude.ai/artifact/3RR2xp7YpHB2SCfeqqNQ1n

## Estat actual

- Hi ha **una demo d'estil**: un carrer del barri antic de Hanoi, dos viatgers, una venedora,
  un gat, motos, dia/nit, diàlegs i un àlbum amb fotos fetes pel motor 3D.
- **Tot el contingut és provisional**: l'aspecte dels viatgers, el carrer i els diàlegs són
  inventats. No s'han vist les fotos ni s'han explicat les anècdotes. El "Hanoi, dia 1" també.
- Les fotos de l'usuari són al seu ordinador (`Documentos\FOTOS VIETNAM I THAILANDIA` dins
  OneDrive). Des d'una sessió al núvol no s'hi arriba: cal que les adjunti al xat o que
  obri la sessió al seu ordinador.
- Només s'ha provat a l'emulador DeSmuME. **No s'ha provat en una consola real.**

## Com treballar amb l'usuari

1. Demana fotos i anècdotes, dia a dia (fitxa: dia i lloc, què va passar, qui hi era,
   menjar o objecte, foto, com es juga).
2. No inventis records, llocs ni persones. Si falta una dada, pregunta o marca-la com a
   provisional.
3. Després de cada canvi visual, compila, executa a l'emulador i ensenya captures.
4. Art, personatges, interfície i música **originals**. "Estil Platino" vol dir càmera
   inclinada i sprites 2D en un món 3D, mai copiar res de Pokémon.

## Compilar i provar

```sh
dockerd >/tmp/dockerd.log 2>&1 &        # si Docker no està en marxa
./build.sh                               # genera els assets i crea 20dies.nds
pip install py-desmume pillow
python3 -I tools/test_demo.py 20dies.nds /tmp/captures
```

La imatge és `skylyrac/blocksds:slim-latest` (BlocksDS 2.0.2), baixada de `mirror.gcr.io`
perquè Docker Hub limita les descàrregues. `test_demo.py` prem botons amb temps fixos: si
canvies el mapa, ajusta'l.

## Codi

| Fitxer | Què fa |
|---|---|
| `tools/gen_assets.py` | Paleta, textures, sprites, tipografia i icona. Genera `source/assets.*` (no els editis) |
| `source/gfx3d.*` | Dibuix 3D i càmera |
| `source/world.*` | El carrer: cases, objectes, col·lisions, motos, moviment |
| `source/ui.*` | Diàlegs, cartells, visor i quadern de la pantalla de baix |
| `source/main.c` | Estats, diàlegs, fotos i entrada |

## Regles d'estil

- 1 casella = 16 px. Mòdul de façana 32×32. Personatges en llenç 32×32 (dibuix 18×23).
- Càmera: 42° d'inclinació, camp de visió 30°. Les alçades passen per `UP()` i les mides
  horitzontals per `PX()`, perquè 1 texel sigui 1 píxel.
- Una sola paleta (`PALETTE`). Contorn `#301E34`, mai negre pur. 2 o 3 tons per material.
- Diàlegs: 3 línies com a màxim, uns 30 caràcters per línia. Peus de foto de 12 caràcters.
- La tipografia només té els caràcters definits a `FONT`: afegeix-hi els que facin falta
  (vietnamita, tailandès no: escriu les paraules tai en alfabet llatí).

## Límits de la DS que ja afecten aquest codi

- Els vèrtexs (`v16`) no poden quedar a més de **±32 caselles** de la càmera: si no, donen
  la volta i surten polígons estranys.
- Màxim 2048 polígons per fotograma: dibuixa només el que hi ha a prop (`near_cam`).
- Textures amb costats potència de 2 (8 a 1024). Paleta de 256 colors.
- La interfície s'ha de dibuixar en menys d'un fotograma (`fill` per files, no píxel a píxel).
- VRAM: A i B textures, C quadern, D captura de fotos, E capa de dalt, F paletes.

## Per fer el joc sencer

- `world.c` és un sol nivell escrit a mà. Primer pas: convertir-lo en dades per nivell
  (cases, objectes, personatges, diàlegs, zones sòlides, punts de foto) i un mapa del viatge.
- Les fotos viuen a la RAM (96 KB cada una). Per a fotos reals o moltes fotos: NitroFS.
- Desar la partida necessita la SD del flashcart (libfat/DLDI). Música: maxmod.
- Pendent de decidir: aspecte i noms dels viatgers, llocs i ordre, anècdotes
  imprescindibles, minijocs, fotos reals a l'àlbum.

## Privacitat

Aquest repositori (`lwis03/tfg`) és **públic** i és el del TFG de l'usuari. **No hi pugis
fotos, noms ni anècdotes personals** sense avisar-lo abans. El millor és moure el joc a un
repositori privat propi abans d'afegir-hi el contingut real.
