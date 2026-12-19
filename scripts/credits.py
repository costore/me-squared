"""Generate portable attribution from the assets used in this scene."""
from .common import ROOT,read


def notice(cfg):
    licenses=ROOT/'licenses'
    sections=['ICT FaceKit · USC Institute for Creative Technologies\nhttps://github.com/USC-ICT/ICT-FaceKit',
              (licenses/'ICT-LICENSE').read_text().strip(),(licenses/'ICT-CREDITS.md').read_text().strip()]
    if cfg.get('auricle_prior'):
        sections.append("""Ear by Artec Group Inc. (Artec 3D)
https://www.artec3d.com/3d-models/ear
CC BY 3.0 Unported in the source archive
https://creativecommons.org/licenses/by/3.0/
The distribution page also describes CC BY 4.0
https://creativecommons.org/licenses/by/4.0/
Changes include reorientation, scaling, and relative relief adapted to inferred folds on both ears.
The reconstructed face retains its own surface topology and pigmentation.""")
    if cfg.get('material',{}).get('epidermis',{}).get('detail'):
        tile=read(ROOT/'configs/microrelief.json')['tile']
        sections.append(tile['title']+' · LivePBR · CC0 1.0\n'+tile['web']+
           '\nhttps://creativecommons.org/publicdomain/zero/1.0/\nOnly procedural height and finish fields contributed to the inferred microstructure.')
        if cfg['material']['epidermis']['detail'].get('molds'):
            sections.append((licenses/'Haro-Guenter-Essa.txt').read_text().strip())
    env=cfg.get('optical_scene',{}).get('hdri')
    if env:
        name=env['filename'].split('_2k.')[0]
        sections.append('Specular environment · Sergej Majboroda · Poly Haven · CC0 1.0\n'+
           'https://polyhaven.com/a/'+name+'\nhttps://polyhaven.com/license')
    return '\n\n'.join(sections)+'\n'
