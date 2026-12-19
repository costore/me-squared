"""Exercise the film map in a clean Blender instance on both skin shader paths."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from scripts.common import TEX,CP,digest,read
from scripts.build_skin_material import skin
from scripts.epidermis import install
base=CP/'feedback/p60_spill'
cfg=read(base/'params.json')['material']
testmap=base/'pores.png'
cfg['epidermis']=dict(map=testmap.relative_to(CP).as_posix(),sha=digest(testmap),ior=1.357)
cfg['epidermis']['detail']=dict(map=(base/'trusted.png').relative_to(CP).as_posix(),sha=digest(base/'trusted.png'))
for sculpt in [False,True]:
    m=skin(cfg,base/'albedo.png',sculpt)
    install(m,cfg,sculpt)
    n=m.node_tree.nodes
    assert 'trusted.png' in n['micro_normal'].image.filepath
    assert n['Epidermal film'].image.colorspace_settings.name=='Non-Color'
    assert n['Epidermal film'].inputs['Vector'].links[0].from_node==n['Portrait UV']
    assert n['Skin'].inputs['Coat Weight'].links[0].from_socket.name=='Green'
    assert n['Skin'].inputs['Coat Roughness'].links[0].from_socket.name=='Blue'
    assert abs(n['Skin'].inputs['Coat IOR'].default_value-1.357)<1.e-6
    assert n['Skin'].inputs['Coat Normal'].links[0].from_socket==n['Skin'].inputs['Normal'].links[0].from_socket
    assert n['Tangent relief'].inputs['Strength'].is_linked==(not sculpt)
    if not sculpt:
        assert n['Tangent relief'].inputs['Strength'].links[0].from_socket.name=='Red'
print('EPIDERMIS_OK')
