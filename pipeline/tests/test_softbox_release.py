"""Transfer a verified emitter to the working mesh and sculpt only as a pair."""
import pytest
from scripts import softbox_release as e
from scripts.common import read,write,digest


def fixture(tmp_path):
    folder=tmp_path/'original'
    folder.mkdir()
    source=folder/'digital_human.blend'
    sculpt=folder/'digital_human_sculpt.blend'
    source.write_bytes(b'prelight')
    sculpt.write_bytes(b'sculpt')
    for key,path in [('edit',source),('sculpt',sculpt)]:
        write(folder/(key+'.json'),dict(file=path.name,version='p000',sha=digest(path),
           origin=dict(studio='scene',material='maps')))
    lamp=dict(size=[.1,.1],power=.5,location=[.1,-.7,-.2],color=[.9,.96,1.])
    decision=dict(version='p000',source=digest(source),choice='scene',basis=lamp,
        reason='confirmed',chosen=dict(lamp,shape='ELLIPSE',size=[.1,.09]),retest=dict(passed=True))
    path=tmp_path/'emitter/decision.json'
    write(path,decision)
    return path,decision


def test_binding_uses_both_inputs_and_keeps_original_studio(tmp_path):
    f,d=fixture(tmp_path)
    left,right=(e.bind(tmp_path,key) for key in ('edit','sculpt'))
    assert left['decision']==right['decision']==digest(f)
    assert left['parent']!=right['parent'] and left['parent']==d['source']
    assert left['lamp']==right['lamp']==d['chosen']
    write(f,dict(d,reason='no_local_improvement',chosen=None))
    assert e.bind(tmp_path,'edit')['lamp'] is None
    (tmp_path/'original/digital_human.blend').write_bytes(b'changed')
    with pytest.raises(ValueError):e.bind(tmp_path,'sculpt')


@pytest.mark.parametrize('mutation',('version','energy','parent','decision','view','choice'))
def test_refuse_a_new_lamp_position_or_a_new_subject(tmp_path,mutation):
    path,d=fixture(tmp_path)
    if mutation=='version':d['version']='other'
    if mutation=='energy':d['chosen']['power']=.7
    if mutation=='parent':d['source']='old'
    if mutation=='decision':d['reason']='repeat'
    if mutation=='view':d['retest']['passed']=False
    if mutation=='choice':d['choice']='prior'
    write(path,d)
    with pytest.raises(ValueError):e.bind(tmp_path,'edit')


def test_pipeline_calibrates_only_during_assembly():
    from scripts.pipeline import plan
    labels={s.label:{p.name for p in s.files} for s in plan()}
    required={'softbox_release.py','probe_eye_source.py','eye_source.py','eye-source.json',
              'probe_softbox_release.py','blender_emitter.py'}
    assert required<=labels['assembly']
    assert all(not required.intersection(names) for label,names in labels.items() if label!='assembly')


def test_both_sources_checked_on_all_three_actual_documents(tmp_path,monkeypatch):
    from scripts import rear_release as r,neutral_publish as n
    work=tmp_path/'assembly'
    out=tmp_path/'published'
    (out/'neutral').mkdir(parents=True)
    for key in ('rear','emitter'):
        write(work/key/'decision.json',dict(name=key,version='a'))
    files={**r.SCENES,'rest':'neutral/'+n.DOCUMENT}
    for key,name in files.items():
        (out/name).write_bytes(key.encode())
    stamps=dict(rear=dict(decision=digest(work/'rear/decision.json')),
                emitter=dict(decision=digest(work/'emitter/decision.json')))
    for key in r.SCENES:
        write(out/(key+'.json'),dict(**stamps,objects=31,sha=digest(out/files[key]),
                neutral=dict(document=digest(out/files['rest']))))
    calls=[]
    def fake(name,path,scripts,log,args):
        calls.append(path)
        assert scripts==['tests/blender_rear.py','tests/blender_emitter.py']
        log.parent.mkdir(parents=True,exist_ok=True)
        log.write_text(f"PANEL_OK {digest(args[1])} 31 {digest(path)}\nEMITTER_OK {digest(args[2])} 31 {digest(path)}\n")
    monkeypatch.setattr(r,'headless',fake)
    row=r.round_trip(work,out,True)
    assert set(row)==set(files) and len(calls)==3
    assert row==r.round_trip(work,out) and len(calls)==3
    log=work/'luminaires/rest.log'
    log.write_text(log.read_text().replace(' 31 ',' 32 '))
    with pytest.raises(ValueError):r.round_trip(work,out)
    log.write_text(log.read_text().replace(' 32 ',' 31 '))
    (out/files['rest']).write_bytes(b'wrong')
    with pytest.raises(ValueError):r.round_trip(work,out)
