"""Accept gallery panels only if they came from the actual two-scene asset."""
import pytest
from scripts import quality_report as qr
from scripts.common import read,write,digest


def test_trial_illumination_cannot_be_reported_as_applied():
    pair=dict(accepted=True,rear=[dict(median=6.,dark=.9,detail=.7),dict(median=49.,dark=.0,detail=5.)],
              protected=dict(front=dict(mean=.34,peak=2.1,ok=True)),optics=dict(glint=dict(cost=.01)))
    light=dict(watts=.031,nape=dict(watts=.011),spread=.12)
    proof=dict(pair=pair,chosen=light,profile='p214')
    summary=qr.rear_status(proof)
    assert summary['accepted'] and summary['watts']==pytest.approx(.042)
    assert summary['shadow'][0]==pytest.approx(.9)
    assert summary['median']==[6.,49.]
    assert '保留' in ''.join(qr.rear_notes(dict(summary,record='proof/decision.json')))
    with pytest.raises(ValueError):
        qr.rear_status(dict(proof,chosen=None))
    rejected=qr.rear_status(dict(proof,chosen=None,pair=dict(pair,accepted=False)))
    assert not rejected['accepted'] and rejected['watts']==0.
    assert '未采用' in ''.join(qr.rear_notes(dict(rejected,record='proof/decision.json')))
    assert qr.rear_status(dict(chosen=None)) is None


def test_rear_report_rejects_wrong_model_and_replaced_frames(tmp_path):
    from PIL import Image
    work=tmp_path/'calibration'
    lab=work/'rear'
    doc=lab/'decision.json'
    primary=work/'primary/digital_human.blend'
    primary.parent.mkdir(parents=True)
    primary.write_bytes(b'fixture')
    sequence=lab/'qualified'
    sequence.mkdir(parents=True)
    checks=['front']
    proofs=[]
    for i,view in enumerate(['back','back','front','front']):
        file=sequence/f'{i:03}.png'
        image=Image.new('RGB',(48,60),color=(25+i,21,18))
        image.save(file)
        meta=file.with_suffix('.json')
        write(meta,dict(resolution=[48,60],version='a',device='CPU',samples=33))
        receipt=file.with_suffix('.receipt')
        write(receipt,dict(index=i,image=digest(file),metadata=digest(meta),trial=dict(view=view)))
        proofs.append(digest(receipt))
    pair=dict(accepted=False,rear=[dict(median=6.,dark=.9,detail=.7),dict(median=19.,dark=.3,detail=2.)],
              protected=dict(front=dict(mean=.38,peak=3.3,ok=True)),optics=dict(glint=dict(cost=.01)))
    write(doc,dict(source=digest(primary),profile='a',pair=pair,settings=dict(checks=checks),
              folder='qualified',proofs=proofs,chosen=None))
    metadata=dict(version='a',rear=dict(parent=digest(primary),decision=digest(doc),choice=None))
    site=tmp_path/'report'
    output=site/'proof'
    summary=qr.rear_gallery(work,metadata,site,output,True)
    assert summary==qr.rear_gallery(work,metadata,site,output)
    assert [s['key'] for s in summary['views']]==['back','front']
    with pytest.raises(ValueError):
        qr.rear_gallery(work,dict(metadata,version='b'),site,output)
    staged=site/summary['views'][1]['before']
    assert staged.resolve().is_relative_to(output)
    staged.write_bytes(b'substitute')
    with pytest.raises(ValueError):
        qr.rear_gallery(work,metadata,site,output)
