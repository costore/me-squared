"""Trace the actual studio score including eyelight and hair, with no duplicate penalties."""
import pytest
from scripts import quality_report as q


def reading():
    base=dict(median=108.,range=117.,white=0,black=0)
    target={k:base for k in ('skin','forehead','eyes','lips','cheek_left','cheek_right')}
    from scripts.studio_hair import penalty,SET
    hair=dict(median=130.,p10=44.,p90=179.,detail=27.,n=530)
    observed=dict(hair,p10=81.)
    scalp=dict(reference=hair,actual=observed,cost=SET['guard']['weight']*penalty(hair,observed))
    single=.2*.62+scalp['cost']+.003+.001+.005
    return target,dict(tonal_regions=target,identity_cosine=.8,
           paired=dict(alignment=dict(median=.82,n=9),stable=.815,delta=-.005),
           hair_light=scalp,macro_catchlight=dict(cost=.001,near_black=.171,peak=.45),
           aperture_penalty=.005,catchlights=[dict(cost=.004),dict(cost=.002)],
           single_cost=single,studio_cost=single-.005)


def test_histogram_and_catchlights_are_only_counted_once_in_result():
    ref,stats=reading()
    result=q.light_measures(ref,stats)
    assert sum(result['parts'].values())==pytest.approx(stats['studio_cost'])
    assert result['parts']['scalp']==stats['hair_light']['cost']>0
    assert result['hair']==stats['hair_light']
    assert result['stability']==.82 and result['near_black']==.171 and result['probes']==9
    stats['studio_cost']+=stats['hair_light']['cost']
    with pytest.raises(ValueError):
        q.light_measures(ref,stats)


def test_scope_allows_missing_hair_or_unmeasured_alignment():
    ref,data=reading()
    data.pop('hair_light')
    data.pop('paired')
    data.pop('single_cost')
    data['studio_cost']=.2*.62+.003+.001+.005
    row=q.light_measures(ref,data)
    assert row['hair'] is None and row['stability'] is None and row['probes']==0
    assert row['parts']['scalp']==0 and row['parts']['paired']==0


def test_lighting_measurement_cannot_reuse_wrong_median_or_detail():
    ref,data=reading()
    data['hair_light']['actual']['p10']=38.
    with pytest.raises(ValueError):
        q.light_measures(ref,data)


def test_report_describes_angle_specific_measurements_without_extrapolation():
    ref,stats=reading()
    row=q.light_measures(ref,stats)
    data=dict(name='custom',cost=stats['studio_cost'],matched='here.png',**row)
    notes='\n'.join(q.light_notes([data],'custom'))
    for term in ['44.0','81.0','27.0','130.0','17.1%','custom','here.png','#lightView','虹膜']:
        assert term in notes
    data['hair']=None
    assert '无法' in '\n'.join(q.light_notes([data],'custom'))


def test_comparison_page_supports_two_light_profiles_with_glasses_control(tmp_path):
    doc=q.write_html(dict(preview=True),tmp_path).read_text()
    for section in ['lightView','lampsA','lampsB','lampTabs','lightMetrics','lightNotes']:
        assert 'id="'+section+'"' in doc
    assert '同角度' in doc and '眼部特写' in doc and '无镜正面' in doc
