from scripts import credits


def test_required_mit_notice_is_present_even_on_plain_assets():
    text=credits.notice({})
    assert 'Permission is hereby granted' in text and 'ICT' in text
    assert 'Artec' not in text and 'LivePBR' not in text


def test_transferred_folds_and_microsurface_are_not_described_as_the_owner():
    params=dict(auricle_prior='https://www.artec3d.com/3d-models/ear',
                material={'epidermis':dict(detail={'map':'some map.png'})},
                optical_scene={'hdri':{'filename':'photo_studio_loft_hall_2k.exr'}})
    text=credits.notice(params)
    assert 'Artec Group' in text and 'https://creativecommons.org/licenses/by/3.0/' in text
    assert 'inferred' in text and 'adapted' in text and 'https://www.artec3d.com/3d-models/ear' in text
    assert 'LivePBR' in text and 'CC0' in text and 'https://polyhaven.com/a/photo_studio_loft_hall' in text
    assert '/home/' not in text
