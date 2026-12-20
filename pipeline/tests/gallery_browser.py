"""Optional Playwright smoke test against a strictly offline native file."""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

def audit(index,output):
    output.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(channel='chrome',headless=True,
           args=['--disable-background-networking','--disable-component-update','--no-first-run','--disable-default-apps'])
        for key,w,h in [('desktop',1440,1000),('compact',820,875),('mobile',390,844)]:
            context=browser.new_context(viewport=dict(width=w,height=h),offline=True,
                    reduced_motion='reduce',locale='zh-CN')
            page=context.new_page()
            errors=[]
            page.on('pageerror',lambda exc:errors.append(str(exc)))
            page.on('requestfailed',lambda req:errors.append(req.url) if req.failure!='net::ERR_ABORTED' else None)
            page.on('request',lambda req:errors.append(req.url) if req.url.startswith(('https:','http:')) else None)
            page.goto(index.as_uri())
            page.wait_for_function('document.getElementById("render").naturalWidth>0 && document.getElementById("photo").naturalWidth>0')
            page.screenshot(path=output/(key+'.png'))
            assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
            count=page.locator('#table tr').count()
            assert count>0 and not errors,errors
            original=page.locator('#render').get_attribute('src')
            page.get_by_role('button',name='唇部',exact=True).click()
            assert page.locator('#zoom').inner_text().startswith('3.')
            page.get_by_role('button',name='只看渲染').click()
            assert page.locator('#drag').input_value()=='0'
            page.locator('#drag').press('ArrowRight')
            assert float(page.locator('#drag').input_value())>0
            page.get_by_role('button',name='对半',exact=True).click()
            page.locator('#version').select_option(index=0)
            assert page.locator('#render').get_attribute('src')!=original
            page.locator('#latest').click()
            assert page.locator('#render').get_attribute('src')==original
            if page.evaluate('!!JSON.parse(document.querySelector("#data").textContent).analysis?.finalists'):
                finalist=page.evaluate('JSON.parse(document.querySelector("#data").textContent).analysis.finalists')
                ctrl=page.locator('#scaleMode')
                assert ctrl.is_visible()
                ctrl.click()
                assert ctrl.get_attribute('aria-pressed')=='true'
                assert not page.locator('#version').is_visible()
                assert page.locator('#rightPlate').input_value()==finalist['selected']
                assert page.locator('#leftPlate').input_value()=='source'
                for choice in finalist['candidates']:
                    page.locator('#rightPlate').select_option(value=choice['name'])
                    page.wait_for_function("""() => {
                        const img=document.getElementById('render')
                        return img.complete && Math.max(img.naturalHeight,img.naturalWidth)>=2048
                    }""")
                    assert page.locator('#render').get_attribute('src')==choice['image']
                    assert f"{choice['plate']['identity']:.4f}" in page.locator('#probeData').inner_text()
                    assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
                entries=finalist['candidates']
                if len(entries)>1:
                    page.locator('#leftPlate').select_option(value=entries[-2]['name'])
                    assert page.locator('#photo').get_attribute('src')==entries[-2]['image']
                    page.locator('#swapPlates').click()
                    assert page.locator('#leftPlate').input_value()==entries[-1]['name']
                    assert page.locator('#rightPlate').input_value()==entries[-2]['name']
                    page.wait_for_function('''() => ['photo','render'].every(k=>
                        document.getElementById(k).complete && document.getElementById(k).naturalHeight>0)''')
                assert page.locator('#plateRefs a').count()>=3 and 'NaN' not in page.locator('#probeData').inner_text()
                page.get_by_role('button',name='图左眼',exact=True).click()
                page.locator('#see').screenshot(path=output/(key+'-paired.png'))
                ctrl.click()
                assert page.locator('#render').get_attribute('src')==original
                assert page.locator('#leftName').inner_text()=='原照'
                assert page.locator('#drag').get_attribute('aria-label')=='原照覆盖比例'
                assert page.locator('#version').is_visible()
                page.goto(index.as_uri()+'#scale')
                assert page.locator('#scaleDetails').is_visible()
                assert page.locator('#rightPlate').input_value()==finalist['selected']
                assert page.locator('#leftPlate').input_value()=='source'
                page.goto(index.as_uri()+'#scale/'+entries[0]['name']+'/'+entries[-1]['name']+'/eye-left')
                assert page.locator('#leftPlate').input_value()==entries[0]['name']
                assert page.locator('#rightPlate').input_value()==entries[-1]['name']
                assert page.get_by_role('button',name='图左眼',exact=True).get_attribute('aria-pressed')=='true'
                link=page.locator('#plateBookmark')
                assert link.get_attribute('href').endswith('/eye-left')
                page.goto(index.as_uri()+'#scale/unknown/right/eye-left')
                assert page.locator('#leftPlate').input_value()=='source'
                assert page.locator('#rightPlate').input_value()==finalist['selected']
                ctrl.click()
                assert page.locator('#version').is_visible()
            page.locator('#search').fill('round_00')
            assert page.locator('#table tr').count()==1
            page.locator('#table tr button').first.click()
            assert page.locator('#version').input_value()=='0'
            page.locator('#search').fill('')
            page.locator('#filter').select_option(label='中间输入')
            assert page.locator('#table tr').count()<count
            page.locator('#images button').first.click()
            page.wait_for_function('document.getElementById("picture").naturalWidth>0')
            assert page.locator('dialog').is_visible()
            page.keyboard.press('Escape')
            if page.evaluate('!!JSON.parse(document.querySelector("#data").textContent).poses'):
                section=page.locator('#poses')
                assert section.is_visible()
                section.scroll_into_view_if_needed()
                for shot in ('bare_face','eye'):
                    page.locator('[data-shot="'+shot+'"]').click()
                    page.wait_for_function("""() => ['restPhoto','restEstimate'].every(id => {
                        const img=document.getElementById(id)
                        return img.complete && img.naturalWidth>0
                    })""")
                    assert page.locator('#restPhoto').get_attribute('src').endswith('/photo-'+shot+'.png')
                    assert page.locator('#restEstimate').get_attribute('src').endswith('/rest-'+shot+'.png')
                    for pose in ('0','100','50'):
                        page.locator('[data-pose="'+pose+'"]').click()
                        assert page.locator('#restDrag').input_value()==pose
                        assert page.locator('#poseFrame').evaluate(
                            "(e)=>e.style.getPropertyValue('--split')")==pose+'%'
                    assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
                    assert page.locator('#restDetails').inner_text().find('NaN')<0
                    assert page.locator('#restFiles a').count()==4
                    section.screenshot(path=output/(key+'-'+shot+'.png'))
                page.locator('#restDrag').focus()
                page.keyboard.press('ArrowLeft')
                assert float(page.locator('#restDrag').input_value())<50.
            if page.evaluate('!!JSON.parse(document.querySelector("#data").textContent).support'):
                section=page.locator('#supportView')
                assert section.is_visible()
                section.scroll_into_view_if_needed()
                rows=page.evaluate('JSON.parse(document.querySelector("#data").textContent).support.views')
                assert len(rows)==page.locator('#supportSwitch [data-view]').count()
                for row in rows:
                    spot=row['key']
                    button=page.locator('#supportSwitch [data-view="'+spot+'"]')
                    button.click()
                    page.wait_for_function("""() => ['supportRender','supportDiagram'].every(id => {
                        const img=document.getElementById(id)
                        return img.complete && img.naturalWidth>0
                    })""")
                    assert button.get_attribute('aria-pressed')=='true'
                    assert page.locator('#supportSwitch button[aria-pressed=true]').count()==1
                    for a,img,file in (('supportPlate','supportRender','source'),('supportMap','supportDiagram','diagram')):
                        assert page.locator('#'+a).get_attribute('href')==row[file]
                        assert page.locator('#'+img).get_attribute('src')==row[file]
                    values=[float(page.locator('#support'+i).inner_text()[:-1]) for i in ('Strong','Partial','Prior')]
                    assert abs(sum(values)-100)<.2 and page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
                    assert 'NaN' not in section.inner_text()
                    if spot in ('left45','back'):
                        section.screenshot(path=output/(key+'-support-'+spot+'.png'))
            if page.evaluate('!!JSON.parse(document.querySelector("#data").textContent).emitter'):
                records=page.evaluate('JSON.parse(document.querySelector("#data").textContent).emitter')
                panel=page.locator('#emitterView')
                assert panel.is_visible() and len(records['views'])==9
                panel.scroll_into_view_if_needed()
                for view in records['views']:
                    page.locator('[data-emitter="'+view['key']+'"]').click()
                    page.wait_for_function("""() => ['emitterBefore','emitterAfter'].every(key=>{
                        const img=document.getElementById(key)
                        return img.complete && img.naturalWidth>0
                    })""")
                    for side,keyname in [('before','emitterBefore'),('after','emitterAfter')]:
                        assert page.locator('#'+keyname).get_attribute('src')==view[side]
                    assert page.locator('#emitterControls [aria-pressed=true]').count()==1
                    assert 'NaN' not in panel.inner_text()
                    assert page.locator('#emitterLinks a').count()==3
                    for level in ['0','100','50']:
                        page.locator('[data-lightlevel="'+level+'"]').click()
                        assert page.locator('#emitterDrag').input_value()==level
                    if view['key'] in ('iris','front'):
                        panel.screenshot(path=output/(key+'-emitter-'+view['key']+'.png'))
                    assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
            if page.evaluate('!!JSON.parse(document.querySelector("#data").textContent).rear'):
                rear=page.evaluate('JSON.parse(document.querySelector("#data").textContent).rear')
                box=page.locator('#rearView')
                assert box.is_visible() and len(rear['views'])==8
                box.scroll_into_view_if_needed()
                for row in rear['views']:
                    page.locator('[data-panel="'+row['key']+'"]').click()
                    page.wait_for_function("""() => ['unlitBack','litBack'].every(key=>{
                        const img=document.getElementById(key)
                        return img.complete && img.naturalWidth>0
                    })""")
                    for tag,img in [('before','unlitBack'),('after','litBack')]:
                        assert page.locator('#'+img).get_attribute('src')==row[tag]
                    assert page.locator('#rearControls [aria-pressed=true]').count()==1
                    assert page.locator('#rearValue').inner_text() and 'NaN' not in box.inner_text()
                    assert page.locator('#rearProof a').count()==3
                    for value in ['0','100','50']:
                        page.locator('[data-level="'+value+'"]').click()
                        assert page.locator('#rearDrag').input_value()==value
                    assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
                    if row['key'] in ('back','right45'):
                        box.screenshot(path=output/(key+'-rear-'+row['key']+'.png'))
                page.locator('#rearDrag').focus()
                page.keyboard.press('ArrowRight')
                assert float(page.locator('#rearDrag').input_value())>50.
            if page.evaluate('!!JSON.parse(document.querySelector("#data").textContent).analysis?.studio?.length'):
                section=page.locator('#lightView')
                choices=page.locator('#lampTabs button')
                assert section.is_visible() and choices.count()>=3
                section.scroll_into_view_if_needed()
                a,b=[page.locator('#lamps'+k) for k in ('A','B')]
                before,after=a.input_value(),b.input_value()
                assert before!=after
                for shot in ('image','matched','eye','bare'):
                    btn=page.locator('[data-light="'+shot+'"]')
                    if not btn.count():
                        continue
                    btn.click()
                    page.wait_for_function("""() => ['lampImageA','lampImageB'].every(id => {
                        const img=document.getElementById(id)
                        return img.complete && img.naturalWidth>0
                    })""")
                    for side in 'AB':
                        lamp=page.locator('#lampImage'+side).get_attribute('src')
                        assert page.locator('#lampFile'+side).get_attribute('href')==lamp
                        assert '/'+page.locator('#lamps'+side).input_value()+'/' in lamp
                        assert page.locator('#lampLinks'+side+' a').count()==3
                    assert btn.get_attribute('aria-pressed')=='true'
                    assert not any(k in section.inner_text() for k in ['undefined','NaN'])
                    assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
                    if shot in ('image','eye'):
                        section.screenshot(path=output/(key+'-lamp-'+shot+'.png'))
                a.select_option(value=after)
                assert page.locator('#lampImageA').get_attribute('src')==page.locator('#lampImageB').get_attribute('src')
                b.select_option(value=before)
                assert page.locator('#lampImageA').get_attribute('src')!=page.locator('#lampImageB').get_attribute('src')
            assert not errors,errors
            print('PASS',key,count,'records',flush=True)
            context.close()
        browser.close()

if __name__=='__main__':
    audit(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
