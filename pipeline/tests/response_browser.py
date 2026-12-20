"""Inspect local paired camera views, metric provenance, links and phone layout."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright


def exercise(index,dest):
    dest.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,
            args=['--disable-background-networking','--disable-component-update','--no-first-run'])
        for name,w,h in [('desktop',1440,950),('tablet',928,949),('mobile',390,844)]:
            ctx=browser.new_context(viewport=dict(width=w,height=h),offline=True,locale='zh-CN')
            page=ctx.new_page()
            errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('request',lambda r:errors.append(r.url) if r.url.startswith(('https:','http:')) else None)
            page.on('requestfailed',lambda r:errors.append(r.url) if r.failure!='net::ERR_ABORTED' else None)
            page.goto(index.as_uri()+'#p220_vestibule/photo/all')
            def loaded():
                page.evaluate('async () => Promise.all(Array.from(document.images, img=>img.decode()))')
                assert page.evaluate('Array.from(document.images).every(img=>img.complete && img.naturalWidth>0)')
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                assert not errors,errors
            loaded()
            data=page.evaluate("JSON.parse(document.getElementById('record').textContent)")
            assert page.locator('#table tbody tr').count()==len(data['order'])
            assert page.locator('#left').get_attribute('src')==data['photo_url']
            assert page.locator('#right').get_attribute('src')==data['paths']['p220_vestibule']['corrected']
            assert page.locator('#values tbody tr').count()>=9
            assert page.locator('#scene').get_attribute('href')==data['paths']['p220_vestibule']['corrected_scene']
            page.screenshot(path=dest/(name+'.png'),full_page=True)
            page.get_by_role('button',name='修正前',exact=True).click()
            loaded()
            assert page.locator('#left').get_attribute('src')==data['paths']['p220_vestibule']['original']
            page.get_by_role('button',name='鼻唇',exact=True).click()
            assert page.url.endswith('#p220_vestibule/original/nose')
            assert page.locator('#right').evaluate('i=>i.clientWidth>i.parentElement.clientWidth*1.5')
            slider=page.locator('#wipe')
            slider.focus()
            slider.press('Home')
            assert slider.input_value()=='0'
            slider.press('End')
            assert slider.input_value()=='100'
            page.get_by_role('button',name='亮度差',exact=True).click()
            loaded()
            assert page.locator('#right').get_attribute('src')==data['paths']['p220_vestibule']['diagnostic']
            assert page.locator('#legend').is_visible()
            page.locator('#stage').screenshot(path=dest/(name+'-difference.png'))
            page.select_option('#version',value='replay208')
            loaded()
            value=data['scores']['corrected']['replay208']['identity']
            assert f'{value:.4f}' in page.locator('#values').inner_text()
            page.get_by_role('button',name='复跑',exact=True).click()
            loaded()
            assert page.locator('#left').get_attribute('src')==data['paths']['replay208']['corrected']
            assert page.locator('#right').get_attribute('src')!=page.locator('#left').get_attribute('src')
            page.goto(index.as_uri()+'#bad/other/not-a-view')
            loaded()
            assert page.locator('#version').input_value() in data['order']
            print('PASS',name,len(data['order']),'versions',flush=True)
            ctx.close()
        browser.close()


if __name__=='__main__':
    exercise(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
