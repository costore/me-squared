"""Exercise correspondence views without external resources on a desktop, tablet and phone."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright


def verify(index,dest):
    dest.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,
            args=['--disable-background-networking','--disable-component-update','--no-first-run'])
        for name,w,h in [('desktop',1440,940),('tablet',881,940),('mobile',385,844)]:
            ctx=browser.new_context(viewport=dict(width=w,height=h),offline=True,locale='zh-CN')
            page=ctx.new_page()
            errors=[]
            page.on('pageerror',lambda ex:errors.append(str(ex)))
            page.on('request',lambda r:errors.append(r.url) if not r.url.startswith(('file:','data:')) else None)
            page.on('requestfailed',lambda r:errors.append(r.url) if r.failure!='net::ERR_ABORTED' else None)
            def loaded():
                page.evaluate('async () => Promise.all([...document.images].map(p=>p.decode()))')
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                assert page.locator('img').count()==5
                assert page.evaluate('Array.from(document.images).every(img=>img.complete && img.naturalWidth>0)')
                assert not errors,errors
            page.goto(index.as_uri())
            loaded()
            page.screenshot(path=str(dest/(name+'.png')))
            assert '0.00073686' in page.locator('#resultText').inner_text()
            assert page.locator('#plot i').count()==34
            for n in (1,2,3,0):
                page.locator('#areas button').nth(n).click()
                loaded()
            page.locator('#res button').first.click()
            loaded()
            page.locator('#source').select_option('photo')
            page.locator('#slider').focus()
            page.keyboard.press('ArrowRight')
            assert page.locator('#slider').input_value()=='51'
            for i in range(page.locator('#tabs button').count()):
                page.locator('#tabs button').nth(i).click()
                loaded()
                for k in range(page.locator('#frames button').count()):
                    page.locator('#frames button').nth(k).click()
                    loaded()
                    assert page.locator('#nameA').inner_text()=='原照'
                for url in page.locator('a[href]').evaluate_all('a=>a.map(e=>e.href)'):
                    if not url.startswith('file:'):
                        raise ValueError(url)
                    assert Path(url[7:].split('#')[0]).is_file(),url
            page.goto(index.as_uri()+'#cases/p226_occlusion/large/before')
            page.reload()
            loaded()
            assert page.locator('#nameA').inner_text()=='P220'
            assert page.locator('#nameB').inner_text()=='P226'
            assert '4.9301' in page.locator('#measure').inner_text()
            page.locator('#inspect').scroll_into_view_if_needed()
            page.screenshot(path=str(dest/(name+'-trial.png')))
            print(name,page.locator('#tabs button').count(),'paired comparisons confirmed',flush=True)
            ctx.close()
        browser.close()


if __name__=='__main__':
    verify(*(Path(p).resolve() for p in sys.argv[1:]))
