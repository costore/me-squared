"""Offline use, navigation, signed results, and every proof link in the frame study."""
from pathlib import Path
from urllib.parse import urlparse,unquote
from playwright.sync_api import sync_playwright
import sys


def verify(index,target):
    target.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,
                args=['--disable-background-networking','--disable-component-update','--no-first-run'])
        for w,h in [(1440,920),(810,997),(364,874)]:
            context=browser.new_context(viewport=dict(width=w,height=h),offline=True,locale='zh-CN')
            page=context.new_page()
            errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('request',lambda r:errors.append(r.url) if not r.url.startswith('file:') else None)
            page.on('requestfailed',lambda r:errors.append(r.url) if r.failure!='net::ERR_ABORTED' else None)
            def check():
                page.evaluate('async()=>Promise.all(Array.from(document.images,i=>i.decode()))')
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                assert page.evaluate('document.images.length===3 && [...document.images].every(i=>i.naturalWidth>=1280)')
                assert not errors,errors
                urls=page.locator('a[href]').evaluate_all('(a)=>a.map(x=>x.href)')
                assert len(urls)>=8
                for url in urls:
                    assert Path(unquote(urlparse(url).path)).is_file(),url
                assert len(page.locator('#matrix td').all())>=4
                assert '253' in page.locator('#parts').inner_text()
            page.goto(index.as_uri()+'#p235_stock/R/plate')
            check()
            page.screenshot(path=str(target/(str(w)+'.png')),full_page=True)
            for version in range(3):
                page.locator('#variants button').nth(version).click()
                for grid in (0,1):
                    page.locator('#quality button').nth(grid).click()
                    for crop in range(4):
                        page.locator('#sides button').nth(crop).click()
                        want=['p235_stock','p236_rod','p237_caps'][version]
                        size=['native','plate'][grid]
                        region=['R','L','bridge','face'][crop]
                        assert page.url.endswith(f'#{want}/{region}/{size}'),page.url
                        page.locator(f'#quality [data-key="{size}"][aria-pressed="true"]').wait_for(timeout=2000)
                        page.locator(f'#variants [data-key="{want}"][aria-pressed="true"]').wait_for(timeout=2000)
                        assert want in page.locator('#after').get_attribute('src')
                        check()
                    page.locator('#cut').fill('23')
                    v=page.locator('#stack').evaluate('e=>e.style.getPropertyValue("--cut")')
                    assert v=='23%',v
                    page.locator('#cut').focus()
                    page.keyboard.press('ArrowRight')
                    assert page.locator('#cut').input_value()=='24'
            last=page.url
            page.reload()
            check()
            assert page.url==last and '#p237_caps/face/plate' in last
            page.goto(index.as_uri()+'#unknown')
            check()
            context.close()
        browser.close()
        print('Hardware comparison passed at 1440, 810, 364 CSS px')


if __name__=='__main__':
    verify(Path(sys.argv[1]).absolute(),Path(sys.argv[2]))
