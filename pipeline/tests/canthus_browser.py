"""Exercise both macro views, the proof photos, pose masks and local file links in Chromium."""
from pathlib import Path
from urllib.parse import unquote,urlparse
import sys
from playwright.sync_api import sync_playwright


def verify(index,dest):
    dest.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,
             args=['--disable-background-networking','--disable-component-update','--no-first-run'])
        for name,w,h in [('desktop',1440,998),('tablet',820,970),('mobile',375,820)]:
            ctx=browser.new_context(viewport=dict(width=w,height=h),offline=True,locale='zh-CN')
            page=ctx.new_page()
            errors=[]
            page.on('pageerror',lambda err:errors.append(str(err)))
            page.on('request',lambda r:errors.append(r.url) if not r.url.startswith(('file:','data:')) else None)
            page.on('requestfailed',lambda r:errors.append(r.url) if r.failure!='net::ERR_ABORTED' else None)
            page.goto(index.as_uri()+'#p234_canthus/R/detail/4')
            def check():
                page.evaluate('async () => Promise.all([...document.images].map(p=>p.decode()))')
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                assert page.evaluate('Array.from(document.images).every(img=>img.naturalWidth>12)')
                assert page.locator('#views img').count()==2
                assert page.locator('#outline img').count()==1
                for url in page.locator('a[href]').evaluate_all('(a)=>a.map(x=>x.href)'):
                    assert Path(unquote(urlparse(url).path)).is_file(),url
                assert not errors,errors
            check()
            page.screenshot(path=str(dest/(name+'.png')))
            for i in [0,1]:
                page.locator('#trials button').nth(i).click()
                for side in [1,0]:
                    page.locator('#sides button').nth(side).click()
                    for size in [0,1,2,3]:
                        page.locator('#frames button').nth(size).click()
                        check()
                    for pose in [1,2,3,4,0]:
                        page.locator('#poses button').nth(pose).click()
                        check()
                    assert page.locator('#outline img').get_attribute('src').endswith('-mask0.png')
            last=page.url
            page.reload()
            check()
            assert page.url==last and '/R/large/0' in last,(page.url,last)
            assert 'SFace' in page.locator('#scores').inner_text()
            print(name,'16 pairs, 20 pose checks and deep link verified',flush=True)
            ctx.close()
        browser.close()


if __name__=='__main__':
    verify(*(Path(x).resolve() for x in sys.argv[1:]))
