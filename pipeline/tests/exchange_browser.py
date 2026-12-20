"""Local, offline check of every shot link, split, zoom and compact layout."""
from pathlib import Path
from urllib.parse import unquote,urlparse
from playwright.sync_api import sync_playwright
import sys


def audit(page,dest):
    dest.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as driver:
        browser=driver.chromium.launch(channel='chrome',headless=True,args=['--disable-background-networking',
            '--disable-component-update','--no-first-run','--disable-default-apps'])
        for width,height in [(1440,970),(805,902),(390,844)]:
            ctx=browser.new_context(offline=True,viewport=dict(width=width,height=height),locale='zh-CN')
            site=ctx.new_page()
            errors=[]
            site.on('pageerror',lambda e: errors.append(str(e)))
            site.on('requestfailed',lambda r: errors.append(r.url))
            site.on('request',lambda r: errors.append(r.url) if not r.url.startswith('file:') else None)
            site.goto(page.as_uri(),wait_until='domcontentloaded')
            keys=site.eval_on_selector_all('#variants option','opts=>opts.map(v=>v.value)')
            assert len(keys)>1
            active=site.locator('#variants').input_value()
            def check(view):
                site.locator('[data-view="'+view+'"]').click()
                site.evaluate('window.scrollTo(0,0)')
                site.evaluate('Promise.all([...document.images].map(im=>im.decode()))')
                assert not site.locator('#missing').is_visible()
                assert site.evaluate('document.documentElement.scrollWidth<=innerWidth')
                assert site.evaluate('''() => {
                    let a=document.getElementById('left'),b=document.getElementById('right')
                    let r=a.getBoundingClientRect(),s=b.getBoundingClientRect()
                    return a.naturalWidth===b.naturalWidth && a.naturalHeight===b.naturalHeight &&
                        a.src!==b.src && r.width>240 && Math.abs(s.width-r.width)<1 && Math.abs(s.height-r.height)<1 &&
                        Math.abs(r.width/r.height-a.naturalWidth/a.naturalHeight)<.004
                    }''')
                links=site.eval_on_selector_all('a:not([hidden])','els=>els.map(a=>a.href)')
                assert all(url.startswith('file:') and Path(unquote(urlparse(url).path)).is_file() for url in links),links
                assert site.locator('#regions tr').count()>=6 and site.locator('#photo tr').count()==4
            for k in ([active]+[key for key in keys if key!=active] if width>900 else [active,keys[0]]):
                site.select_option('#variants',k)
                for shot in ['eye','front','reference']:
                    check(shot)
                    if k==active:
                        site.screenshot(path=dest/(str(width)+'-'+shot+'.png'))
            site.select_option('#variants',active)
            check('eye')
            site.locator('#allLeft').click()
            assert site.input_value('#scrub')=='100'
            site.locator('#allRight').click()
            assert site.input_value('#scrub')=='0'
            site.locator('#scrub').press('ArrowRight')
            assert site.input_value('#scrub')=='1'
            site.locator('#stage').click()
            assert abs(float(site.input_value('#scrub'))-50)<1.5
            site.locator('#zoom').click()
            assert site.locator('#zoom').get_attribute('aria-pressed')=='true'
            assert not errors,errors
            print(width,'passed',len(keys),active,flush=True)
            ctx.close()
        browser.close()


if __name__=='__main__':
    audit(Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
