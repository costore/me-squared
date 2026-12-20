"""Check frame synchronisation and responsive controls in an offline browser."""
from pathlib import Path
from urllib.parse import unquote,urlparse
from playwright.sync_api import sync_playwright
import json,sys


def audit(page,dest):
    dest.mkdir(exist_ok=True,parents=True)
    data=json.loads((page.parent/'inspection.json').read_text())
    with sync_playwright() as driver:
        browser=driver.chromium.launch(channel='chrome',headless=True,args=[
            '--disable-background-networking','--disable-component-update',
            '--no-first-run','--disable-default-apps'])
        for width,height in [(1440,970),(805,920),(390,844)]:
            ctx=browser.new_context(offline=True,viewport=dict(width=width,height=height),locale='zh-CN')
            tab=ctx.new_page()
            errors=[]
            tab.on('pageerror',lambda e:errors.append(str(e)))
            tab.on('requestfailed',lambda r:errors.append(r.url))
            tab.on('request',lambda r:errors.append(r.url) if not r.url.startswith('file:') else None)
            tab.goto(page.as_uri(),wait_until='domcontentloaded')
            def ready(index):
                row=data['frames'][index]
                tab.wait_for_function("""id=>document.querySelector('#window').dataset.frame===String(id)
                    && document.querySelector('#window').getAttribute('aria-busy')==='false'""",
                                      arg=row['id'],timeout=9500)
                assert not tab.locator('#message').is_visible()
                assert tab.evaluate('document.documentElement.scrollWidth<=innerWidth')
                assert tab.locator('#paneA img').get_attribute('src')==row['raw']
                assert tab.locator('#paneB img').get_attribute('src')==row['decoded']
                assert tab.evaluate("""() => {
                    const [a,b]=[...document.images].map(x=>x.getBoundingClientRect())
                    return a.width===b.width && a.height===b.height && a.top===b.top && a.left===b.left &&
                       document.images.length===2 && a.width>260
                }""")
                files=tab.eval_on_selector_all('a','els=>els.map(a=>a.href)')
                assert all(u.startswith('file:') and Path(unquote(urlparse(u).path)).is_file() for u in files)
                assert tab.locator('#psnr').inner_text()==f"{row['quality']['psnr_db']:.2f} dB"
                assert tab.locator('#scrub').input_value()==str(index)
                return row
            start=data['start']
            ready(start)
            tab.screenshot(path=dest/f'{width}.png',full_page=True)
            tab.locator('#prev').click()
            ready((start-1)%data['count'])
            for k in ['fit','head','eye']:
                tab.locator('button[data-crop="'+k+'"]').click()
                assert tab.locator('#window').get_attribute('data-crop')==k
            for k in ['decoded','original','split']:
                tab.locator('button[data-mode="'+k+'"]').click()
                assert tab.locator('#split').is_visible()==(k=='split')
            tab.locator('#split').evaluate('el=>{el.value="29";el.dispatchEvent(new Event("input"))}')
            assert tab.locator('#window').evaluate('x=>x.style.getPropertyValue("--cut")')=='29%'
            tab.keyboard.press('ArrowRight')
            ready(start)
            tab.screenshot(path=dest/f'{width}-crop.png')
            for marker in tab.locator('#angles button').all():
                marker.click()
                ready(int(marker.get_attribute('data-frame')))
            tab.evaluate('''() => {
                const elem=document.getElementById('scrub')
                for(let i of [3,5,1,4,0]){elem.value=i;elem.dispatchEvent(new Event('input'))}
            }''')
            ready(0)
            tab.locator('#scrub').focus()
            tab.keyboard.press('End')
            ready(data['count']-1)
            if data['complete']:
                tab.locator('#next').click()
                ready(0)
            else:
                assert tab.locator('#next').is_disabled()
            assert not errors,errors
            assert tab.locator('#rows tr.active').count()==1
            print(width,'verified',data['count'],data['choice'],flush=True)
            ctx.close()
        browser.close()


if __name__=='__main__':
    audit(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
