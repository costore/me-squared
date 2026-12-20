"""Exercise every camera, reference, crop, offer, and history control without network."""
import json,sys
from pathlib import Path
from urllib.parse import unquote,urlparse
from playwright.sync_api import sync_playwright


def inspect(path,destination,complete):
    source=json.loads(path.with_name('records.json').read_text())
    def check_links(d):
        if isinstance(d,dict):
            if 'file' in d and 'sha256' in d:
                assert (path.parent/d['file']).is_file()
            for child in d.values():
                check_links(child)
        if isinstance(d,list):
            for child in d:
                check_links(child)
    check_links(source)
    if complete:
        assert len(source['full'])==3
    destination.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--disable-background-networking',
                       '--disable-component-update','--no-first-run'])
        for w,h in [(1574,1024),(866,1150),(375,844)]:
            context=browser.new_context(offline=True,locale='zh-CN',viewport=dict(width=w,height=h))
            page=context.new_page()
            failures=[]
            page.on('pageerror',lambda err:failures.append(str(err)))
            page.on('request',lambda r:failures.append(r.url) if not r.url.startswith('file:') else None)
            def check(k,region):
                page.wait_for_function('([k,r])=>document.body.dataset.key===k && document.body.dataset.region===r',
                                       arg=[k,region],timeout=3800)
                page.evaluate('async()=>Promise.all([...document.querySelectorAll("main img")].map(i=>i.decode()))')
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                assert not failures,failures
                assert page.locator('[aria-pressed=true].filter').count()==1
                assert page.locator('#list [aria-pressed=true]').count()==1
                assert page.locator('#scores tbody tr').count()>=8
                for x in page.locator('a[href]').evaluate_all('a=>a.map(e=>e.href)'):
                    p=urlparse(x)
                    assert p.scheme=='file' and Path(unquote(p.path)).is_file(),x
                expected=source['full'].get(k,source['shots'][k])['files']['photo']['file']
                assert page.locator('#current').get_attribute('src')==expected
            entry=source['selected']['right']
            page.goto(path.as_uri()+'#'+entry+'/near')
            check(entry,'near')
            page.screenshot(path=str(destination/f'{w}-near.png'),full_page=True)
            for role,k in source['selected'].items():
                page.locator('[data-role="'+role+'"]').click()
                check(k,'near')
                for reg in ('far','lips','head','all','near'):
                    page.locator('[data-view="'+reg+'"]').click()
                    check(k,reg)
                if k in source['full']:
                    page.locator('#pilot').click()
                    assert page.locator('#current').get_attribute('src')==source['shots'][k]['files']['photo']['file']
                    page.locator('#large').click()
                    check(k,'near')
            page.locator('[data-view="all"]').click()
            for key in source['shots']:
                page.locator('#list [data-id="'+key+'"]').click()
                check(key,'all')
            last=page.url
            page.reload()
            check(key,'all')
            assert page.url==last
            page.goto(path.as_uri()+'#missing/bad')
            check(entry,'all')
            page.screenshot(path=str(destination/f'{w}.png'),full_page=True)
            context.close()
        browser.close()
    print('Verified editorial navigator',len(source['shots']),'pilots',len(source['full']),'full')


if __name__=='__main__':
    inspect(Path(sys.argv[1]).absolute(),Path(sys.argv[2]),'--complete' in sys.argv[3:])
