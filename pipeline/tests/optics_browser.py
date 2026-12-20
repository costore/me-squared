"""Optional local check including all hidden pair images, compact width and mobile."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright


def audit(page,folder):
    folder.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as app:
        browser=app.chromium.launch(channel='chrome',headless=True,
               args=['--disable-background-networking','--disable-component-update','--no-first-run','--disable-default-apps'])
        for w,h in [(1330,950),(764,870),(390,844)]:
            context=browser.new_context(viewport=dict(width=w,height=h),offline=True,
                 reduced_motion='reduce',locale='zh-CN')
            errors=[]
            site=context.new_page()
            site.on('pageerror',lambda error:errors.append(str(error)))
            site.on('requestfailed',lambda req:errors.append(req.url))
            site.on('request',lambda req:errors.append(req.url) if not req.url.startswith('file:') else None)
            site.goto(page.as_uri())
            count=site.locator('img').count()
            assert count and site.locator('details').count()
            site.evaluate("document.querySelectorAll('img').forEach(x=>x.loading='eager')")
            site.wait_for_function('Array.from(document.images).every(x=>x.naturalWidth>0)')
            site.screenshot(path=folder/(str(w)+'.png'))
            assert site.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
            site.locator('summary').first.click()
            assert site.locator('details').first.evaluate('x=>x.open')
            assert site.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
            assert not errors,errors
            print(w,h,count,'exposures')
            context.close()
        browser.close()


if __name__=='__main__':
    audit(Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
