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
            assert not errors,errors
            print('PASS',key,count,'records',flush=True)
            context.close()
        browser.close()

if __name__=='__main__':
    audit(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
