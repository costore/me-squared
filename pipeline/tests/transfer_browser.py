"""Exercise three-camera inspection with the browser completely offline."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright


def audit(index,dest):
    dest.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,
          args=['--disable-background-networking','--disable-component-update','--no-first-run','--disable-default-apps'])
        for name,w,h in [('desktop',1440,960),('tablet',930,941),('mobile',390,844)]:
            ctx=browser.new_context(viewport=dict(width=w,height=h),offline=True,locale='zh-CN')
            page=ctx.new_page()
            errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('requestfailed',lambda r:errors.append(r.url) if r.failure!='net::ERR_ABORTED' else None)
            page.on('request',lambda r:errors.append(r.url) if r.url.startswith(('https:','http:')) else None)
            page.goto(index.as_uri())
            page.wait_for_function("Array.from(document.images).every(img=>img.complete && img.naturalWidth>0)")
            data=page.evaluate("JSON.parse(document.getElementById('record').textContent)")
            assert not errors,errors
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            assert page.locator('#stats tbody tr').count()==4
            if data['summary']['status']=='measured':
                assert page.locator('#panels article').count()==3
                n=sum(map(len,data['groups'].values()))
                assert page.locator('#panels .measured').count()==n*3
                for key,row in data['summary']['observations'].items():
                    group=page.locator('#'+key)
                    assert f"{row['median']:.2f}" in group.inner_text()
                    assert group.locator('a').get_attribute('href')==data['paths'][key]
                page.screenshot(path=dest/(name+'.png'),full_page=True)
                page.get_by_role('button',name='鼻部',exact=True).click()
                assert page.locator('#panels .predicted').count()==len(data['groups']['nose'])*3
                assert page.locator('#front img').get_attribute('style') is not None
                page.get_by_role('button',name='只看渲染',exact=True).click()
                assert not page.locator('#front svg').is_visible()
                page.get_by_role('button',name='显示标记',exact=True).click()
                assert page.locator('#front svg').is_visible()
                page.locator('#panels').screenshot(path=dest/(name+'-nose.png'))
                page.get_by_role('button',name='全部',exact=True).click()
                assert page.locator('#panels .predicted').count()==n*3
                page.get_by_role('button',name='正面网格投影',exact=True).click()
                assert page.locator('#front .predicted').count()==0
                assert '基准' in page.locator('#front').inner_text()
                for side,row in data['surface']['views'].items():
                    assert page.locator('#'+side+' .predicted').count()==row['visible']
                    assert page.locator('#'+side+' .blocked').count()==row['occluded']
                    if row['visible']:
                        assert f"{row['median']:.2f}" in page.locator('#'+side).inner_text()
                page.get_by_role('button',name='下巴',exact=True).click()
                page.locator('#panels').screenshot(path=dest/(name+'-chin.png'))
                page.get_by_role('button',name='两机位预测',exact=True).click()
                assert page.locator('#front .predicted').count()==len(data['groups']['chin'])
                page.locator('#optical').scroll_into_view_if_needed()
                assert page.locator('#optical img').count()==2
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            assert not errors,errors
            print('PASS',name,data['summary']['status'])
            ctx.close()
        browser.close()


if __name__=='__main__':
    audit(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
