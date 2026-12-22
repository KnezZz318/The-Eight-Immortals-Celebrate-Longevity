from pathlib import Path
from playwright.sync_api import sync_playwright
d=Path(__file__).resolve().parent
site=d.parent/'新成片/齐唱 · 等响对照.html'
out=d/'output/playwright'
out.mkdir(parents=True,exist_ok=True)
print('READY',flush=True)
with sync_playwright() as p:
 b=p.chromium.launch(channel='chrome',headless=True,args=['--mute-audio'])
 page=b.new_page(viewport={'width':980,'height':900})
 errs=[]
 page.on('pageerror',lambda e:errs.append(str(e)))
 page.goto(site.as_uri())
 page.get_by_role('button',name='播放',exact=True).click()
 page.wait_for_function('playing && pos>.15',timeout=30000)
 print(page.evaluate('bank.map(v=>v.duration)'),flush=True)
 assert page.evaluate('bank.length==8 && bank.every(v=>v.duration===40)')
 for i in range(8):
  page.keyboard.press(str(i+1));page.wait_for_timeout(90)
  assert page.evaluate('version==='+str(i)+' && active[version][1].gain.value>.99')
 page.get_by_role('button',name='倒推船').click()
 page.keyboard.press('b');page.wait_for_timeout(300)
 assert page.evaluate('playing && version===1 && idx===1')
 box=page.locator('#seek').bounding_box()
 page.mouse.click(box['x']+box['width']*.55,box['y']+12)
 page.wait_for_function('playing && pos>5 && pos<9',timeout=4000)
 page.screenshot(path=str(out/'desktop.png'),full_page=True)
 page.keyboard.press('a')
 page.get_by_role('button',name='岔曲尾').click()
 page.wait_for_timeout(300)
 assert page.evaluate('playing && idx===2 && version===0')
 page.get_by_role('button',name='暂停').click()
 page.set_viewport_size({'width':375,'height':720})
 page.screenshot(path=str(out/'mobile.png'),full_page=True)
 assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
 assert not errs,errs
 print('DONE',flush=True);b.close()
