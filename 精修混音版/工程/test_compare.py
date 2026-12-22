"""Browser smoke check for the standalone local comparison page."""
from playwright.sync_api import sync_playwright
from pathlib import Path
d=Path(__file__).resolve().parent
out=d/'output/playwright'
out.mkdir(parents=True,exist_ok=True)
print('READY',flush=True)
with sync_playwright() as p:
 browser=p.chromium.launch(channel='chrome',headless=True,args=['--mute-audio'])
 page=browser.new_page(viewport={'width':1024,'height':750})
 errors=[]
 page.on('pageerror',lambda e:errors.append(str(e)))
 page.goto((d.parent/'同响度对照.html').as_uri())
 assert len(page.get_by_role('button').all())==9
 page.get_by_role('button',name='播放',exact=True).click()
 page.wait_for_function('playing && pos>.25',timeout=16000)
 print('play',page.evaluate('bank.map(b=>[b.duration,b.numberOfChannels,b.sampleRate])'),flush=True)
 assert page.evaluate('bank.every(b=>Math.abs(b.duration-61)<.001 && b.numberOfChannels===2)')
 page.keyboard.press('1')
 page.wait_for_timeout(200)
 assert page.evaluate('active[0][1].gain.value>.99 && version===0')
 page.get_by_role('button',name='上一版').click()
 page.wait_for_timeout(200)
 assert page.evaluate('active[1][1].gain.value>.99 && version===1')
 page.get_by_role('button',name='精修混音').click()
 page.wait_for_timeout(150)
 w=page.locator('#seek').bounding_box()
 page.mouse.click(w['x']+w['width']*.38,w['y']+w['height']/2)
 page.wait_for_function('playing && pos>9 && pos<13')
 page.screenshot(path=str(out/'desktop.png'))
 for label in ['开场报幕','三弦与板点','收奏余音']:
  page.get_by_role('button',name=label).click()
  page.wait_for_function('playing && pos>.11 && pos<3')
 page.get_by_role('button',name='暂停').click()
 assert not page.evaluate('playing')
 page.get_by_role('button',name='回到开头').click()
 assert page.evaluate('pos===0')
 page.set_viewport_size({'width':375,'height':700})
 page.screenshot(path=str(out/'mobile.png'))
 assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
 assert not errors,errors
 print('DONE controls, seeks and responsive layouts passed')
 browser.close()
