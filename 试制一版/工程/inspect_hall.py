from pathlib import Path
import sys, json, time
from playwright.sync_api import sync_playwright
here=Path(__file__).resolve().parent
target=next(here.parent.glob('02*.html'))
out=here/'output/playwright'
out.mkdir(exist_ok=True,parents=True)
errors=[]
with sync_playwright() as pw:
 browser=pw.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True,args=['--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-background-timer-throttling'])
 page=browser.new_page(viewport={'width':1366,'height':800},device_scale_factor=1)
 page.on('pageerror',lambda error:errors.append(str(error)))
 page.on('console',lambda msg:print(msg.type,msg.text[:280]) if msg.type=='error' else None)
 page.set_default_timeout(30000)
 print('open',target)
 page.goto(target.as_uri())
 page.wait_for_timeout(1250)
 print(page.locator('main').aria_snapshot()[:650])
 print('errors',errors,'ready',page.locator('body').get_attribute('data-ready'))
 page.screenshot(path=str(out/'first.jpg'),quality=89,full_page=True,timeout=45000)
 print('first saved')
 if errors:raise RuntimeError(errors)
 page.wait_for_selector('body[data-ready=yes]')
 def status(key):
  s=page.evaluate('''() => {
   const el=id=>document.getElementById(id)
   return [el('seatLabel').textContent,el('phrase').textContent,el('movie').currentTime,Number(el('seek').value),el('movie').paused,el('notice').innerText,document.documentElement.scrollWidth,window.innerWidth]
  }''')
  print(key,s,flush=True);return s
 def btn(label):
  page.get_by_role('button',name=label,exact=True).click(timeout=15000)
 status('init')
 if 'preview' in sys.argv:
  page.locator('#scene').screenshot(path=str(here/'seat.jpg'),type='jpeg',quality=93)
 btn('播放');page.wait_for_timeout(1400)
 assert not status('play')[4]
 btn('左席');page.wait_for_timeout(740);status('L')
 btn('右席');page.wait_for_timeout(780);status('R')
 btn('铁拐李');page.wait_for_timeout(870);status('seek')
 btn('暂停')
 btn('全景巡看');page.wait_for_timeout(1850)
 page.screenshot(path=str(out/'overview.jpg'),quality=87)
 status('overview')
 btn('座席视角');btn('前排');page.wait_for_timeout(1700)
 page.screenshot(path=str(out/'front.jpg'),quality=87)
 btn('后排');btn('修复原位');status('dry')
 btn('原录音');status('old')
 btn('礼堂双耳');status('wet')
 btn('中席');page.wait_for_timeout(1800)
 btn('场景说明');btn('关闭')
 page.set_viewport_size({'width':390,'height':844})
 page.wait_for_timeout(900)
 page.screenshot(path=str(out/'phone.jpg'),quality=88,full_page=True)
 s=status('phone')
 assert s[6]<=s[7]+1
 btn('末次众和');page.wait_for_timeout(5000);s=status('end')
 assert s[4] and s[3]>=25.9 and not errors
 print('PASS')
 browser.close()
