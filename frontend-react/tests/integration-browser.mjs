import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

const origin = process.argv[2]
assert.ok(origin, 'Pass the frontend URL for an isolated backend with mock providers.')
const chrome = process.env.CHROME_BIN || (process.platform === 'darwin'
  ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
  : 'chromium')
const profile = await mkdtemp(resolve(tmpdir(), 'document-browser-'))
const browser = spawn(chrome, [
  '--headless=new', '--remote-debugging-pipe', `--user-data-dir=${profile}`,
  '--no-first-run', '--disable-background-networking', '--disable-component-update',
  '--window-size=1280,900', 'about:blank',
], { stdio: ['ignore', 'ignore', 'pipe', 'pipe', 'pipe'] })
const tasks = new Map()
const requests = []
let id = 0
let buffer = ''
let browserLog = ''
let target

browser.stderr.on('data', (chunk) => { browserLog = (browserLog + chunk).slice(-4000) })
browser.stdio[4].on('data', (chunk) => {
  buffer += chunk
  let end
  while ((end = buffer.indexOf('\0')) >= 0) {
    const message = JSON.parse(buffer.slice(0, end))
    buffer = buffer.slice(end + 1)
    if (message.id) {
      const callback = tasks.get(message.id)
      tasks.delete(message.id)
      if (message.error) callback?.reject(new Error(message.error.message))
      else callback?.resolve(message.result)
    }
    if (message.method === 'Page.javascriptDialogOpening') {
      void call('Page.handleJavaScriptDialog', { accept: true }, message.sessionId)
    }
    if (message.method === 'Network.requestWillBeSent') {
      const { url, method } = message.params.request
      requests.push({ url, method })
    }
  }
})
browser.once('error', (error) => {
  for (const task of tasks.values()) task.reject(error)
})
browser.once('exit', () => {
  for (const task of tasks.values()) task.reject(new Error(`Chrome exited. ${browserLog}`))
})

function call(method, params = {}, sessionId = target) {
  return new Promise((resolveCall, reject) => {
    const current = ++id
    const timeout = setTimeout(() => {
      tasks.delete(current)
      reject(new Error(`Timed out calling ${method}. ${browserLog}`))
    }, 8000)
    tasks.set(current, {
      resolve: (value) => { clearTimeout(timeout); resolveCall(value) },
      reject: (error) => { clearTimeout(timeout); reject(error) },
    })
    browser.stdio[3].write(JSON.stringify({ id: current, method, params, ...(sessionId ? { sessionId } : {}) }) + '\0')
  })
}

async function javascript(expression) {
  const reply = await call('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })
  assert.ok(!reply.exceptionDetails, reply.exceptionDetails?.exception?.description)
  return reply.result.value
}

async function until(expression) {
  const deadline = Date.now() + 20_000
  while (Date.now() < deadline) {
    const ready = await javascript(`Boolean(${expression})`)
    if (ready) return ready
    await delay(50)
  }
  const recentRequests = requests.slice(-12).map(({ method, url }) => `${method} ${new URL(url).pathname}`).join('\n')
  throw new Error(`Timed out waiting for ${expression}\n${await javascript('document.body.innerText')}\nRecent requests:\n${recentRequests}`)
}

const text = (value) => until(`document.body?.innerText.includes(${JSON.stringify(value)})`)
const clickScope = "(document.querySelector('dialog[open]') ?? document)"
const button = (value) => `[...${clickScope}.querySelectorAll('button')].find(el =>
  el.getClientRects().length && (el.textContent.trim() === ${JSON.stringify(value)} || el.getAttribute('aria-label') === ${JSON.stringify(value)} || el.title === ${JSON.stringify(value)}))`
const summary = (value) => `[...${clickScope}.querySelectorAll('summary')].find(el => el.getClientRects().length &&
  (el.getAttribute('aria-label') === ${JSON.stringify(value)} || el.innerText.includes(${JSON.stringify(value)})))`

async function click(label) {
  const target = `${button(label)} || ${summary(label)}`
  await until(`(${target}) && !(${target}).disabled`)
  await javascript(`(${target}).click()`)
}

async function fill(selector, value) {
  const visibleField = `[...document.querySelectorAll(${JSON.stringify(selector)})].find(el => el.getClientRects().length && !el.closest('details:not([open])'))`
  await until(visibleField)
  return javascript(`(() => {
    const field = ${visibleField}
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), 'value').set.call(field, ${JSON.stringify(value)})
    field.dispatchEvent(new Event('input', { bubbles: true }))
  })()`)
}

const api = '/api/v1'
const storageKey = 'document-library.session'
const username = process.env.WORKSPACE_TEST_USER || 'integration-browser'
const password = process.env.WORKSPACE_TEST_PASSWORD || 'Browser integration passphrase 42!'
const repositoryName = `Browser integration ${Date.now()}`
const firstText = 'The verified inventory is 8421 items. The refund window is thirty days. 【1】 [1]\n' +
  Array.from({ length: 105 }, (_, i) => `Inventory line ${i + 1} records verified pumps, filters, and related stocktake details. 【1】 [1]\n`).join('')
const secondText = 'The verified inventory is 8900 items. The refund window is sixty days. 【1】 [1]\n'

function goto(path) {
  return call('Page.navigate', { url: new URL(path, origin).href })
}

async function newTab() {
  const { targetId } = await call('Target.createTarget', { url: 'about:blank' }, null)
  target = (await call('Target.attachToTarget', { targetId, flatten: true }, null)).sessionId
  await call('Page.enable')
  await call('Network.enable')
  return target
}

const byText = (selector, value) =>
  `[...document.querySelectorAll(${JSON.stringify(selector)})].find(el => el.textContent.trim() === ${JSON.stringify(value)})`

async function link(label, selector = 'main a') {
  const item = byText(selector, label)
  await until(item)
  await javascript(`(${item}).click()`)
}

async function choose(label, option) {
  const field = `[...document.querySelectorAll('label')].find(el => el.firstChild?.textContent.trim() === ${JSON.stringify(label)})?.querySelector('select')`
  await until(`${field} && [...(${field}).options].some(el => el.text.includes(${JSON.stringify(option)}))`)
  await javascript(`(() => {
    const field = ${field};
    const option = [...field.options].find(el => el.text.includes(${JSON.stringify(option)}));
    field.value = option.value;
    field.dispatchEvent(new Event('change', { bubbles: true }));
  })()`)
}

async function assignFiles(files) {
  await until("document.querySelector('input[type=file]')")
  await javascript(`(() => {
    const transfer = new DataTransfer();
    for (const [name, content] of ${JSON.stringify(files)}) {
      transfer.items.add(new File([content], name, { type: 'text/plain' }));
    }
    const input = document.querySelector('input[type=file]');
    input.files = transfer.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
  })()`)
}

async function waitForDownload(name, expected) {
  const deadline = Date.now() + 5000
  while (Date.now() < deadline) {
    const contents = await readFile(resolve(profile, 'downloads', name), 'utf8').catch(() => null)
    if (contents?.includes(expected)) return
    await delay(75)
  }
  throw new Error(`Download ${name} was not received with the expected contents`)
}

async function enterQuestion(question) {
  await fill('textarea[placeholder="What would you like to know?"]', question)
  await click('Send question')
}

try {
  const privateTab = await newTab()
  await call('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: resolve(profile, 'downloads') }, null)
  await goto('/ask')
  await text('Personal Document Assistant')
  await click('Create account')
  await fill('#username', username)
  await fill('input[autocomplete="new-password"]', password)
  await javascript(`(() => {
    const fields = document.querySelectorAll('input[autocomplete="new-password"]');
    const field = fields[1];
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(field, ${JSON.stringify(password)});
    field.dispatchEvent(new Event('input', { bubbles: true }));
  })()`)
  await javascript('document.querySelector("form button[type=submit]").click()')
  await until("document.querySelector('h1')?.textContent === 'Ask your documents' || Boolean(document.querySelector('[role=alert]'))")
  if (await javascript('location.pathname === "/login"')) {
    assert.match(await javascript("document.querySelector('[role=alert]').textContent"), /already|exists|one account/i)
    await click('Log in')
    await fill('#username', username)
    await fill('input[autocomplete="current-password"]', password)
    await javascript('document.querySelector("form button[type=submit]").click()')
    await text('Ask your documents')
  }

  await goto('/')
  await click('New repository')
  await fill('input[name=name]', repositoryName)
  await click('Create repository')
  await until(`document.querySelector('section[aria-label="Repository documents"] h2')?.textContent === ${JSON.stringify(repositoryName)}`)
  const repository = await javascript('new URL(location.href).searchParams.get("repository")')
  assert.match(repository, /^[0-9a-f-]{36}$/)
  await link('Upload files')
  await assignFiles([['inventory.txt', firstText], ['revised.txt', secondText], ['copy.txt', secondText]])
  await click('Chunking options')
  await choose('Strategy', 'Fixed size')
  await fill('input[name=chunk_size]', '110')
  await fill('input[name=chunk_overlap]', '0')
  await click('Upload files')
  await text('2 queued · 1 duplicates skipped')
  await link('Back to library')
  await goto(`/?repository=${repository}`)
  await text('2 documents · 2 ready')
  assert.equal(await javascript("document.querySelectorAll('a[href^=\"/compare\"]').length"), 0)
  await link('inventory.txt')
  await text('Extracted passages')
  await click('Next passages')
  await text('Previous passages')
  await click('From beginning')
  await text('Passage 1')
  const originalPassage = await javascript("document.querySelector('article[id^=chunk-]').id.slice(6)")
  const originalPassageText = await javascript("document.querySelector('article[id^=chunk-] p').textContent")
  await click('Preview original')
  await text('The verified inventory is 8421 items.')
  await click('Download original')
  await waitForDownload('inventory.txt', '8421 items')
  await click('Manage document')
  assert.equal(await javascript("document.querySelectorAll('a[href^=\"/compare\"]').length"), 0)
  await fill('input[name=filename]', 'inventory-original')
  await click('Rename document')
  await until("document.querySelector('h1')?.textContent === 'inventory-original.txt'")
  await click('Chunking options')
  assert.equal(await javascript("document.querySelector('select[name=chunk_strategy]').value"), 'fixed_size')
  await click('Reindex document')
  await until("[...document.querySelectorAll('dt')].find(el => el.textContent === 'Processing attempts')?.nextElementSibling?.textContent === '2' && document.querySelector('.ws-status-ready')")
  await text('Passage 1')
  await click('Technical metadata')
  await until("[...document.querySelectorAll('pre')].some(el => el.textContent.includes('\"chunk_overlap\": 0'))")
  const inventory = await javascript('location.pathname.split("/").at(-1)')
  assert.ok(await javascript("[...document.querySelectorAll('pre')].some(el => el.textContent.includes('\"chunk_strategy\": \"fixed_size\"'))"))
  await goto(`/documents/${inventory}?chunk=${originalPassage}`)
  await text('Showing the cited passages from an earlier index')
  assert.equal(await javascript(`document.getElementById(${JSON.stringify(`chunk-${originalPassage}`)}).querySelector('p').textContent`), originalPassageText)
  await click('Browse current passages')
  await until("document.querySelector('article[id^=chunk-]') && !document.body.innerText.includes('Showing the cited passages from an earlier index')")

  await goto(`/search?repository=${repository}`)
  await fill('input[name=query]', 'verified inventory')
  await click('Search options')
  await click('Limit to specific documents')
  await until("Boolean([...document.querySelectorAll('label')].find(el => el.innerText.includes('inventory-original.txt') && el.querySelector('input[type=checkbox]')))")
  await javascript("[...document.querySelectorAll('label')].find(el => el.innerText.includes('inventory-original.txt') && el.querySelector('input[type=checkbox]')).querySelector('input').click()")
  await fill('input[name=top_k]', '3')
  await fill('input[name=min_score]', '0')
  await click('Search content')
  await text('for “verified inventory”')
  await link('inventory-original.txt')
  await text('Cited passage')

  await goto(`/compare?repository=${repository}&a=${inventory}`)
  await until('location.pathname === "/"')
  await text('Document library')
  await goto(`/embeddings/${repository}`)
  await text('embedded passages')
  await choose('Select a passage', 'inventory-original.txt')
  await link('inventory-original.txt')
  await text('Cited passage')

  const primaryHeader = `(() => {
    const header = document.querySelector('nav[aria-label=Primary]').closest('header');
    return [header.className, getComputedStyle(header).position, header.querySelector('a[aria-label=Home]').className,
      getComputedStyle(header.querySelector('nav a svg')).display];
  })()`
  const libraryHeader = await javascript(primaryHeader)
  await goto(`/ask?repository=${repository}`)
  await click('New conversation')
  await fill('#ask-create-conversation input[name=title]', 'Side chat')
  await click('Start conversation')
  await until("document.querySelector('#ask-history [aria-current=true]')?.textContent === 'Side chat'")
  await click('New conversation')
  await fill('#ask-create-conversation input[name=title]', '')
  await click('Start conversation')
  await until("document.querySelector('#ask-history [aria-current=true]')?.textContent === 'New Chat'")
  await text('Ask a question about your indexed documents.')
  assert.deepEqual(await javascript(primaryHeader), libraryHeader)
  assert.doesNotMatch(await javascript("document.querySelector('section[aria-label=Conversation]').innerText"), /New Chat/)
  assert.ok(await javascript("[...document.querySelectorAll('.ask-history-row')].every(row => row.querySelector('button[aria-haspopup=dialog]'))"))
  assert.doesNotMatch(await javascript("document.querySelector('.ask-composer-tools').textContent"), /prompt library/i)
  await enterQuestion('What is the verified inventory?')
  await until("[...document.querySelectorAll('article[aria-label=\"Assistant answer\"] summary')].some(el => /confidence/i.test(el.textContent))")
  await until("[...document.querySelectorAll('.ws-prose a[aria-label^=Citation]')].some(el => el.parentElement.parentElement.textContent === '【1】')")
  assert.ok(await javascript("[...document.querySelectorAll('.ws-prose a[aria-label^=Citation]')].some(el => el.parentElement.parentElement.textContent === '[1]')"))
  await text('Sources (')
  await click('Sources (')
  await until("document.querySelector('article[aria-label=\"Assistant answer\"] details[open] ul a')")
  await click('Sources (')
  await click('Rate answer')
  await fill('textarea[name=comment]', 'The sources were useful.')
  await click('Send feedback')
  await text('Feedback recorded.')
  await click('Share answer')
  await fill('input[name=days]', '3')
  await click('Create public link')
  await until("document.querySelector('input[readonly]')?.value.includes('/share/')")
  const answerUrl = await javascript("document.querySelector('input[readonly]').value")
  await click('Answer options')
  await choose('Mode', 'Agent')
  await enterQuestion('How do the inventory figures differ?')
  await text('Agent activity')
  await until("[...document.querySelectorAll('article[aria-label=\"Assistant answer\"]')].length === 2")
  await click('Answer options')
  await javascript("[...document.querySelectorAll('label')].find(el => el.textContent.includes('Stream answers')).querySelector('input').click()")
  await enterQuestion('What is the refund window?')
  await until("[...document.querySelectorAll('article[aria-label=\"Assistant answer\"]')].length === 3")
  await fill('input[aria-label="Search conversations"]', 'no chat has this title')
  await text('No matching conversations.')
  await fill('input[aria-label="Search conversations"]', '')
  await until("document.querySelector('#ask-history [aria-current=true]')")
  const sidebarToggle = "document.querySelector('.ask-composer-tools button[aria-controls=ask-history]')"
  assert.ok(await javascript(`${sidebarToggle}?.nextElementSibling.querySelector('summary').textContent.includes('Answer options')`))
  await javascript(`${sidebarToggle}.click()`)
  await until(`${sidebarToggle}.getAttribute('aria-expanded') === 'false'`)
  await click('Show conversations')
  await call('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true })
  await click('Conversation settings for Side chat')
  await until("document.querySelector('dialog[open] input[name=title]')?.value === 'Side chat'")
  assert.ok(await javascript(`(() => {
    const settings = document.querySelector('dialog[open]').getBoundingClientRect();
    return settings.left >= 0 && settings.right <= window.innerWidth && settings.top >= 0 && settings.bottom <= window.innerHeight;
  })()`))
  await click('Close conversation settings')
  await until("!document.querySelector('dialog[open]')")
  await click('Hide conversations')
  assert.ok(await javascript(`${sidebarToggle}.getBoundingClientRect().right <= ${sidebarToggle}.nextElementSibling.getBoundingClientRect().left`))
  assert.ok(await javascript('document.documentElement.scrollWidth <= window.innerWidth'))
  assert.ok(await javascript(`(() => {
    const transcript = document.querySelector('.ask-transcript');
    const composer = document.querySelector('.ask-composer').getBoundingClientRect();
    return transcript.scrollHeight > transcript.clientHeight && composer.bottom <= window.innerHeight;
  })()`))
  await javascript("document.querySelector('.ask-transcript').scrollTop = 0")
  await click('Jump to latest')
  await until(`(() => {
    const transcript = document.querySelector('.ask-transcript');
    return transcript.scrollHeight - transcript.clientHeight - transcript.scrollTop < 2;
  })()`)
  await call('Emulation.clearDeviceMetricsOverride')
  await click('Show conversations')
  const activeChatTitle = await javascript("document.querySelector('#ask-history [aria-current=true]').textContent")
  await click('Conversation settings for Side chat')
  await until("document.querySelector('dialog[open] input[name=title]')?.value === 'Side chat'")
  await fill('dialog[open] input[name=title]', 'Renamed side chat')
  await click('Rename conversation')
  await until("document.querySelector('dialog[open] input[name=title]')?.value === 'Renamed side chat'")
  assert.equal(await javascript("document.querySelector('#ask-history [aria-current=true]').textContent"), activeChatTitle)
  await click('Delete conversation')
  await until("!document.querySelector('button[aria-label=\"Conversation settings for Renamed side chat\"]')")
  assert.equal(await javascript("document.querySelector('#ask-history [aria-current=true]').textContent"), activeChatTitle)
  await click(`Conversation settings for ${activeChatTitle}`)
  await fill('dialog[open] input[name=title]', 'Inventory conversation')
  await click('Rename conversation')
  await until("document.querySelector('#ask-history [aria-current=true]')?.textContent === 'Inventory conversation'")
  await click('Export Markdown')
  await waitForDownload('Inventory conversation.md', 'What is the verified inventory?')
  await click('Share conversation')
  await click('Create public link')
  await until("document.querySelector('dialog[open] input[readonly]')?.value.includes('/share/')")
  const conversationUrl = await javascript("document.querySelector('dialog[open] input[readonly]').value")

  await goto(`/?repository=${repository}`)
  await until("document.querySelector('button[aria-label=\"Repository settings\"]')")
  assert.ok(await javascript(`(() => {
    const settings = document.querySelector('button[aria-label="Repository settings"]');
    const share = document.querySelector('button[aria-label="Share repository"]');
    return settings.parentElement === share.parentElement && settings.parentElement.previousElementSibling.matches('h2') &&
      ![...document.querySelectorAll('main summary')].some(el => ['Repository settings', 'Share repository'].includes(el.textContent));
  })()`))
  assert.ok(await javascript(`(() => {
    const repositories = document.querySelector('aside[aria-label="Repositories"]');
    return repositories.querySelector('button').getBoundingClientRect().right <= repositories.getBoundingClientRect().right;
  })()`))
  await click('Share repository')
  await until("document.querySelector('dialog[open] h2')?.textContent === 'Share repository'")
  await call('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true })
  assert.ok(await javascript(`(() => {
    const dialog = document.querySelector('dialog[open]').getBoundingClientRect();
    return dialog.left >= 0 && dialog.right <= window.innerWidth && dialog.top >= 0 && dialog.bottom <= window.innerHeight;
  })()`))
  await call('Emulation.clearDeviceMetricsOverride')
  await click('Create public link')
  await until("document.querySelector('dialog[open] input[readonly]')?.value.includes('/share/')")
  const repositoryUrl = await javascript("document.querySelector('dialog[open] input[readonly]').value")
  await call('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 })
  await call('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 })
  await until("!document.querySelector('dialog[open]') && document.activeElement.getAttribute('aria-label') === 'Share repository'")

  await newTab()
  for (const [url, expected] of [[answerUrl, 'What is the verified inventory?'], [conversationUrl, 'What is the refund window?'], [repositoryUrl, 'revised.txt']]) {
    await goto(url)
    await text(expected)
    assert.equal(await javascript(`sessionStorage.getItem(${JSON.stringify(storageKey)})`), null)
  }

  target = privateTab
  await goto('/shares')
  await choose('Link type', 'Answer')
  await until("[...document.querySelectorAll('[aria-label=\"Share links\"] li')].some(item => /[1-9]\\d* views/.test(item.textContent))")
  await click('Revoke link')
  await text('revoked')
  await newTab()
  await goto(answerUrl)
  await text('has expired or was revoked')

  target = privateTab
  await goto('/status')
  await text('ready · inline ingestion')
  await call('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true })
  assert.ok(await javascript('document.documentElement.scrollWidth <= window.innerWidth'))
  assert.deepEqual(await javascript("[...document.querySelectorAll('nav[aria-label=Primary] a')].map(link => link.getAttribute('aria-label'))"),
    ['Library', 'Ask', 'Search'])
  await javascript("document.querySelector('header details summary').click()")
  await until("document.querySelector('header details[open] a[href=\"/shares\"]')?.getClientRects().length")
  await javascript("document.querySelector('header details[open] summary').click()")
  await call('Emulation.clearDeviceMetricsOverride')
  await javascript(`(() => {
    const key = ${JSON.stringify(storageKey)};
    const pair = JSON.parse(sessionStorage.getItem(key));
    pair.access_token = 'rejected-access-token';
    sessionStorage.setItem(key, JSON.stringify(pair));
  })()`)
  await call('Page.reload')
  await text('System status')
  assert.ok(requests.some(({ method, url }) => method === 'POST' && new URL(url).pathname === api + '/auth/refresh'))
  await goto(`/ask?repository=${repository}`)
  await text('Inventory conversation')
  await text('What is the refund window?')
  await click('Conversation settings for Inventory conversation')
  await click('Delete conversation')
  await text('No saved conversations')
  await goto(`/documents/${inventory}`)
  await click('Manage document')
  await click('Delete document')
  await text('1 documents · 1 ready')
  await click('Repository settings')
  await until("document.querySelector('dialog[open] h2')?.textContent === 'Repository settings'")
  await fill('dialog[open] input[name=name]', repositoryName + ' renamed')
  await click('Rename repository')
  await until(`!document.querySelector('dialog[open]') &&
    document.querySelector('section[aria-label="Repository documents"] h2')?.textContent === ${JSON.stringify(repositoryName + ' renamed')}`)
  await click('Repository settings')
  await click('Delete repository')
  await text('Delete this repository?')
  await click('Cancel')
  await click('Delete repository')
  await click('Delete permanently')
  await until(`!document.body.innerText.includes(${JSON.stringify(repositoryName)})`)

  const signedIn = await javascript(`JSON.parse(sessionStorage.getItem(${JSON.stringify(storageKey)}))`)
  await javascript(`(${byText('header summary', username)}).click()`)
  await click('Log out')
  await text('You have been signed out.')
  await until('location.pathname === "/login"')
  await javascript(`window.testTokens = ${JSON.stringify(signedIn)}`)
  assert.equal(await javascript(`fetch('${api}/users/me', { headers: { Authorization: 'Bearer ' + window.testTokens.access_token } }).then(r => r.status)`), 401)
  assert.equal(await javascript(`fetch('${api}/auth/refresh', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({refresh_token: window.testTokens.refresh_token}) }).then(r => r.status)`), 401)
  console.log('Browser integration passed against FastAPI and PostgreSQL.')
} finally {
  if (browser.exitCode === null) {
    await call('Browser.close', {}, null).catch(() => browser.kill())
    await Promise.race([new Promise((done) => browser.once('exit', done)), delay(800)])
  }
  await rm(profile, { recursive: true, force: true, maxRetries: 8, retryDelay: 100 })
}
