import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

const origin = process.argv[2]
const chrome = process.env.CHROME_BIN || (process.platform === 'darwin'
  ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
  : 'chromium')
const profile = await mkdtemp(resolve(tmpdir(), 'research-browser-'))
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
    if (message.method === 'Network.requestWillBeSent') {
      const { url, method, headers } = message.params.request
      requests.push({ url, method, headers })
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
    browser.stdio[3].write(JSON.stringify({ id: current, method, params, sessionId }) + '\0')
  })
}

async function javascript(expression) {
  const reply = await call('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })
  assert.ok(!reply.exceptionDetails, reply.exceptionDetails?.exception?.description)
  return reply.result.value
}

async function until(expression) {
  const deadline = Date.now() + 10_000
  while (Date.now() < deadline) {
    const ready = await javascript(`Boolean(${expression})`)
    if (ready) return ready
    await delay(50)
  }
  throw new Error(`Timed out waiting for ${expression}\n${await javascript('document.body.innerText')}`)
}

const text = (value) => until(`document.body?.innerText.includes(${JSON.stringify(value)})`)
const button = (value) => `[...document.querySelectorAll('button')].find(el => el.textContent.trim() === ${JSON.stringify(value)})`

async function click(label) {
  await until(`${button(label)} && !${button(label)}.disabled`)
  await javascript(`${button(label)}.click()`)
}

function fill(selector, value) {
  return javascript(`(() => {
    const field = document.querySelector(${JSON.stringify(selector)})
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), 'value').set.call(field, ${JSON.stringify(value)})
    field.dispatchEvent(new Event('input', { bubbles: true }))
  })()`)
}

async function scenario(name) {
  assert.equal(await javascript(`fetch('/_test/scenario/${name}', { method: 'POST' }).then(r => r.status)`), 204)
}

async function ask(question) {
  await fill('#research-question', question)
  await click('Start research')
}

const statusRequests = () => requests.filter(({ url, method }) =>
  method === 'GET' && /\/api\/documents\/research\/[0-9a-f-]+$/.test(url)).length

try {
  const { targetId } = await call('Target.createTarget', { url: 'about:blank' })
  target = (await call('Target.attachToTarget', { targetId, flatten: true })).sessionId
  await call('Page.enable')
  await call('Network.enable')
  await call('Page.navigate', { url: `${origin}/intelligence` })
  await until('document.querySelector(\'input[autocomplete="username"]\')')
  await fill('input[autocomplete="username"]', 'research-tester')
  await fill('input[autocomplete="current-password"]', 'synthetic-password')
  await javascript('document.querySelector("form button[type=submit]").click()')
  await text('Document Intelligence')
  await scenario('aggregate')
  await ask('What is the total reported amount?')
  await text('The synthetic network dropped the acknowledgement.')
  await call('Page.reload')
  await text('More research available')
  await text('Cumulative preview')
  assert.equal(await javascript('document.querySelector("thead th").innerText'), 'amount')
  await until('document.querySelector("tbody").innerText.includes("9007199254740993.01")')
  await click('Show all available activity')
  const initialActivity = await javascript(`[...document.querySelectorAll('section[aria-labelledby="research-activity"] li')].map(el => el.innerText.split('\\n')[0])`)
  assert.equal(initialActivity.filter((line) => line === 'Question and requested information identified').length, 1)
  assert.ok(initialActivity.includes('Evidence validation started'))
  await click('Continue research')
  await text('Research finished')
  await until('document.querySelector("tbody")?.innerText.includes("9007199254740993.01")')
  await text('9007199254740993.61 USD')
  await until('document.querySelector(\'[aria-label="Supported claims"] a\')')
  await click('Next page')
  await text('Result page 2')
  await text('USD 0.20')
  await click('Previous page')
  await text('Result page 1')
  await until('document.querySelector("tbody a")')
  await javascript('document.querySelector("tbody a").click()')
  await text('Version 1 (ID 11)')
  await until('document.querySelector("mark")?.textContent.includes("9007199254740993.01")')
  assert.match(await javascript('location.pathname'), /\/documents\/1\/versions\/11\/pages\/1$/)
  await until('document.querySelector(\'a[href="/intelligence"]\')')
  await javascript('[...document.querySelectorAll("a")].find(a => a.textContent.trim() === "Back to research").click()')
  await text('9007199254740993.61 USD')
  await journalStop()

  await scenario('delay-result')
  await call('Page.reload')
  await text('Loading validated results…')
  await until("fetch('/_test/scenario/result-ready', { method: 'POST' }).then(r => r.status === 204)")
  await scenario('clarification')
  await ask('Which register reports the amount?')
  await text('Clarification needed')
  await text('Which register should be used?')
  await scenario('send-result')
  await delay(250)
  assert.ok(!await javascript('document.body.innerText.includes("9007199254740993.61 USD")'))

  await scenario('insufficient')
  await ask('Which documents report an amount?')
  await text('Insufficient evidence')

  await scenario('conflict')
  await ask('Which value is reported for the amount?')
  await text('Conflicting values')
  await until('document.querySelectorAll("tbody a").length >= 2')

  await scenario('failure')
  await ask('Can you look up the reported amount?')
  await text('The model service timed out.')
  assert.ok(!await javascript('document.body.innerText.includes("Insufficient evidence")'))

  await scenario('slow')
  await ask('Look for the long-running result.')
  await text('Researching')
  await text('Research started')
  await call('Page.reload')
  await text('Researching')
  await until('document.querySelector("#research-question").value === "Look for the long-running result."')
  await click('Cancel research')
  await text('Cancellation requested')
  await scenario('release')
  await text('Cancelled')
  await journalStop()

  await scenario('slow')
  await ask('Look up the result before navigating away.')
  await text('Researching')
  await javascript('[...document.querySelectorAll("a")].find(a => a.textContent.trim() === "Document Library").click()')
  await until('location.pathname === "/library"')
  await journalStop()
  await javascript('[...document.querySelectorAll("a")].find(a => a.textContent.trim() === "Document Intelligence").click()')
  await text('Researching')
  await scenario('expired')
  await until('location.pathname === "/login"')
  await text('Your session expired or was revoked.')
  await scenario('release')

  const submissions = requests.filter(({ method, url }) => method === 'POST' && url.endsWith('/api/documents/research'))
  assert.equal(submissions.length, 8)
  const keys = submissions.map(({ headers }) => Object.entries(headers)
    .find(([name]) => name.toLowerCase() === 'idempotency-key')?.[1])
  assert.ok(keys[0])
  assert.equal(keys[0], keys[1], 'Reload should replay the unacknowledged submission with the same key.')
  assert.equal(new Set(keys).size, 7)
  assert.equal(requests.filter(({ url }) => url.endsWith('/continue')).length, 1)
  assert.equal(requests.filter(({ url }) => url.endsWith('/next-page')).length, 1)
  console.log(`Chrome verified seven research scenarios, replay after a lost acknowledgement, stale response protection, citations, and polling cleanup.`)
} finally {
  if (browser.exitCode === null) {
    await call('Browser.close', {}, null).catch(() => browser.kill())
    await Promise.race([new Promise((done) => browser.once('exit', done)), delay(800)])
  }
  await rm(profile, { recursive: true, force: true, maxRetries: 8, retryDelay: 100 })
}

async function journalStop() {
  await delay(350)
  const before = statusRequests()
  await delay(1300)
  assert.equal(statusRequests(), before, 'Expected status polling to stop.')
}
