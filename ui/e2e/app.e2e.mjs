// Сквозная проверка интерфейса с настоящим Python за ним (запускает tests/test_ui_e2e.py).
// Аргументы: адрес моста, папка для снимков экрана, ключ API для проверки.
// Печатает JSON с итогами шагов; проверки файлов и запросов — на стороне Python.

import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'

const require = createRequire(process.env.PLAYWRIGHT_MODULE || import.meta.url)
const { chromium } = require('playwright')

const [base, shots, key] = process.argv.slice(2)
const bridge = readFileSync(new URL('./bridge.js', import.meta.url), 'utf8')
const browser = await chromium.launch()
const results = {}
const errors = []

async function open(view, size) {
  const page = await browser.newPage({ viewport: size })
  page.on('pageerror', (error) => errors.push(`${view}: ${error}`))
  page.on('console', (message) => message.type() === 'error' && errors.push(`${view}: ${message.text()}`))
  await page.addInitScript(bridge)
  await page.goto(`${base}/index.html${view === 'main' ? '' : `?view=${view}`}`)
  return page
}

try {
  // Главное окно: состояние из Python.
  const main = await open('main', { width: 1100, height: 760 })
  await main.getByRole('heading', { level: 1 }).waitFor()
  results.heading = await main.getByRole('heading', { level: 1 }).textContent()
  results.llmCard = await main.getByText('DeepSeek').first().textContent()

  // Сопряжение вынесено в левое меню. При уходе со страницы код становится недействительным.
  const sidebar = main.getByRole('navigation', { name: 'Разделы' })
  results.sidebarVersion = await sidebar.getByTitle('Установленная версия Джарвиса').textContent()
  results.duplicateVoiceStatus = await sidebar.getByText(results.heading, { exact: true }).count()
  const phone = sidebar.getByRole('button', { name: 'Телефон', exact: true })
  await phone.click()
  await main.getByRole('heading', { level: 1, name: 'Телефон' }).waitFor()
  await main.getByText('Доступ выключен', { exact: true }).waitFor()
  const askOnPhone = main.getByRole('switch', { name: 'Подтверждать рискованные действия' })
  results.phoneDirect = !(await askOnPhone.isChecked())
  const shutdownNotice = main.getByText('Выключение ПК всегда нужно подтвердить на телефоне.')
  await shutdownNotice.waitFor()
  await main.screenshot({ path: `${shots}/e2e-phone.png` })
  await main.getByRole('button', { name: 'Включить доступ', exact: true }).click()
  await main.getByRole('button', { name: 'Показать QR-код', exact: true }).click()
  results.savedAddress = await main.evaluate(async () => (await window.pywebview.api.phone_control('status')).saved_address)
  const qr = main.getByRole('img', { name: 'Одноразовый QR-код для привязки телефона' })
  await qr.waitFor()
  results.phoneQR = await qr.evaluate((img) => img.complete && img.naturalWidth >= 200)
  await main.screenshot({ path: `${shots}/e2e-phone-qr.png` })
  await sidebar.getByRole('button', { name: 'Главная' }).click()
  await main.getByRole('button', { name: 'Включить Live' }).waitFor()
  await phone.getByTitle('Доступ с телефона включён').waitFor()
  await main.waitForFunction(async () => !(await window.pywebview.api.phone_control('status')).seconds)
  results.phoneCancelled = true
  results.phoneOnHome = await main.getByRole('button', { name: 'Отключить доступ' }).isVisible()
  await main.screenshot({ path: `${shots}/e2e-home-phone-enabled.png`, animations: 'disabled' })
  await phone.click()
  await main.getByRole('button', { name: 'Отключить доступ' }).click()
  await main.getByText('Доступ выключен', { exact: true }).waitFor()

  await askOnPhone.click()
  await main.getByRole('switch', { name: 'Подтверждать рискованные действия', checked: true }).waitFor()
  await shutdownNotice.waitFor()

  // Настройки: ChatGPT с ключом — проверка связи и сохранение.
  await main.getByRole('button', { name: 'Настройки' }).click()
  const saveSettings = main.getByRole('button', { name: 'Сохранить', exact: true })
  await saveSettings.waitFor()
  const top = await saveSettings.boundingBox()
  await main.getByRole('radio', { name: /OpenCode Go/ }).click()
  results.phoneInSettings = await main.getByRole('button', { name: 'Включить доступ' }).count()
  results.go = await main.getByLabel('Модель', { exact: true }).inputValue()
  await main.getByRole('combobox', { name: 'Модель', exact: true }).scrollIntoViewIfNeeded()
  await main.screenshot({ path: `${shots}/e2e-go.png` })
  await main.getByRole('radio', { name: /OpenCode Models/ }).click()
  results.paid = await main.getByLabel('Модель', { exact: true }).inputValue()
  await main.getByRole('radio', { name: /ChatGPT/ }).click()
  await main.getByLabel('Ключ API').fill(key)
  await main.getByRole('button', { name: 'Проверить', exact: true }).click()
  await main.getByRole('status').waitFor({ timeout: 15000 })
  results.check = await main.getByRole('status').textContent()
  const model = main.getByLabel('Модель', { exact: true })
  const effort = main.getByLabel('Уровень рассуждений')
  results.lunaLevel = await effort.inputValue()
  await model.selectOption('gpt-6.1-terra')
  results.terraLevel = await effort.inputValue()
  await main.getByRole('button', { name: 'Проверить', exact: true }).click()
  await main.getByRole('status').waitFor({ timeout: 15000 })
  await model.selectOption('gpt-6.3-astra')
  results.astraLevel = await effort.inputValue()
  await main.getByRole('button', { name: 'Проверить', exact: true }).click()
  await main.getByRole('status').waitFor({ timeout: 15000 })
  results.astraCheck = await main.getByRole('status').textContent()
  await main.getByRole('button', { name: 'Использовать ChatGPT' }).click()
  await main.getByText(/^Сохранено/).waitFor({ timeout: 15000 })
  results.saved = await main.getByText(/^Сохранено/).textContent()
  results.chatgptTile = await main.getByRole('radio', { name: /ChatGPT/ }).textContent()
  results.keyPlaceholder = await main.getByLabel('Ключ API').getAttribute('placeholder')
  await main.screenshot({ path: `${shots}/e2e-settings.png` })

  // Сохранение модели, затем уровня без смены модели и повторного ввода ключа.
  await model.selectOption('gpt-6.1-terra')
  const saveProfile = main.getByRole('button', { name: 'Сохранить профиль', exact: true })
  await saveProfile.click()
  await main.getByText(/^Сохранено.*gpt-6\.1-terra/).waitFor()
  await effort.evaluate(el => el.scrollIntoView({ block: 'center' }))
  await main.screenshot({ path: `${shots}/e2e-terra.png` })
  await effort.selectOption('high')
  results.effortChanged = await saveProfile.isEnabled()
  await main.getByRole('button', { name: 'Проверить', exact: true }).click()
  await main.getByRole('status').waitFor({ timeout: 15000 })

  const autoScreen = main.getByRole('switch', { name: 'Автоматически показывать экран' })
  const askShell = main.getByRole('switch', { name: 'Подтверждать команды PowerShell' })
  const access = main.getByRole('radiogroup', { name: 'Доступ к ПК в Live' })
  const liveAccess = async () => main.evaluate(async () => (await window.pywebview.api.get_settings()).general)
  const setAccess = async (name) => {
    await access.getByRole('radio', { name }).click()
    await access.getByRole('radio', { name, checked: true }).waitFor()
    return liveAccess()
  }
  results.accessDefault = await access.getByRole('radio', { name: 'Спрашивать' }).isChecked()
  const month = await setAccess('На 30 дней')
  results.accessSeconds = month.live_access_until - Math.floor(Date.now() / 1000)
  await main.getByText(/Затем включится «Спрашивать»/).waitFor()
  await access.evaluate(el => el.scrollIntoView({ block: 'center' }))
  await main.screenshot({ path: `${shots}/e2e-live-access.png`, animations: 'disabled' })
  const full = await setAccess('Полный доступ')
  results.fullAccess = full.live_access === 'full' && full.live_access_until === 0
  await setAccess('Спрашивать')
  results.screenDefaults = await autoScreen.isChecked() && !(await askShell.isChecked())
  await autoScreen.evaluate(el => el.scrollIntoView({ block: 'center' }))
  await main.screenshot({ path: `${shots}/e2e-security.png` })
  const liveView = main.getByRole('radiogroup', { name: 'Экран в Live' })
  results.autoView = await liveView.getByRole('radio', { name: 'Авто' }).isChecked()
  await liveView.evaluate(el => el.scrollIntoView({ block: 'center' }))
  await main.screenshot({ path: `${shots}/e2e-live-view.png`, animations: 'disabled' })
  await liveView.getByRole('radio', { name: 'Только элементы' }).click()
  await main.getByText(/не делает снимков в Live/).waitFor()
  await autoScreen.click()
  await askShell.click()

  // Сохранение после прокрутки, в том числе в самом маленьком окне Windows.
  const settings = main.getByRole('region', { name: 'Параметры Джарвиса' })
  await main.getByRole('radio', { name: 'OpenAI', exact: true }).click()
  await main.getByRole('combobox', { name: 'Голос OpenAI' }).selectOption('marin')
  await main.getByRole('textbox', { name: 'Манера речи' }).fill('Говори спокойно.')
  await saveSettings.click()
  await main.getByText('Изменения сохранены', { exact: true }).waitFor()
  await main.getByRole('button', { name: 'Перезапустить', exact: true }).waitFor()
  results.savedLevel = await saveProfile.isDisabled() && await effort.inputValue()
  const middle = await saveSettings.boundingBox()
  await main.screenshot({ path: `${shots}/e2e-save-voice.png` })
  await main.setViewportSize({ width: 880, height: 600 })
  await settings.evaluate(el => { el.scrollTop = el.scrollHeight })
  const bottom = await saveSettings.boundingBox()
  const area = await settings.boundingBox()
  results.pinnedSave = top.y === middle.y && top.x === middle.x && bottom.y + bottom.height <= 600 &&
    bottom.x + bottom.width <= 880 && bottom.y >= area.y + area.height &&
    await settings.evaluate(el => el.scrollTop > 1000 && el.scrollWidth <= el.clientWidth)
  await saveSettings.click()
  await main.screenshot({ path: `${shots}/e2e-save-bottom.png` })
  await main.setViewportSize({ width: 1100, height: 760 })

  // Тема сохраняется в config.yaml и сразу применяется.
  await main.getByRole('radio', { name: 'Светлая' }).click()
  await main.waitForFunction(() => document.documentElement.dataset.theme === 'light')
  results.theme = await main.evaluate(() => document.documentElement.dataset.theme)

  // Настоящий клик в центре шара должен остановить ассистента, а не только спрятать окно.
  await main.getByRole('radio', { name: 'Сфера', exact: true }).click()
  const overlay = await open('overlay', { width: 440, height: 420 })
  const orb = overlay.getByRole('button', { name: 'Остановить ассистента' })
  await orb.waitFor({ timeout: 5000 })
  await overlay.evaluate(() => window.pywebview.api.voice_listen())
  await overlay.locator('.orb-present').waitFor({ timeout: 5000 })
  await orb.click()
  results.orbStop = await overlay.getByText('Остановлено', { exact: true }).first().innerText({ timeout: 5000 })
  await overlay.locator('.orb-present').waitFor({ state: 'detached', timeout: 5000 })

  // С главной включаем Live режим. Клик по сфере должен выключить и сам режим.
  await main.getByRole('button', { name: 'Главная' }).click()
  await main.getByRole('button', { name: 'Включить Live' }).click()
  await main.getByRole('button', { name: 'Выключить Live' }).waitFor({ timeout: 5000 })
  await overlay.locator('.orb-present').waitFor({ timeout: 5000 })
  await overlay.getByText('Live ·', { exact: true }).waitFor({ timeout: 5000 })
  results.live = await main.evaluate(async () => (await window.pywebview.api.get_state()).voice.live)
  await main.screenshot({ path: `${shots}/e2e-live.png` })
  const chooseLive = async (name) => {
    const button = main.getByRole('button', { name, exact: true })
    await button.click()
    await main.getByRole('button', { name, exact: true, pressed: true }).waitFor({ timeout: 5000 })
  }
  await chooseLive('Показать план')
  await main.evaluate(() => window.pywebview.api.send_text('выключи компьютер'))
  await main.getByText('План без выполнения', { exact: true }).waitFor({ timeout: 5000 })
  await main.screenshot({ path: `${shots}/e2e-plan.png` })
  await chooseLive('Подсказывать')
  await main.evaluate(() => window.pywebview.api.send_text('громкость на сорок'))
  const next = main.getByRole('button', { name: 'Дальше', exact: true })
  await next.waitFor({ timeout: 5000 })
  await main.getByRole('button', { name: 'Приостановить', exact: true }).click()
  await main.getByRole('heading', { name: 'Задача на паузе', exact: true }).waitFor({ timeout: 5000 })
  await main.getByRole('button', { name: 'Продолжить задачу' }).click()
  await next.waitFor({ timeout: 5000 })
  await main.getByRole('heading', { name: 'Ваш ход', exact: true }).waitFor({ timeout: 5000 })
  await main.screenshot({ path: `${shots}/e2e-guide.png` })
  await main.getByLabel('Уточнение задачи').fill('который час')
  await main.getByRole('button', { name: 'Уточнить', exact: true }).click()
  await main.locator('li[aria-current="step"]').filter({ hasText: /время/i }).waitFor({ timeout: 5000 })
  await next.click()
  await main.getByText('Конец подсказок', { exact: true }).waitFor({ timeout: 5000 })
  await chooseLive('Выполнить')
  results.liveModes = await main.evaluate(async () => (await window.pywebview.api.get_state()).live_task.mode)
  await orb.click()
  await main.getByRole('button', { name: 'Включить Live' }).waitFor({ timeout: 5000 })
  results.afterStop = await main.evaluate(async () => (await window.pywebview.api.get_state()).voice.live)

  // Быстрый чат: команда выполняется конвейером, ход приходит событиями.
  const chat = await open('chat', { width: 620, height: 400 })
  await chat.getByLabel('Команда').fill('сделай громче')
  await chat.keyboard.press('Enter')
  await chat.getByText(/^Готово/).waitFor({ timeout: 15000 })
  results.chatSteps = await chat.locator('li').first().textContent()
  // «Стоп» текстом — не команда (раньше — пауза музыки), а остановка ассистента.
  await chat.getByLabel('Команда').fill('стоп')
  await chat.keyboard.press('Enter')
  await chat.getByText('Остановлено').first().waitFor({ timeout: 5000 })
  results.chatStop = await chat.locator('li').last().textContent()
  await chat.screenshot({ path: `${shots}/e2e-chat.png` })

  // Главная получила эту команду в «Последних».
  await main.getByRole('button', { name: 'Главная' }).click()
  await main.getByText('сделай громче').first().waitFor({ timeout: 5000 })
  results.recent = await main.getByText('сделай громче').first().textContent()
  await main.screenshot({ path: `${shots}/e2e-home.png` })

  // История: фраза из журнала с её действием; подробности по щелчку.
  await main.getByRole('button', { name: 'История' }).click()
  await main.getByText('сделай громче').first().click()
  await main.getByText(/^volume_change\(/).waitFor({ timeout: 5000 })
  results.historyDay = await main.getByRole('region').first().getAttribute('aria-label')
  results.historyAction = await main.getByText(/^volume_change\(/).textContent()
  await main.waitForTimeout(300) // подробности появляются плавно
  await main.screenshot({ path: `${shots}/e2e-history.png` })

  // Команды: новая команда в редакторе — проверка фразы настоящим матчером и сохранение в my.yaml.
  await main.getByRole('button', { name: 'Команды' }).click()
  await main.getByRole('button', { name: 'Новая команда' }).first().click()
  const phrase = main.getByLabel('Новая фраза')
  await phrase.fill('проверка редактора')
  await phrase.press('Enter')
  await main.getByRole('button', { name: 'Действие', exact: true }).click()
  await main.getByLabel('Действие', { exact: true }).selectOption('say')
  await main.getByLabel('text', { exact: true }).fill('Редактор работает')
  await main.getByLabel('Проверочная фраза').fill('проверка редактора')
  await main.getByRole('button', { name: 'Проверить', exact: true }).click()
  results.commandTest = await main.getByLabel('Результат проверки').textContent()
  await main.getByRole('button', { name: 'Сохранить' }).click()
  const saved = main.getByRole('navigation', { name: 'Паки команд' }).getByRole('button', { name: /проверка редактора/ })
  await saved.waitFor({ timeout: 5000 })
  results.commandId = await main.locator('h1 + div code').first().textContent()
  await main.screenshot({ path: `${shots}/e2e-commands.png` })

  // Обновления: «Проверить сейчас» спрашивает Python (вместо GitHub — подделка), на главной — баннер.
  await main.getByRole('button', { name: 'Настройки' }).click()
  await main.getByRole('button', { name: 'Проверить сейчас' }).click()
  await main.getByText('Доступна версия 0.7.0').waitFor({ timeout: 5000 })
  await main.getByRole('button', { name: 'Главная' }).click()
  const banner = main.getByRole('status', { name: 'Обновление' })
  await banner.waitFor({ timeout: 5000 })
  results.updateBanner = await banner.textContent()
  await main.screenshot({ path: `${shots}/e2e-update.png` })
} catch (error) {
  errors.push(String(error))
  for (const [index, page] of browser.contexts().flatMap((context) => context.pages()).entries()) {
    await page.screenshot({ path: `${shots}/e2e-error-${index}.png` }).catch(() => {})
  }
} finally {
  await browser.close()
}
console.log(JSON.stringify({ results, errors }))
