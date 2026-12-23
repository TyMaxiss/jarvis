import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createMockApi } from '../lib/mock'
import type { AssistantApi } from '../lib/types'

const { call } = vi.hoisted(() => ({ call: vi.fn() }))
vi.mock('../lib/bridge', () => ({ call, onEvent: () => () => {} }))

import { SettingsPage, engineHint } from './Settings'

let api: AssistantApi

beforeEach(() => {
  api = createMockApi(() => {})
  call.mockReset()
  call.mockImplementation((method: keyof AssistantApi, ...args: unknown[]) =>
    (api[method] as (...a: unknown[]) => Promise<unknown>)(...args),
  )
})
afterEach(cleanup)

async function renderPage() {
  const state = await api.get_state()
  await act(async () => {
    render(<SettingsPage updates={state.update} />)
  })
}

describe('Доступ к ПК в Live', () => {
  it('применяет режим без перезапуска, срок приходит с ПК и не продлевается при записи других настроек', async () => {
    vi.useFakeTimers()
    try {
      vi.setSystemTime(new Date('2026-12-22T12:00:00Z'))
      await renderPage()
      expect(screen.getByRole('radio', { name: 'Спрашивать', checked: true })).toBeTruthy()
      await act(async () => { fireEvent.click(screen.getByRole('radio', { name: 'На 30 дней' })) })
      expect(call).toHaveBeenCalledWith('save_settings', { general: { live_access: 'month' } })
      expect(screen.getByText(/Затем включится «Спрашивать»/)).toBeTruthy()
      const end = (await api.get_settings()).general.live_access_until
      expect(end * 1000).toBe(Date.now() + 30 * 86400_000)
      // Переводим системное время, не прокручивая месяц работы индикатора микрофона.
      vi.setSystemTime((end - 1) * 1000)
      await act(async () => { fireEvent.click(screen.getByRole('switch', { name: 'Подтверждать команды PowerShell' })) })
      expect((await api.get_settings()).general.live_access_until).toBe(end)
      cleanup()
      await renderPage()
      expect(screen.getByRole('radio', { name: 'На 30 дней', checked: true })).toBeTruthy()
      await act(async () => { vi.advanceTimersByTime(1000) })
      expect(screen.getByRole('radio', { name: 'Спрашивать', checked: true })).toBeTruthy()
      expect(screen.queryByText(/Затем включится/)).toBeNull()
      await act(async () => { fireEvent.click(screen.getByRole('radio', { name: 'Полный доступ' })) })
      expect(screen.getByRole('radio', { name: 'Полный доступ', checked: true })).toBeTruthy()
      expect((await api.get_settings()).general.live_access_until).toBe(0)
      await act(async () => { fireEvent.click(screen.getByRole('radio', { name: 'Спрашивать' })) })
      expect((await api.get_settings()).general.live_access).toBe('ask')
      expect(screen.queryByRole('button', { name: 'Перезапустить' })).toBeNull()
    } finally {
      vi.useRealTimers()
    }
  })

  it('при ошибке оставляет прежний режим и не повторяет выдачу прав через общую кнопку сохранения', async () => {
    await renderPage()
    const write = api.save_settings
    api.save_settings = async () => ({ ok: false, errors: ['Ошибка записи прав'], restart: false, settings: null })
    await act(async () => { fireEvent.click(screen.getByRole('radio', { name: 'Полный доступ' })) })
    expect(screen.getByRole('alert').textContent).toContain('Ошибка записи прав')
    expect(screen.getByRole('radio', { name: 'Спрашивать', checked: true })).toBeTruthy()
    api.save_settings = write
    call.mockClear()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Сохранить' })) })
    expect(call).not.toHaveBeenCalledWith('save_settings', { general: { live_access: 'full' } })
    expect((await api.get_settings()).general.live_access).toBe('ask')
    expect(screen.queryByText('Изменения сохранены')).toBeNull()
    await act(async () => { fireEvent.click(screen.getByRole('radio', { name: 'Полный доступ' })) })
    expect(screen.getByRole('radio', { name: 'Полный доступ', checked: true })).toBeTruthy()
    expect(screen.queryByRole('alert')).toBeNull()
  })
})

describe('SettingsPage', () => {
  it('меняет обработку экрана в Live отдельно от разрешения на показ', async () => {
    await renderPage()
    expect(screen.getByText(/Сначала Джарвис читает кнопки/)).toBeTruthy()
    await act(async () => { fireEvent.click(screen.getByRole('radio', { name: 'Только элементы' })) })
    expect(call).toHaveBeenCalledWith('save_settings', { llm: { live_view: 'tree' } })
    expect((await api.get_settings()).llm.auto_screen).toBe(true)
    cleanup()
    await renderPage()
    expect(screen.getByRole('radio', { name: 'Только элементы', checked: true })).toBeTruthy()
    expect(screen.getByText(/не делает снимков в Live/)).toBeTruthy()
    await act(async () => { fireEvent.click(screen.getByRole('radio', { name: 'Со снимком' })) })
    expect((await api.get_settings()).llm.live_view).toBe('image')
    expect(screen.getByText(/Проверки между шагами/)).toBeTruthy()
  })

  it('сразу сохраняет автоматический показ экрана и подтверждения PowerShell по отдельности', async () => {
    await renderPage()
    const auto = screen.getByRole('switch', { name: 'Автоматически показывать экран', checked: true })
    const ask = screen.getByRole('switch', { name: 'Подтверждать команды PowerShell', checked: false })
    expect((await api.get_state()).llm.screen_mode).toBe('image')
    await act(async () => { fireEvent.click(auto) })
    expect(call).toHaveBeenCalledWith('save_settings', { llm: { auto_screen: false } })
    expect((await api.get_state()).llm.screen_mode).toBe('request')
    await act(async () => { fireEvent.click(ask) })
    expect(call).toHaveBeenCalledWith('save_settings', { general: { confirm_powershell: true } })
    cleanup()
    await renderPage()
    expect(screen.getByRole('switch', { name: 'Автоматически показывать экран', checked: false })).toBeTruthy()
    expect(screen.getByRole('switch', { name: 'Подтверждать команды PowerShell', checked: true })).toBeTruthy()
  })

  it('общая кнопка сразу записывает последнее значение ползунка и ключ выбранного голоса', async () => {
    await renderPage()
    await act(async () => { fireEvent.click(screen.getByRole('radio', { name: 'OpenAI' })) })
    const key = screen.getByLabelText('Ключ голоса') as HTMLInputElement
    fireEvent.change(key, { target: { value: 'sk-test-1234abcd' } })
    const slider = screen.getByRole('slider', { name: 'Скорость речи' })
    for (const value of ['1.1', '1.2']) fireEvent.change(slider, { target: { value } })
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Сохранить' })) })
    expect(call).toHaveBeenCalledWith('save_settings', { tts: { rate: 1.2 } })
    expect(call).not.toHaveBeenCalledWith('save_settings', { tts: { rate: 1.1 } })
    expect(call).toHaveBeenCalledWith('tts_save_key', 'openai', 'sk-test-1234abcd')
    expect(key.value).toBe('')
    expect(screen.getByText('Изменения сохранены')).toBeTruthy()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Сохранить' })) })
    expect(call.mock.calls.filter(([action]) => action === 'tts_save_key')).toHaveLength(1)
  })

  it('общая кнопка сохраняет изменённый профиль, просмотр чужой карточки ничего не переключает', async () => {
    await renderPage()
    const save = screen.getByRole('button', { name: 'Сохранить' })
    fireEvent.click(screen.getByRole('radio', { name: /ChatGPT/ }))
    await act(async () => { fireEvent.click(save) })
    expect(call.mock.calls.some(([name]) => name === 'llm_save')).toBe(false)
    fireEvent.change(screen.getByLabelText('Ключ API'), { target: { value: 'sk-profile-test-7777' } })
    await act(async () => { fireEvent.click(save) })
    expect(call).toHaveBeenCalledWith('llm_save', expect.objectContaining({ profile: 'openai', key: 'sk-profile-test-7777' }))
    expect((screen.getByLabelText('Ключ API') as HTMLInputElement).value).toBe('')
  })

  it('общая кнопка сохраняет один уровень, он остаётся после открытия настроек', async () => {
    const chat = { profile: 'openai', model: 'gpt-6.1-terra', base_url: '', key: 'sk-test-1234abcd' }
    await api.llm_save(chat)
    await renderPage()
    fireEvent.change(screen.getByLabelText('Уровень рассуждений'), { target: { value: 'high' } })
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Сохранить' })) })
    expect(call).toHaveBeenCalledWith('llm_save', { ...chat, key: '', effort: 'high' })
    cleanup()
    await renderPage()
    expect((screen.getByLabelText('Уровень рассуждений') as HTMLSelectElement).value).toBe('high')
    expect((screen.getByRole('button', { name: 'Сохранить профиль' }) as HTMLButtonElement).disabled).toBe(true)
  })

  it('предупреждает о двух разных ключах OpenAI без перезаписи', async () => {
    await renderPage()
    fireEvent.click(screen.getByRole('radio', { name: /ChatGPT/ }))
    fireEvent.change(screen.getByLabelText('Ключ API'), { target: { value: 'sk-profile-test-3333' } })
    await act(async () => { fireEvent.click(screen.getByRole('radio', { name: 'OpenAI' })) })
    fireEvent.change(screen.getByLabelText('Ключ голоса'), { target: { value: 'sk-voice-test-5555' } })
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Сохранить' })) })
    expect(screen.getByText(/Ключ OpenAI указан дважды/)).toBeTruthy()
    expect(call.mock.calls.filter(([action]) => ['llm_save', 'tts_save_key'].includes(action))).toHaveLength(0)
  })

  it('перезапуск ждёт записи, при ошибке остаётся в настройках', async () => {
    const original = api.get_settings
    api.get_settings = async () => ({ ...await original(), restart_pending: true })
    await renderPage()
    const restart = screen.getByRole('button', { name: 'Перезапустить' })
    const slider = screen.getByRole('slider', { name: 'Громкость голоса' })
    const write = api.save_settings
    api.save_settings = async () => ({ ok: false, errors: ['Ошибка записи'], restart: false, settings: null })
    fireEvent.change(slider, { target: { value: '0.5' } })
    await act(async () => { fireEvent.click(restart) })
    expect(call).not.toHaveBeenCalledWith('restart')
    expect(screen.getByRole('alert').textContent).toContain('Ошибка записи')
    expect(screen.queryByText('Изменения сохранены')).toBeNull()
    let written = false
    api.save_settings = async patch => {
      const result = await write(patch)
      written = true
      return result
    }
    api.restart = async () => { expect(written).toBe(true) }
    fireEvent.change(slider, { target: { value: '0.7' } })
    await act(async () => { fireEvent.click(restart) })
    expect(call).toHaveBeenCalledWith('restart')
  })

  it('ошибка первого поля видна после успешной записи второго, повторяются только несохранённые изменения', async () => {
    await renderPage()
    const write = api.save_settings
    const save = screen.getByRole('button', { name: 'Сохранить' })
    api.save_settings = async (patch) => patch.tts?.rate
      ? { ok: false, errors: ['Ошибка записи скорости'], restart: false, settings: await api.get_settings() }
      : write(patch)
    fireEvent.change(screen.getByRole('slider', { name: 'Скорость речи' }), { target: { value: '1.2' } })
    fireEvent.change(screen.getByRole('slider', { name: 'Громкость голоса' }), { target: { value: '0.5' } })
    await act(async () => { fireEvent.click(save) })
    expect(screen.getByRole('alert').textContent).toContain('Ошибка записи скорости')
    expect(screen.queryByText('Изменения сохранены')).toBeNull()
    api.save_settings = write
    call.mockClear()
    await act(async () => { fireEvent.click(save) })
    expect(call.mock.calls).toEqual([['save_settings', { tts: { rate: 1.2 } }]])
    expect((await api.get_settings()).tts).toMatchObject({ rate: 1.2, volume: 0.5 })
    expect(screen.getByText('Изменения сохранены')).toBeTruthy()
  })

  it('включает автозапуск отдельно от config.yaml', async () => {
    await renderPage()
    const toggle = screen.getByRole('switch', { name: 'Запускать вместе с Windows' })
    expect(toggle.getAttribute('aria-checked')).toBe('false')
    await act(async () => {
      fireEvent.click(toggle)
      await new Promise((resolve) => setTimeout(resolve, 10))
    })
    expect(call).toHaveBeenCalledWith('save_settings', { general: { autostart: true } })
    expect(toggle.getAttribute('aria-checked')).toBe('true')
  })

  it('без автозапуска переключателя нет', async () => {
    const original = api.get_settings
    api.get_settings = async () => {
      const settings = await original()
      return { ...settings, general: { ...settings.general, autostart: null } }
    }
    await renderPage()
    expect(screen.queryByRole('switch', { name: 'Запускать вместе с Windows' })).toBeNull()
  })

  it('Silero: свой список голосов, подсказка про загрузку, «Прослушать» с выбранным голосом', async () => {
    await renderPage()
    await act(async () => {
      fireEvent.click(screen.getByRole('radio', { name: 'Silero' }))
      await new Promise((resolve) => setTimeout(resolve, 10))
    })
    expect(call).toHaveBeenCalledWith('save_settings', { tts: { engine: 'silero' } })
    expect(screen.getByText(/скачается около 270 МБ/)).toBeTruthy()
    const voice = screen.getByRole('combobox', { name: 'Голос Silero' }) as HTMLSelectElement
    expect(voice.value).toBe('aidar')
    fireEvent.click(screen.getByRole('button', { name: 'Прослушать' }))
    expect(call).toHaveBeenCalledWith('preview_voice', expect.objectContaining({ engine: 'silero', silero_speaker: 'aidar' }))
  })
})

describe('Голоса по ключу', () => {
  const tick = () => new Promise((resolve) => setTimeout(resolve, 10))

  it('OpenAI: голос, манера речи в духе Джарвиса, ключ сохраняется кнопкой', async () => {
    await renderPage()
    await act(async () => {
      fireEvent.click(screen.getByRole('radio', { name: 'OpenAI' }))
      await tick()
    })
    expect(call).toHaveBeenCalledWith('save_settings', { tts: { engine: 'openai' } })
    expect((screen.getByRole('combobox', { name: 'Голос OpenAI' }) as HTMLSelectElement).value).toBe('cedar')
    const style = screen.getByRole('textbox', { name: 'Манера речи' }) as HTMLTextAreaElement
    expect(style.value).toMatch(/ИИ-дворецкий/)
    expect(screen.queryByRole('button', { name: 'Как у Джарвиса' })).toBeNull() // и так по умолчанию
    // Своя манера сохраняется, когда уходят с поля; «Как у Джарвиса» возвращает исходную.
    await act(async () => {
      fireEvent.change(style, { target: { value: 'Говори бодро и быстро' } })
      fireEvent.blur(style)
      await tick()
    })
    expect(call).toHaveBeenCalledWith('save_settings', { tts: { openai_style: 'Говори бодро и быстро' } })
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Как у Джарвиса' }))
      await tick()
    })
    expect((call.mock.calls.at(-1) as unknown[])[1]).toEqual({ tts: { openai_style: expect.stringMatching(/ИИ-дворецкий/) } })

    const key = screen.getByLabelText('Ключ голоса') as HTMLInputElement
    expect(key.placeholder).toBe('Вставьте ключ: sk-…')
    expect(screen.getByText(/Тот же ключ, что у ChatGPT/)).toBeTruthy()
    await act(async () => {
      fireEvent.change(key, { target: { value: 'sk-test-1234abcd' } })
      fireEvent.click(screen.getByRole('button', { name: 'Сохранить ключ голоса' }))
      await tick()
    })
    expect(call).toHaveBeenCalledWith('tts_save_key', 'openai', 'sk-test-1234abcd')
    expect(key.value).toBe('')
    expect(key.placeholder).toBe('Сохранён ••••abcd — вставьте новый, чтобы заменить')
    fireEvent.click(screen.getByRole('button', { name: 'Прослушать' }))
    expect(call).toHaveBeenCalledWith('preview_voice', expect.objectContaining({ engine: 'openai', openai_voice: 'cedar' }))
  })

  it('Яндекс: свой список голосов и ключ Yandex Cloud, без манеры речи', async () => {
    await renderPage()
    await act(async () => {
      fireEvent.click(screen.getByRole('radio', { name: 'Яндекс' }))
      await tick()
    })
    expect((screen.getByRole('combobox', { name: 'Голос Яндекса' }) as HTMLSelectElement).value).toBe('kirill:strict')
    expect(screen.queryByRole('textbox', { name: 'Манера речи' })).toBeNull()
    expect((screen.getByLabelText('Ключ голоса') as HTMLInputElement).placeholder).toBe('Вставьте API-ключ Yandex Cloud')
    fireEvent.click(screen.getByRole('button', { name: 'Где взять ключ голоса' }))
    expect(call).toHaveBeenCalledWith('open_tts_key_page', 'yandex')
  })

  it('несохранённый ключ не переходит к другому голосу', async () => {
    await renderPage()
    await act(async () => {
      fireEvent.click(screen.getByRole('radio', { name: 'Яндекс' }))
      await tick()
    })
    fireEvent.change(screen.getByLabelText('Ключ голоса'), { target: { value: 'AQVN-yandex-key' } })
    await act(async () => {
      fireEvent.click(screen.getByRole('radio', { name: 'OpenAI' }))
      await tick()
    })
    // Иначе «Сохранить» записал бы ключ Яндекса вместо ключа OpenAI — общего с ChatGPT.
    expect((screen.getByLabelText('Ключ голоса') as HTMLInputElement).value).toBe('')
    expect((screen.getByRole('button', { name: 'Сохранить ключ голоса' }) as HTMLButtonElement).disabled).toBe(true)
  })
})

describe('Оформление оверлея', () => {
  it('сфера выбирается и сохраняется сразу, без оверлея выбор недоступен', async () => {
    await renderPage()
    const sphere = screen.getByRole('radio', { name: 'Сфера' })
    expect(screen.getByRole('radio', { name: 'Плашка' }).getAttribute('aria-checked')).toBe('true')
    await act(async () => {
      fireEvent.click(sphere)
      await new Promise((resolve) => setTimeout(resolve, 10))
    })
    expect(call).toHaveBeenCalledWith('save_settings', { ui: { overlay_style: 'orb' } })
    expect(sphere.getAttribute('aria-checked')).toBe('true')
    await act(async () => {
      fireEvent.click(screen.getByRole('switch', { name: 'Оверлей' }))
      await new Promise((resolve) => setTimeout(resolve, 10))
    })
    expect((sphere as HTMLButtonElement).disabled).toBe(true)
  })
})

describe('Обновления в настройках', () => {
  it('показывают версию и сохраняют автоматическую проверку', async () => {
    await renderPage()
    expect(screen.getByText('0.6.0')).toBeTruthy()
    expect(screen.getByText('Ещё не проверяли')).toBeTruthy()
    const toggle = screen.getByRole('switch', { name: 'Проверять обновления' })
    expect(toggle.getAttribute('aria-checked')).toBe('true')
    await act(async () => {
      fireEvent.click(toggle)
      await new Promise((resolve) => setTimeout(resolve, 10))
    })
    expect(call).toHaveBeenCalledWith('save_settings', { general: { check_updates: false } })
    fireEvent.click(screen.getByRole('button', { name: 'Проверить сейчас' }))
    expect(call).toHaveBeenCalledWith('update_check')
  })
})

describe('engineHint', () => {
  it('говорит, что скачивается и нужен ли интернет', () => {
    expect(engineHint('silero', true)).not.toMatch(/скачается/)
    expect(engineHint('edge', false)).toMatch(/через интернет/)
    expect(engineHint('piper', false)).toMatch(/Офлайн/)
    expect(engineHint('openai', false)).toMatch(/по ключу/)
    expect(engineHint('yandex', false)).toMatch(/работает в России/)
  })
})
