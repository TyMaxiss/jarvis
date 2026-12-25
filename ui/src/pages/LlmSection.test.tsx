import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createMockApi } from '../lib/mock'
import type { Settings } from '../lib/types'

const { call } = vi.hoisted(() => ({ call: vi.fn() }))
vi.mock('../lib/bridge', () => ({ call }))

import { LlmSection, keyPlaceholder, missingField } from './LlmSection'

let settings: Settings

beforeEach(async () => {
  settings = await createMockApi(() => {}).get_settings()
  call.mockReset()
})
afterEach(cleanup)

function renderSection(onSettings = vi.fn()) {
  render(<LlmSection settings={settings} onSettings={onSettings} onEnabled={vi.fn()} />)
  return onSettings
}

describe('LlmSection', () => {
  it('показывает провайдеров и отмечает текущего', () => {
    renderSection()
    const current = screen.getByRole('radio', { name: /DeepSeek/ })
    expect(current.getAttribute('aria-checked')).toBe('true')
    expect(current.textContent).toContain('сейчас')
    expect(screen.getByRole('radio', { name: /ChatGPT/ }).textContent).toContain('нужен ключ')
  })

  it('без ключа нельзя ни проверить, ни сохранить; ключ скрыт', () => {
    renderSection()
    fireEvent.click(screen.getByRole('radio', { name: /ChatGPT/ }))
    expect(screen.getByText('Вставьте ключ API')).toBeTruthy()
    expect((screen.getByRole('button', { name: 'Использовать ChatGPT' }) as HTMLButtonElement).disabled).toBe(true)
    const input = screen.getByLabelText('Ключ API') as HTMLInputElement
    expect(input.type).toBe('password')
    fireEvent.change(input, { target: { value: 'sk-test' } })
    expect((screen.getByRole('button', { name: 'Использовать ChatGPT' }) as HTMLButtonElement).disabled).toBe(false)
    fireEvent.click(screen.getByRole('button', { name: 'Показать ключ' }))
    expect(input.type).toBe('text')
  })

  it('«Проверить» отправляет профиль, модель и ключ и показывает время ответа', async () => {
    call.mockResolvedValue({ ok: true, text: 'Да.', ms: 840, error: '' })
    renderSection()
    fireEvent.click(screen.getByRole('radio', { name: /ChatGPT/ }))
    fireEvent.change(screen.getByLabelText('Ключ API'), { target: { value: ' sk-test ' } })
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Проверить' }))
    })
    expect(call).toHaveBeenCalledWith('llm_test', { profile: 'openai', model: 'gpt-6-luna', key: 'sk-test', base_url: '' })
    expect(screen.getByRole('status').textContent).toContain('840 мс')
  })

  it('ошибка проверки видна целиком', async () => {
    call.mockResolvedValue({ ok: false, text: '', ms: 0, error: 'ключ API не подошёл (профиль openai)' })
    renderSection()
    fireEvent.click(screen.getByRole('radio', { name: /ChatGPT/ }))
    fireEvent.change(screen.getByLabelText('Ключ API'), { target: { value: 'sk-bad' } })
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Проверить' }))
    })
    expect(screen.getByRole('alert').textContent).toContain('ключ API не подошёл')
  })

  it('сохранение передаёт новые настройки наверх', async () => {
    const saved = structuredClone(settings)
    saved.llm.profile = 'openai'
    call.mockResolvedValue({ ok: true, errors: [], restart: false, settings: saved })
    const onSettings = renderSection()
    fireEvent.click(screen.getByRole('radio', { name: /ChatGPT/ }))
    fireEvent.change(screen.getByLabelText('Ключ API'), { target: { value: 'sk-test' } })
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Использовать ChatGPT' }))
    })
    expect(call).toHaveBeenCalledWith('llm_save', { profile: 'openai', model: 'gpt-6-luna', key: 'sk-test', base_url: '' })
    expect(onSettings).toHaveBeenCalledWith(saved)
  })

  it('свой сервис: адрес и модель вводятся вручную', () => {
    renderSection()
    fireEvent.click(screen.getByRole('radio', { name: /Другой сервис/ }))
    expect(screen.getByText('Укажите адрес API')).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Адрес API'), { target: { value: 'http://localhost:1234/v1' } })
    fireEvent.change(screen.getByLabelText('Модель'), { target: { value: 'local-model' } })
    // Ключ своему сервису не обязателен (например, LM Studio без ключа).
    expect(screen.queryByText('Вставьте ключ API')).toBeNull()
    expect((screen.getByRole('button', { name: 'Использовать Другой сервис' }) as HTMLButtonElement).disabled).toBe(false)
    expect((screen.getByLabelText('Ключ API') as HTMLInputElement).placeholder).toBe('Ключ, если сервису он нужен')
  })
})

describe('Уровень рассуждений', () => {
  const change = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } })
  const effort = () => screen.getByLabelText('Уровень рассуждений') as HTMLSelectElement

  it('показывает уровни только поддерживаемых моделей и сохраняет черновики раздельно', () => {
    renderSection()
    expect(screen.queryByLabelText('Уровень рассуждений')).toBeNull()
    fireEvent.click(screen.getByRole('radio', { name: /ChatGPT/ }))
    expect(effort().value).toBe('none')
    change('Модель', 'gpt-6.1-terra')
    expect(effort().value).toBe('low')
    expect(Array.from(effort().options, (option) => option.value)).toEqual(['auto', 'none', 'low', 'medium', 'high', 'xhigh', 'max'])
    change('Уровень рассуждений', 'max')
    change('Модель', 'gpt-6.3-astra')
    expect(effort().value).toBe('auto')
    change('Модель', 'gpt-5.4-mini')
    expect(screen.queryByRole('option', { name: /Максимальный/ })).toBeNull()
    fireEvent.click(screen.getByRole('radio', { name: /Claude/ }))
    expect(effort().value).toBe('low')
    expect(screen.queryByRole('option', { name: /Без рассуждений/ })).toBeNull()
    fireEvent.click(screen.getByRole('radio', { name: /ChatGPT/ }))
    change('Модель', 'gpt-6.1-terra')
    expect(effort().value).toBe('max')
    change('Модель', '__other__')
    change('Модель', 'custom-model')
    expect(screen.queryByLabelText('Уровень рассуждений')).toBeNull()
  })

  it('при изменении одного уровня и проверяет, и сохраняет выбранное значение', async () => {
    settings.llm.profile = 'openai'
    const chat = settings.llm.profiles.find((item) => item.name === 'openai')!
    chat.key_set = true
    chat.model = 'gpt-6.1-terra'
    const saved = structuredClone(settings)
    call.mockResolvedValueOnce({ ok: true, ms: 310 }).mockResolvedValueOnce({ ok: true, settings: saved })
    renderSection()
    const save = screen.getByRole('button', { name: 'Сохранить профиль' }) as HTMLButtonElement
    expect(save.disabled).toBe(true)
    change('Уровень рассуждений', 'medium')
    expect(save.disabled).toBe(false)
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Проверить' })))
    await act(async () => fireEvent.click(save))
    const request = { profile: 'openai', model: chat.model, effort: 'medium', key: '', base_url: '' }
    expect(call.mock.calls).toEqual([['llm_test', request], ['llm_save', request]])
  })
})

describe('missingField', () => {
  it('Ollama без ключа готова, если есть адрес и модель', () => {
    const ollama = settings.llm.profiles.find((p) => p.name === 'ollama')!
    expect(missingField(ollama, { model: 'qwen3:8b', key: '', base_url: ollama.base_url, otherModel: false })).toBe('')
    expect(missingField(ollama, { model: '', key: '', base_url: ollama.base_url, otherModel: false })).toBe('Выберите модель')
  })
})

describe('keyPlaceholder', () => {
  it('подсказывает, как выглядит ключ, и откуда взят уже заданный', () => {
    const claude = settings.llm.profiles.find((p) => p.name === 'anthropic')!
    expect(keyPlaceholder(claude)).toBe('Вставьте ключ: sk-ant-api03-…')
    expect(keyPlaceholder({ ...claude, key_set: true, key_hint: '••••Q2AA' })).toBe(
      'Сохранён ••••Q2AA — вставьте новый, чтобы заменить',
    )
    expect(keyPlaceholder({ ...claude, key_set: true, key_hint: '••••Q2AA', key_from_system: true })).toBe(
      'Из переменной Windows ••••Q2AA — вставьте ключ, чтобы сохранить свой',
    )
    expect(keyPlaceholder({ ...claude, key_example: '' })).toBe('Вставьте ключ')
  })
})

describe('OpenCode', () => {
  it('показывает Fast в подписке и Ultra Fast с оплатой за запрос', async () => {
    call.mockResolvedValue({ ok: true, ms: 310 })
    renderSection()
    fireEvent.click(screen.getByRole('radio', { name: /OpenCode Go/ }))
    expect(screen.getByRole('option', { name: 'DeepSeek V4.1 Flash 1214 Fast' })).toBeTruthy()
    expect(screen.queryByRole('option', { name: /Ultra Fast/ })).toBeNull()
    fireEvent.change(screen.getByLabelText('Ключ API'), { target: { value: 'oc_sk_test' } })
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Проверить' })))
    expect(call).toHaveBeenCalledWith('llm_test', {
      profile: 'opencode_go',
      model: 'deepseek-v4.1-flash-fast',
      key: 'oc_sk_test',
      base_url: '',
    })
    fireEvent.click(screen.getByRole('radio', { name: /OpenCode Models/ }))
    expect(screen.getByRole('option', { name: /1214 Ultra Fast/ })).toBeTruthy()
    expect((screen.getByLabelText('Модель') as HTMLSelectElement).value).toBe('deepseek-v4.1-flash-ultra-fast')
    expect(screen.getByText('оплата с баланса')).toBeTruthy()
  })

  it('сверяет рекомендации с каталогом текущего ключа и оставляет выбор пользователю', async () => {
    call.mockResolvedValue({ ok: true, models: ['deepseek-v4.1-flash', 'new-model'] })
    renderSection()
    fireEvent.click(screen.getByRole('radio', { name: /OpenCode Go/ }))
    fireEvent.change(screen.getByLabelText('Ключ API'), { target: { value: 'oc_sk_first' } })
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Загрузить список моделей с сервера' })))
    expect(screen.getByText(/В каталоге по этому ключу/)).toBeTruthy()
    expect((screen.getByLabelText('Модель') as HTMLSelectElement).value).toBe('deepseek-v4.1-flash-fast')
    expect(screen.getByRole('option', { name: 'new-model' })).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Ключ API'), { target: { value: 'oc_sk_second' } })
    expect(screen.queryByRole('option', { name: 'new-model' })).toBeNull()
  })
})
