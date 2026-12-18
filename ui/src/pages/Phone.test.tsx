import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { PhoneAction, PhoneStatus } from '../lib/types'

const { call } = vi.hoisted(() => ({ call: vi.fn() }))
vi.mock('../lib/bridge', () => ({ call }))

import { PhonePage } from './Phone'

let state: PhoneStatus
const address = '192.168.0.22'
const click = async (name: string) => {
  await act(async () => { fireEvent.click(screen.getByRole('button', { name })) })
}
const poll = async () => {
  await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] })
  state = {
    enabled: false, screen_mode: 'image', confirm_actions: false, saved_address: '', paired: false, active: false, connected: '', error: '', seconds: 0,
    addresses: [{ name: 'Ethernet', address: '192.168.0.16' }, { name: 'Wi-Fi', address }],
    address: '', port: 47821,
  }
  call.mockReset().mockImplementation(async (_: string, action: PhoneAction, ip?: string) => {
    if (action === 'enable') state = { ...state, enabled: true, address: ip!, saved_address: ip! }
    if (action === 'ask' || action === 'direct') state.confirm_actions = action === 'ask'
    if (action === 'qr') {
      state.seconds = 120
      return { ...state, qr: 'data:image/png;base64,abc' }
    }
    if (action === 'forget' || action === 'disable') {
      state = { ...state, enabled: false, active: false, connected: '', address: '', saved_address: '', seconds: 0 }
    }
    if (action === 'forget') state.paired = false
    if (action === 'stop') state.active = false
    if (action === 'cancel') state.seconds = 0
    return { ...state }
  })
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('Телефон', () => {
  it('показывает текущую настройку экрана и её изменения во время Live', async () => {
    state = { ...state, enabled: true, active: true, paired: true, connected: '192.168.0.95', address }
    render(<PhonePage />)
    await screen.findByText(/свежий снимок активного монитора/)
    state.screen_mode = 'request'
    await poll()
    expect(screen.getByText(/Экран доступен только по просьбе/)).toBeTruthy()
    expect(screen.queryByText(/свежий снимок/)).toBeNull()
  })

  it('показывает сохранённый адрес и позволяет отменить восстановление до появления сети', async () => {
    state = { ...state, paired: true, saved_address: address, addresses: [] }
    render(<PhonePage />)
    await screen.findByText('Восстанавливаю доступ')
    expect(screen.getByText(/Жду готовности/).textContent).toContain(address)
    expect(screen.queryByRole('switch')).toBeNull()
    await click('Отключить доступ')
    expect(state.saved_address).toBe('')
    expect(state.paired).toBe(true)
    expect(screen.getByText('Доступ выключен')).toBeTruthy()
  })

  it('при восстановлении доступа обновляет статус без закрытия вкладки', async () => {
    state = { ...state, paired: true, saved_address: address }
    render(<PhonePage />)
    await screen.findByText('Восстанавливаю доступ')
    state = { ...state, enabled: true, address }
    await poll()
    expect(screen.getByText('Доступ включён')).toBeTruthy()
    expect(screen.getByText(/После перезапуска Джарвис восстановит/).textContent).toContain(address)
  })

  it('ждёт явного включения, использует выбранную сеть и скрывает код после подключения', async () => {
    render(<PhonePage />)
    const choice = await screen.findByLabelText('Локальный адрес ПК')
    expect(call.mock.calls.map((c) => c[1])).toEqual(['status'])
    expect(screen.getByRole('switch').getAttribute('aria-checked')).toBe('false')
    expect(screen.getByText(/шаги нейросети выполняются сразу/).textContent).not.toContain('выключение')
    expect(screen.getByText(/Выключение ПК всегда нужно подтвердить/)).toBeTruthy()
    fireEvent.change(choice, { target: { value: address } })
    await click('Включить доступ')
    expect(call).toHaveBeenCalledWith('phone_control', 'enable', address)
    expect(screen.queryByRole('switch')).toBeNull()
    expect(screen.queryByRole('img')).toBeNull()
    await click('Показать QR-код')
    await poll()
    expect(screen.getByRole('img').getAttribute('src')).toContain('data:image/png')
    state = { ...state, connected: '192.168.0.95', seconds: 0, paired: true, active: true }
    await poll()
    expect(screen.queryByRole('img')).toBeNull()
    await click('Остановить')
    expect(screen.getByText('Готов к командам')).toBeTruthy()
    await click('Отвязать')
    await click('Отмена')
    expect(state.paired).toBe(true)
    await click('Отвязать')
    await click('Отозвать доступ')
    expect(state.paired || state.enabled).toBe(false)
  })

  it('позволяет вернуть подтверждение на ПК до включения доступа', async () => {
    render(<PhonePage />)
    const ask = await screen.findByRole('switch', { name: 'Подтверждать рискованные действия' })
    await act(async () => { fireEvent.click(ask) })
    expect(ask.getAttribute('aria-checked')).toBe('true')
    await click('Включить доступ')
    expect(screen.getByText(/попросит подтвердить его на телефоне/)).toBeTruthy()
    expect(screen.getByText(/Выключение ПК всегда нужно подтвердить/)).toBeTruthy()
    expect(screen.queryByRole('switch')).toBeNull()
    await click('Отключить доступ')
    await act(async () => { fireEvent.click(screen.getByRole('switch')) })
    expect(state.confirm_actions).toBe(false)
    expect(state.enabled).toBe(false)
  })

  it('при сохранении подтверждений не запускает подготовку доступа', async () => {
    render(<PhonePage />)
    const ask = await screen.findByRole('switch')
    let saved!: (status: PhoneStatus) => void
    call.mockImplementationOnce(() => new Promise<PhoneStatus>((resolve) => { saved = resolve }))
    fireEvent.click(ask)
    expect(screen.queryByText(/Готовлю распознавание/)).toBeNull()
    const enable = screen.getByRole('button', { name: 'Включить доступ' })
    expect(enable.hasAttribute('disabled')).toBe(true)
    await act(async () => { saved({ ...state, confirm_actions: true }) })
    expect(enable.hasAttribute('disabled')).toBe(false)
    expect(ask.getAttribute('aria-checked')).toBe('true')
  })

  it('завершает показ по таймеру или при уходе с вкладки', async () => {
    state = { ...state, enabled: true, address }
    const page = render(<PhonePage />)
    await screen.findByText('Показать QR-код')
    await click('Показать QR-код')
    state.seconds = 0
    await poll()
    expect(screen.queryByRole('img')).toBeNull()
    await click('Показать QR-код')
    page.unmount()
    expect(call).toHaveBeenLastCalledWith('phone_control', 'cancel')
  })

  it('не включает доступ без локальной сети', async () => {
    state.addresses = []
    render(<PhonePage />)
    const button = await screen.findByRole('button', { name: 'Включить доступ' })
    expect(button.hasAttribute('disabled')).toBe(true)
    expect(screen.getByText(/Не вижу локальной сети/)).toBeTruthy()
  })

  it('остановка и отключение доступа на вкладке телефона сохраняют привязку', async () => {
    state = { ...state, enabled: true, paired: true, active: true, connected: '192.168.0.95' }
    render(<PhonePage />)
    await screen.findByText('Голосовой сеанс')
    await click('Остановить')
    expect(screen.getByText('Готов к командам')).toBeTruthy()
    await click('Отключить доступ')
    expect(screen.getByText('Доступ выключен')).toBeTruthy()
    expect(state.paired).toBe(true)
  })
})
