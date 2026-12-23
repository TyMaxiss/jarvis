import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { AlarmItem, AppState } from '../lib/types'

const { call } = vi.hoisted(() => ({ call: vi.fn() }))
vi.mock('../lib/bridge', () => ({ call, onEvent: () => () => {} }))

import { createMockApi } from '../lib/mock'
import { Home, TimersCard } from './Home'

const NOW = new Date(2026, 9, 21, 17, 0, 0)
const at = (seconds: number) => new Date(NOW.getTime() + seconds * 1000).toISOString()

const timers: AlarmItem[] = [
  { id: 't1', kind: 'timer', due: at(90), text: '', seconds: 300 },
  { id: 'r1', kind: 'reminder', due: at(3600 * 25), text: 'позвонить маме', seconds: 0 },
]

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['Date', 'setInterval', 'clearInterval'] })
  vi.setSystemTime(NOW)
  call.mockReset()
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('TimersCard', () => {
  it('отсчитывает время и отменяет таймер', () => {
    render(<TimersCard timers={timers} />)
    expect(screen.getByText('Таймер')).toBeTruthy()
    expect(screen.getByText('на 5 минут')).toBeTruthy()
    expect(screen.getByLabelText('Осталось').textContent).toBe('1:30')
    act(() => {
      vi.advanceTimersByTime(1000)
    })
    expect(screen.getByLabelText('Осталось').textContent).toBe('1:29')

    expect(screen.getByText('позвонить маме')).toBeTruthy()
    expect(screen.getByText('завтра в 18:00')).toBeTruthy()
    expect(screen.getAllByLabelText('Осталось')).toHaveLength(1) // дальше суток — без отсчёта

    fireEvent.click(screen.getByRole('button', { name: 'Отменить таймер' }))
    expect(call).toHaveBeenCalledWith('timer_cancel', 't1')
  })
})

describe('Голос не запустился', () => {
  it('объясняет почему и предлагает перезапустить', async () => {
    const state = await createMockApi(() => {}).get_state()
    const problem = 'Голос недоступен: не удалось загрузить Whisper (Unable to open file)'
    render(<Home state={{ ...state, voice: { ...state.voice, enabled: false, problem, failed: true } }} onOpenSettings={() => {}} />)
    expect(screen.getByText(problem)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Перезапустить' }))
    expect(call).toHaveBeenCalledWith('restart')
  })

  it('голос выключен в настройках — перезапускать нечего', async () => {
    const state = await createMockApi(() => {}).get_state()
    render(<Home state={{ ...state, voice: { ...state.voice, enabled: false, problem: '' } }} onOpenSettings={() => {}} />)
    expect(screen.getByText('Голос выключен в настройках')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Перезапустить' })).toBeNull()
  })
})

it('главная не запрашивает состояние телефона и не показывает управление доступом', async () => {
  const state = await createMockApi(() => {}).get_state()
  render(<Home state={{ ...state, phone_enabled: true }} onOpenSettings={() => {}} />)
  expect(call.mock.calls.map(([method]) => method)).not.toContain('phone_control')
  expect(screen.queryByRole('button', { name: 'Отключить доступ' })).toBeNull()
})

it('подсказка Live обновляется при смене способа передачи экрана', async () => {
  const state = await createMockApi(() => {}).get_state()
  const home = (screen_mode: AppState['llm']['screen_mode'], live: boolean) => (
    <Home state={{ ...state, llm: { ...state.llm, screen_mode }, voice: { ...state.voice, live } }} onOpenSettings={() => {}} />
  )
  const view = render(home('image', false))
  expect(screen.getByText(/свежий снимок активного монитора/)).toBeTruthy()
  expect(screen.getByText(/Джарвис сам обновляет экран/)).toBeTruthy()
  view.rerender(home('text', true))
  expect(screen.getByText(/описание активного окна/)).toBeTruthy()
  view.rerender(home('request', true))
  expect(screen.getByText(/Экран доступен только по просьбе/)).toBeTruthy()
  expect(screen.getByText(/одной просьбы хватает на всю задачу/)).toBeTruthy()
  view.rerender(home('off', true))
  expect(screen.getByText(/Передача экрана выключена/)).toBeTruthy()
})

describe('Кнопка микрофона', () => {
  async function stateWith(voiceState: AppState['voice']['state'], busy = false, enabled = true): Promise<AppState> {
    const state = await createMockApi(() => {}).get_state()
    return { ...state, busy, voice: { ...state.voice, state: voiceState, enabled } }
  }

  it('в покое — слушать команду', async () => {
    render(<Home state={await stateWith('idle')} onOpenSettings={() => {}} />)
    fireEvent.click(screen.getByRole('button', { name: 'Слушать команду' }))
    expect(call).toHaveBeenCalledWith('voice_listen')
  })

  it.each([
    ['слушает', 'listening', false],
    ['распознаёт', 'recognizing', false],
    ['выполняет голосовую команду', 'processing', false],
    ['отвечает на команду из текста', 'idle', true],
  ] as const)('%s — остановить', async (_, voiceState, busy) => {
    render(<Home state={await stateWith(voiceState, busy)} onOpenSettings={() => {}} />)
    fireEvent.click(screen.getByRole('button', { name: 'Остановить' }))
    expect(call).toHaveBeenCalledWith('voice_stop')
    expect(call).not.toHaveBeenCalledWith('voice_listen')
  })

  it('без голоса кнопка недоступна, но задачу из текста остановить можно', async () => {
    const { rerender } = render(<Home state={await stateWith('off', false, false)} onOpenSettings={() => {}} />)
    expect((screen.getByRole('button', { name: 'Слушать команду' }) as HTMLButtonElement).disabled).toBe(true)
    rerender(<Home state={await stateWith('off', true, false)} onOpenSettings={() => {}} />)
    const stop = screen.getByRole('button', { name: 'Остановить' }) as HTMLButtonElement
    expect(stop.disabled).toBe(false)
    fireEvent.click(stop)
    expect(call).toHaveBeenCalledWith('voice_stop')
  })
})

describe('Главная, пока голос загружается', () => {
  async function loadingState(step: string, progress: number | null): Promise<AppState> {
    const state = await createMockApi(() => {}).get_state()
    return { ...state, voice: { ...state.voice, enabled: false, loading: true, step, progress } }
  }

  it('показывает, что скачивается, и полоску хода', async () => {
    const step = 'Скачиваю библиотеки CUDA: 34% (450 МБ из 1,3 ГБ)'
    render(<Home state={await loadingState(step, 0.34)} onOpenSettings={() => {}} />)
    expect(screen.getByText('Запускаю голос…')).toBeTruthy()
    expect(screen.getByText(step)).toBeTruthy()
    expect(screen.getByRole('progressbar', { name: 'Ход загрузки' }).getAttribute('aria-valuenow')).toBe('34')
    expect(screen.getByText(/только при первом запуске/)).toBeTruthy()
  })

  it('без шага — обычная подпись и без полоски', async () => {
    render(<Home state={await loadingState('', null)} onOpenSettings={() => {}} />)
    expect(screen.getByText('Загружаю распознавание речи — это несколько секунд.')).toBeTruthy()
    expect(screen.queryByRole('progressbar')).toBeNull()
    expect(screen.getByText('Команды текстом уже работают.')).toBeTruthy()
  })
})

describe('Live режим', () => {
  it('показывает состояние, начинает и завершает разговор', async () => {
    const state = await createMockApi(() => {}).get_state()
    const { rerender } = render(<Home state={state} onOpenSettings={() => {}} />)
    const start = screen.getByRole('button', { name: 'Включить Live' })
    expect(screen.getByText('Live режим')).toBeTruthy()
    expect(start.title).toContain('Включи режим диалога')
    expect(start.getAttribute('aria-pressed')).toBe('false')
    fireEvent.click(start)
    expect(call).toHaveBeenCalledWith('voice_live', true)
    const active: AppState = { ...state, voice: { ...state.voice, live: true, state: 'listening', live_timeout: 90 } }
    rerender(<Home state={active} onOpenSettings={() => {}} />)
    expect(screen.getByText('Микрофон включён')).toBeTruthy()
    expect(screen.getByText(/1 минуту 30 секунд/)).toBeTruthy()
    expect(screen.getByText('Live · слушаю вас…')).toBeTruthy()
    rerender(<Home state={{ ...active, busy: true }} onOpenSettings={() => {}} />)
    expect(screen.getByText('Отвечаю, можно перебить')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Выключить Live' }))
    expect(call).toHaveBeenCalledWith('voice_live', false)
    fireEvent.click(screen.getByRole('button', { name: 'Остановить' }))
    expect(call).toHaveBeenCalledWith('voice_stop')
  })

  it('не включает микрофон на паузе', async () => {
    const state = await createMockApi(() => {}).get_state()
    state.voice.paused = true
    render(<Home state={state} onOpenSettings={() => {}} />)
    const start = screen.getByRole('button', { name: 'Включить Live' }) as HTMLButtonElement
    expect(start.disabled).toBe(true)
  })
})

describe('Управление задачей Live', () => {
  it('показывает три режима и записывает выбор до запуска микрофона', async () => {
    const state = await createMockApi(() => {}).get_state()
    call.mockResolvedValue(true)
    render(<Home state={state} onOpenSettings={() => {}} />)
    expect(screen.getByRole('button', { name: 'Выполнить', pressed: true })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Подсказывать' })).toBeTruthy()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Показать план' })) })
    expect(call).toHaveBeenCalledWith('live_mode', 'plan')
    expect(call).not.toHaveBeenCalledWith('voice_live', true)
  })

  it('показывает действующие права и меняет подсказку по окончании срока', async () => {
    const state = await createMockApi(() => {}).get_state()
    state.live_access = 'month'
    state.live_access_until = Date.now() / 1000 + 1
    const { rerender } = render(<Home state={state} onOpenSettings={() => {}} />)
    const button = screen.getByRole('button', { name: 'Выполнить' })
    expect(button.title).toBe(screen.getByText(/^Полный доступ до/).textContent)
    vi.setSystemTime(state.live_access_until * 1000)
    fireEvent.focus(window)
    expect(button.title).toBe(screen.getByText(/спросит перед рискованным/).textContent)
    rerender(<Home state={{ ...state, live_access: 'full' }} onOpenSettings={() => {}} />)
    expect(button.title).toBe(screen.getByText(/^Полный доступ\. Джарвис спросит только/).textContent)
    rerender(<Home state={{ ...state, live_access: 'full', dry_run: true }} onOpenSettings={() => {}} />)
    expect(button.title).toBe(screen.getByText(/Включён пробный режим/).textContent)
  })

  it('привязывает кнопки к задаче и номеру шага, оставляет микрофон включённым', async () => {
    const state = await createMockApi(() => {}).get_state()
    state.voice.live = true
    state.live_task = { id: 'one', mode: 'guide', phase: 'guide', steps: ['Откройте блокнот', 'Введите текст'], index: 2, note: '' }
    call.mockResolvedValue(true)
    const { rerender } = render(<Home state={state} onOpenSettings={() => {}} />)
    expect(screen.getByText('Введите текст').closest('li')?.getAttribute('aria-current')).toBe('step')
    expect(screen.getByRole('button', { name: 'Выполнить' }).hasAttribute('disabled')).toBe(true)
    fireEvent.click(screen.getByRole('button', { name: 'Дальше' }))
    expect(call).toHaveBeenCalledWith('live_control', 'one', 'next', 2, '')
    fireEvent.click(screen.getByRole('button', { name: 'Приостановить' }))
    expect(call).toHaveBeenCalledWith('live_control', 'one', 'pause', 2, '')
    const paused = { ...state.live_task, phase: 'paused' as const }
    rerender(<Home state={{ ...state, live_task: paused }} onOpenSettings={() => {}} />)
    expect(screen.queryByRole('button', { name: 'Дальше' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Продолжить задачу' }))
    expect(call).toHaveBeenCalledWith('live_control', 'one', 'resume', 2, '')
    fireEvent.change(screen.getByLabelText('Уточнение задачи'), { target: { value: 'Сохрани в другую папку' } })
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Уточнить' })) })
    expect(call).toHaveBeenCalledWith('live_control', 'one', 'steer', 2, 'Сохрани в другую папку')
    fireEvent.click(screen.getByRole('button', { name: 'Остановить задачу' }))
    expect(call).toHaveBeenCalledWith('live_control', 'one', 'stop', 2, '')
    expect(call).not.toHaveBeenCalledWith('voice_stop')
  })
})
