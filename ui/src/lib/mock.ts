// Подделка Python-API для разработки интерфейса в обычном браузере (адрес с ?mock).
// Повторяет поведение настоящего API настолько, чтобы можно было пощёлкать все экраны.

import type {
  AppState,
  AssistantApi,
  AssistantEvent,
  HistoryItem,
  HistoryQuery,
  KeyedEngine,
  LlmProfileInfo,
  LlmRequest,
  PhoneStatus,
  RecentItem,
  Settings,
  SettingsPatch,
  UpdateInfo,
} from './types'
import { createMockCommands } from './mockCommands'

// Манера речи голосов OpenAI по умолчанию (assistant/config.py, JARVIS_STYLE).
const JARVIS_STYLE =
  'Голос: собранный, интеллигентный ИИ-дворецкий; тёплый бархатный баритон. Произношение: чистый литературный русский, ' +
  'правильные ударения, без акцента. Тон: безупречно вежливый, спокойный и уверенный; лёгкая сухая ирония, когда фраза ' +
  'к этому располагает, — без сарказма и театральности. Темп: размеренный, без спешки; короткие паузы перед важным; ' +
  'чёткая дикция. Эмоции: сдержанная теплота.'

const openCode = {
  provider: 'openai',
  base_url_editable: false,
  configured: true,
  key_env: 'OPENCODE_API_KEY',
  key_set: false,
  key_hint: '',
  key_from_system: false,
  key_optional: false,
  key_url: 'https://opencode.ai/console',
  key_example: 'oc_sk_…',
} as const

const levels = ['low', 'medium', 'high', 'xhigh', 'max']
const chatModels = [
  'gpt-6-luna', 'gpt-6.3-astra', 'gpt-6.2-astra', 'gpt-6.2-sol', 'gpt-6.1-terra',
  'gpt-6.1-sol', 'gpt-6-astra', 'gpt-6-sol', 'gpt-5.5', 'gpt-5.4-mini',
]
const claudeModels = ['claude-opus-5-5', 'claude-sonnet-5-5', 'claude-haiku-5-5']

const profileDefaults: LlmProfileInfo[] = [
  {
    name: 'deepseek',
    title: 'DeepSeek',
    provider: 'openai',
    model: 'deepseek-flash',
    models: ['deepseek-flash'],
    base_url: 'https://api.deepseek.com',
    base_url_editable: false,
    configured: true,
    key_env: 'DEEPSEEK_API_KEY',
    key_set: true,
    key_hint: '••••3f2a',
    key_from_system: false,
    key_optional: false,
    key_url: 'https://platform.deepseek.com/api_keys',
    key_example: 'sk-…',
    note: 'Быстрая и недорогая. Ключ работает, только если на счёте есть деньги.',
  },
  {
    name: 'openai',
    title: 'ChatGPT',
    provider: 'openai',
    model: 'gpt-6-luna',
    models: chatModels,
    efforts: Object.fromEntries(chatModels.map((model) => {
      const first = model.startsWith('gpt-6.') || model === 'gpt-6-astra' ? 'auto' : 'none'
      const choices = [first, ...(model.startsWith('gpt-5') ? levels.slice(0, -1) : levels)]
      if (model === 'gpt-6.1-terra') choices.splice(1, 0, 'none')
      return [model, { value: model === 'gpt-6.1-terra' ? 'low' : first, choices }]
    })),
    base_url: 'https://api.openai.com/v1',
    base_url_editable: false,
    configured: true,
    key_env: 'OPENAI_API_KEY',
    key_set: false,
    key_hint: '',
    key_from_system: false,
    key_optional: false,
    key_url: 'https://platform.openai.com/settings/organization/api-keys',
    key_example: 'sk-proj-…',
    note: 'По умолчанию выбрана `gpt-6-luna`. Доступ к другим моделям зависит от вашего ключа OpenAI.',
  },
  {
    name: 'anthropic',
    title: 'Claude',
    provider: 'anthropic',
    model: 'claude-opus-5-5',
    models: claudeModels,
    efforts: Object.fromEntries(claudeModels.map((model) => [model, { value: 'low', choices: levels }])),
    base_url: '',
    base_url_editable: false,
    configured: true,
    key_env: 'ANTHROPIC_API_KEY',
    key_set: false,
    key_hint: '',
    key_from_system: false,
    key_optional: false,
    key_url: 'https://platform.claude.com/settings/keys',
    key_example: 'sk-ant-api03-…',
    note: 'Модели Anthropic. Сложные задачи лучше всех решает `claude-opus-5-5`, быстрее всех отвечает `claude-haiku-5-5`.',
  },
  {
    name: 'ollama',
    title: 'Ollama',
    provider: 'openai',
    model: 'qwen3:8b',
    models: ['qwen3:8b'],
    base_url: 'http://localhost:11434/v1',
    base_url_editable: true,
    configured: true,
    key_env: '',
    key_set: false,
    key_hint: '',
    key_from_system: false,
    key_optional: false,
    key_url: '',
    key_example: '',
    note: 'Работает без интернета на этом компьютере. Нужна установленная Ollama и скачанная модель.',
  },
  {
    ...openCode,
    name: 'opencode_go',
    title: 'OpenCode Go',
    model: 'deepseek-v4.1-flash-fast',
    models: ['deepseek-v4.1-flash-fast', 'deepseek-v4.1-flash', 'deepseek-v4-pro'],
    base_url: 'https://opencode.ai/inference/go/openai/v1',
    note: 'По подписке Go. Ключ общий с OpenCode Models.',
  },
  {
    ...openCode,
    name: 'opencode_zen',
    title: 'OpenCode Models',
    model: 'deepseek-v4.1-flash-ultra-fast',
    models: ['deepseek-v4.1-flash-ultra-fast', 'deepseek-v4.1-flash-fast', 'deepseek-v4.1-flash', 'deepseek-v4-pro'],
    base_url: 'https://opencode.ai/inference/openai/v1',
    note: 'Оплата с баланса за каждый запрос, включая проверку. Для подписки выберите OpenCode Go.',
  },
  {
    name: 'custom',
    title: 'Другой сервис',
    provider: 'openai',
    model: '',
    models: [],
    base_url: '',
    base_url_editable: true,
    configured: false,
    key_env: 'CUSTOM_LLM_API_KEY',
    key_set: false,
    key_hint: '',
    key_from_system: false,
    key_optional: true,
    key_url: '',
    key_example: '',
    note: 'Любой сервис с OpenAI-совместимым API: укажите адрес, модель и ключ.',
  },
]

const recent: RecentItem[] = [
  { id: 3, time: '18:42', phrase: 'Сделай громче', route: 'local', reply: 'Громкость 60', ok: true, ms: 412, source: 'voice' },
  { id: 2, time: '18:40', phrase: 'Создай на рабочем столе папку Проекты', route: 'llm', reply: 'Создал папку «Проекты» на рабочем столе.', ok: true, ms: 2310, source: 'voice' },
  { id: 1, time: '18:31', phrase: 'Открой ютуб', route: 'local', reply: '', ok: true, ms: 380, source: 'text' },
]

/** Время «столько-то минут назад» в формате журнала (ISO с часовым поясом). */
function ago(minutes: number): string {
  const date = new Date(Date.now() - minutes * 60_000)
  const offset = -date.getTimezoneOffset()
  const sign = offset >= 0 ? '+' : '-'
  const pad = (n: number) => String(Math.trunc(Math.abs(n))).padStart(2, '0')
  const local = new Date(date.getTime() + offset * 60_000).toISOString().slice(0, 23)
  return `${local}${sign}${pad(offset / 60)}:${pad(offset % 60)}`
}

function makeHistory(): HistoryItem[] {
  const done = (action: string, args: Record<string, unknown>, result: string, ms = 120) => ({
    action,
    args,
    status: 'done',
    result,
    duration_ms: ms,
  })
  const item = (fields: Partial<HistoryItem> & Pick<HistoryItem, 'id' | 'time' | 'phrase'>): HistoryItem => ({
    source: 'voice',
    route: 'local',
    commands: [],
    reply: '',
    ok: true,
    error: '',
    duration_ms: 400,
    actions: [],
    ...fields,
  })
  return [
    item({
      id: 'h1',
      time: ago(3),
      phrase: 'сделай громче',
      commands: ['volume_up'],
      reply: 'Громкость 60',
      actions: [done('volume_change', { delta: 10 }, 'Громкость 60', 35)],
    }),
    item({
      id: 'h2',
      time: ago(5),
      phrase: 'создай на рабочем столе папку Проекты и открой её',
      route: 'llm',
      reply: 'Создал папку «Проекты» на рабочем столе и открыл её.',
      duration_ms: 2310,
      actions: [
        done('create_folder', { path: 'Рабочий стол\\Проекты' }, 'Папка создана: C:\\Users\\user\\Desktop\\Проекты'),
        done('open_folder', { path: 'C:\\Users\\user\\Desktop\\Проекты' }, 'Открываю Проекты'),
      ],
    }),
    item({
      id: 'h3',
      time: ago(14),
      phrase: 'открой телеграм',
      source: 'text',
      commands: ['open_app'],
      ok: false,
      error: 'Не нашёл приложение «телеграм»',
      actions: [
        { action: 'open_app', args: { name: 'телеграм' }, status: 'failed', result: 'Не нашёл приложение «телеграм»', duration_ms: 210 },
      ],
    }),
    item({
      id: 'h4',
      time: ago(31),
      phrase: 'расскажи анекдот',
      route: 'llm',
      duration_ms: 1840,
      reply: 'Программист заходит в бар… и заказывает 1 пиво, 0 пива, 999999 пив и −1 пиво.',
    }),
    item({
      id: 'h5',
      time: ago(40),
      phrase: 'выключи компьютер',
      commands: ['shutdown'],
      ok: false,
      error: 'Отменено',
      reply: 'Отменено',
      actions: [{ action: 'shutdown', args: {}, status: 'cancelled', result: 'не подтверждено', duration_ms: 0 }],
    }),
    item({
      id: 'h6',
      time: ago(60 * 26),
      phrase: 'рабочий режим',
      source: 'hotkey',
      commands: ['work_mode'],
      reply: 'Все системы готовы',
      duration_ms: 1520,
      actions: [
        done('open_app', { name: 'Telegram' }, 'Открываю Telegram', 640),
        done('open_app', { name: 'Visual Studio Code' }, 'Открываю Visual Studio Code', 710),
        done('volume_set', { percent: 30 }, 'Громкость 30', 40),
      ],
    }),
    item({
      id: 'h7',
      time: ago(60 * 27),
      phrase: 'сколько места свободно на диске C',
      route: 'llm',
      source: 'text',
      reply: 'На диске C свободно 182 ГБ из 476.',
      duration_ms: 3900,
      actions: [done('run_shell', { command: 'Get-PSDrive C' }, 'Free: 195 421 380 608', 880)],
    }),
  ]
}

/** Время через столько-то секунд — ISO, как его отдаёт Python. */
function later(seconds: number): string {
  return new Date(Date.now() + seconds * 1000).toISOString()
}

function makeState(): AppState {
  const params = new URLSearchParams(window.location.search) // ?theme=light, ?style=orb
  return {
    name: 'Джарвис',
    live_access: 'ask', live_access_until: 0,
    live_task: { id: '', mode: 'act', phase: 'idle', note: '', steps: [], index: 0 },
    version: '0.6.0',
    voice: {
      enabled: true,
      state: 'idle',
      paused: false,
      live: false,
      live_timeout: 60,
      wake_word: true,
      push_to_talk_key: 'ctrl+alt+space',
      stop_key: 'ctrl+alt+q',
      loading: false,
      problem: '',
      failed: false,
      step: '',
      progress: null,
    },
    llm: { enabled: true, screen_mode: 'image', profile: 'deepseek', title: 'DeepSeek', model: 'deepseek-flash', ready: true, problem: '' },
    busy: false,
    dry_run: false,
    volume: { percent: 55, muted: false },
    recent,
    scenarios: [
      { id: 'work_mode', title: 'Рабочий режим', phrase: 'рабочий режим', steps: 3 },
      { id: 'minimize_all', title: 'Свернуть все окна', phrase: 'сверни все окна', steps: 1 },
    ],
    timers: [
      { id: 't1', kind: 'timer', due: later(4 * 60 + 12), text: 'чай', seconds: 300 },
      { id: 'r1', kind: 'reminder', due: later(2 * 3600), text: 'позвонить маме', seconds: 0 },
    ],
    update: {
      supported: true,
      version: '0.6.0',
      release: null,
      checked: false,
      checking: false,
      installing: false,
      step: '',
      progress: null,
      error: '',
    },
    ui: {
      theme: params.get('theme') === 'light' ? 'light' : 'dark',
      accent: '#7c6cff',
      overlay: true,
      overlay_style: params.get('style') === 'orb' ? 'orb' : 'classic',
      overlay_keep: false,
      quick_chat_key: 'ctrl+alt+enter',
    },
  }
}

/** Новая версия, которую «находит» макет по кнопке «Проверить сейчас». */
export const mockRelease: UpdateInfo = {
  version: '0.7.0',
  title: 'Джарвис 0.7.0',
  notes: '## Что нового\n\n- Новые голоса',
  page: 'https://github.com/TyMaxiss/jarvis/releases/tag/v0.7.0',
  installer: 'https://github.com/TyMaxiss/jarvis/releases/download/v0.7.0/Jarvis-Setup-0.7.0.exe',
  size: 180 << 20,
  sha256: '0'.repeat(64),
}

function makeSettings(state: AppState): Settings {
  return {
    general: {
      name: 'джарвис', dry_run: state.dry_run, confirm_powershell: false, check_updates: true, autostart: false,
      live_access: 'ask', live_access_until: 0,
    },
    voice: {
      enabled: true,
      wake_word: true,
      push_to_talk: true,
      push_to_talk_key: 'ctrl+alt+space',
      push_to_talk_mode: 'press',
      stop_key: 'ctrl+alt+q',
      input_device: '',
      wake_confidence: 0.8,
      followup_seconds: 5,
      live_timeout: 60,
      min_silence_ms: 700,
      sounds: true,
    },
    stt: { model: 'auto', device: 'auto' },
    tts: {
      engine: 'piper',
      piper_voice: 'models/piper/ru_RU-dmitri-medium.onnx',
      silero_speaker: 'aidar',
      edge_voice: 'ru-RU-DmitryNeural',
      sapi_voice: '',
      openai_voice: 'cedar',
      openai_style: JARVIS_STYLE,
      openai_base_url: 'https://api.openai.com/v1',
      yandex_voice: 'kirill:strict',
      rate: 1,
      volume: 1,
    },
    tts_keys: {
      openai: { set: false, hint: '', from_system: false },
      yandex: { set: false, hint: '', from_system: false },
    },
    llm: { enabled: true, auto_screen: true, live_view: 'auto', profile: state.llm.profile, profiles: structuredClone(profileDefaults) },
    ui: state.ui,
    choices: {
      microphones: [
        { value: '', title: 'Микрофон по умолчанию' },
        { value: '1', title: 'Микрофон (Realtek High Definition Audio)' },
        { value: '3', title: 'Гарнитура (USB Audio Device)' },
      ],
      piper_voices: [
        { value: 'models/piper/ru_RU-dmitri-medium.onnx', title: 'Дмитрий' },
        { value: 'models/piper/ru_RU-irina-medium.onnx', title: 'Ирина' },
      ],
      sapi_voices: [
        { value: '', title: 'Первый русский голос' },
        { value: 'Irina', title: 'Microsoft Irina Desktop' },
      ],
      stt_models: [
        { value: 'auto', title: 'Автоматически' },
        { value: 'small', title: 'small — для процессора' },
        { value: 'large-v3-turbo', title: 'large-v3-turbo — для видеокарты' },
      ],
      silero_speakers: [
        { value: 'aidar', title: 'Айдар' },
        { value: 'eugene', title: 'Евгений' },
        { value: 'baya', title: 'Бая' },
        { value: 'kseniya', title: 'Ксения' },
        { value: 'xenia', title: 'Ксения (xenia)' },
      ],
      edge_voices: [
        { value: 'ru-RU-DmitryNeural', title: 'Дмитрий' },
        { value: 'ru-RU-SvetlanaNeural', title: 'Светлана' },
      ],
      openai_voices: [
        { value: 'cedar', title: 'Cedar — мужской, лучший по качеству' },
        { value: 'onyx', title: 'Onyx — низкий мужской' },
        { value: 'marin', title: 'Marin — женский, лучший по качеству' },
      ],
      yandex_voices: [
        { value: 'kirill:strict', title: 'Кирилл — строгий, в духе Джарвиса' },
        { value: 'alexander', title: 'Александр' },
        { value: 'alena', title: 'Алёна' },
      ],
      openai_style_default: JARVIS_STYLE,
      silero_ready: false,
    },
    restart_pending: false,
  }
}

export function createMockApi(emit: (event: AssistantEvent) => void): AssistantApi {
  const state = makeState()
  if (new URLSearchParams(window.location.search).get('view') === 'overlay') {
    // Страница уже подписалась на события: макет оверлея начинает «говорить».
    window.setTimeout(() => void import('./mockOverlay').then((demo) => demo.startOverlayDemo(emit, new URLSearchParams(window.location.search))), 50)
  }
  const phone: PhoneStatus = {
    confirm_actions: false, screen_mode: state.llm.screen_mode, saved_address: '',
    enabled: false, paired: false, active: false, connected: '', error: '', address: '', port: 47821, seconds: 0,
    addresses: [{name: 'Wi-Fi', address: '192.168.1.10'}],
  }
  const history = makeHistory()
  let settings = makeSettings(state)
  const profiles = settings.llm.profiles
  let meter: number | undefined
  const pause = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

  const pushState = () => emit({ type: 'state', payload: structuredClone(state) })
  const pushUpdate = (changes: Partial<AppState['update']>) => {
    state.update = { ...state.update, ...changes }
    emit({ type: 'update', payload: structuredClone(state.update) })
  }

  const simulate = async (text: string) => {
    emit({ type: 'voice', payload: { state: 'processing', detail: '' } })
    emit({ type: 'recognized', payload: { text } })
    await pause(500)
    emit({ type: 'step', payload: { number: 1, total: null, action: 'open_app', text: 'Открываю Блокнот', ok: true } })
    await pause(600)
    const reply = 'Готово, открыл Блокнот.'
    emit({ type: 'reply', payload: { text: reply } })
    const item: RecentItem = {
      id: Date.now(),
      time: new Date().toTimeString().slice(0, 5),
      phrase: text,
      route: 'llm',
      reply,
      ok: true,
      ms: 1100,
      source: 'text',
    }
    state.recent = [item, ...state.recent].slice(0, 20)
    history.unshift({
      id: `m${item.id}`,
      time: ago(0),
      phrase: text,
      source: 'text',
      route: 'llm',
      commands: [],
      reply,
      ok: true,
      error: '',
      duration_ms: 1100,
      actions: [{ action: 'open_app', args: { name: 'Блокнот' }, status: 'done', result: 'Открываю Блокнот', duration_ms: 300 }],
    })
    emit({ type: 'result', payload: item })
    emit({ type: 'voice', payload: { state: 'idle', detail: '' } })
  }

  return {
    async get_state() {
      return structuredClone(state)
    },
    async get_settings() {
      return structuredClone(settings)
    },
    async save_settings(patch: SettingsPatch) {
      const mode = patch.general?.live_access
      if (mode) {
        const now = Math.floor(Date.now() / 1000)
        if (mode !== 'month') settings.general.live_access_until = 0
        else if (settings.general.live_access_until <= now) settings.general.live_access_until = now + 30 * 86400
      }
      settings = {
        ...settings,
        general: { ...settings.general, ...patch.general },
        llm: { ...settings.llm, ...patch.llm },
        voice: { ...settings.voice, ...patch.voice },
        stt: { ...settings.stt, ...patch.stt },
        tts: { ...settings.tts, ...patch.tts },
        ui: { ...settings.ui, ...patch.ui },
      }
      state.voice.live_timeout = settings.voice.live_timeout
      state.dry_run = settings.general.dry_run
      state.live_access = settings.general.live_access
      state.live_access_until = settings.general.live_access_until
      state.llm.enabled = settings.llm.enabled
      phone.screen_mode = state.llm.screen_mode = !state.llm.enabled || state.dry_run
        ? 'off' : settings.llm.auto_screen ? 'image' : 'request'
      state.ui = settings.ui
      pushState()
      return { ok: true, errors: [], restart: Boolean(patch.stt), settings: structuredClone(settings) }
    },
    async llm_test(request: LlmRequest) {
      await pause(700)
      const profile = profiles.find((p) => p.name === request.profile)
      if (profile?.key_env && !profile.key_set && !request.key) {
        return { ok: false, text: '', ms: 0, error: `нет ключа API для профиля ${request.profile}` }
      }
      return { ok: true, text: 'Да.', ms: 840, error: '' }
    },
    async llm_models(request: LlmRequest) {
      await pause(400)
      const profile = profiles.find((p) => p.name === request.profile)
      return { ok: true, models: profile?.models ?? [], error: '' }
    },
    async llm_save(request: LlmRequest) {
      const profile = profiles.find((p) => p.name === request.profile)
      if (profile) {
        profile.model = request.model
        const options = profile.efforts?.[request.model]
        if (options && request.effort) options.value = request.effort
        profile.configured = true
        if (request.base_url) profile.base_url = request.base_url
        if (request.key) {
          for (const item of profiles.filter((p) => p.key_env === profile.key_env)) {
            item.key_set = true
            item.key_hint = `••••${request.key.slice(-4)}`
          }
        }
        state.llm = { ...state.llm, profile: profile.name, title: profile.title, model: profile.model, ready: true, problem: '' }
        settings = { ...settings, llm: { ...settings.llm, profile: profile.name } }
      }
      pushState()
      return { ok: true, errors: [], restart: false, settings: structuredClone(settings) }
    },
    async llm_forget_key(name: string) {
      const profile = profiles.find((p) => p.name === name)
      if (profile) {
        for (const item of profiles.filter((p) => p.key_env === profile.key_env)) {
          item.key_set = false
          item.key_hint = ''
        }
      }
      return { ok: true, errors: [], restart: false, settings: structuredClone(settings) }
    },
    async open_key_page() {},
    async tts_save_key(engine: KeyedEngine, key: string) {
      settings = { ...settings, tts_keys: { ...settings.tts_keys, [engine]: { set: true, hint: `••••${key.slice(-4)}`, from_system: false } } }
      return { ok: true, errors: [], restart: false, settings: structuredClone(settings) }
    },
    async tts_forget_key(engine: KeyedEngine) {
      settings = { ...settings, tts_keys: { ...settings.tts_keys, [engine]: { set: false, hint: '', from_system: false } } }
      return { ok: true, errors: [], restart: false, settings: structuredClone(settings) }
    },
    async open_tts_key_page() {},
    async voice_pause(paused: boolean) {
      state.voice.paused = paused
      state.voice.live = false
      state.voice.state = paused ? 'paused' : 'idle'
      pushState()
      return structuredClone(state)
    },
    async voice_listen() {
      state.voice.state = 'listening'
      emit({ type: 'voice', payload: { state: 'listening', detail: '' } })
    },
    async phone_control(action, address) {
      if (!phone.enabled && (action === 'ask' || action === 'direct')) phone.confirm_actions = action === 'ask'
      if (action === 'enable') {
        phone.enabled = true
        phone.address = phone.saved_address = address ?? ''
      } else if (action === 'disable' || action === 'forget') {
        phone.enabled = false
        phone.address = phone.saved_address = ''
        if (action === 'forget') phone.paired = false
      } else if (action === 'qr') return { ...phone, error: 'QR-код доступен при запуске с Python' }
      if (state.phone_enabled !== phone.enabled) {
        state.phone_enabled = phone.enabled
        pushState()
      }
      return structuredClone(phone)
    },
    async live_mode(mode) {
      state.live_task = { id: '', mode, phase: 'idle', note: '', steps: [], index: 0 }
      pushState()
      return true
    },
    async live_control(id, action, index) {
      const t = state.live_task
      if (t.id !== id || t.index !== index) return false
      if (action === 'next') t.index++
      t.phase = action === 'stop' || action === 'steer' ? 'cancelled'
        : action === 'pause' ? 'paused' : t.index > t.steps.length ? 'done' : t.mode === 'guide' ? 'guide' : 'running'
      pushState()
      return true
    },
    async voice_live(enabled: boolean) {
      state.voice.live = enabled
      state.voice.state = enabled ? 'listening' : 'idle'
      state.busy = false
      pushState()
      emit({ type: 'voice', payload: { state: state.voice.state, detail: '' } })
    },
    async voice_stop() {
      state.voice.live = false
      state.voice.state = 'idle'
      pushState()
      state.busy = false
      emit({ type: 'stopped', payload: {} })
      emit({ type: 'busy', payload: { busy: false } })
      emit({ type: 'voice', payload: { state: 'idle', detail: '' } })
    },
    async send_text(text: string) {
      void simulate(text)
    },
    async confirm_answer() {},
    async overlay_dismiss() {},
    async set_volume(percent: number) {
      state.volume.percent = percent
      return structuredClone(state)
    },
    async toggle_mute() {
      state.volume.muted = !state.volume.muted
      return structuredClone(state)
    },
    async run_scenario(id: string) {
      void simulate(state.scenarios.find((s) => s.id === id)?.phrase ?? id)
    },
    async preview_voice() {},
    async level_meter(on: boolean) {
      window.clearInterval(meter)
      if (on) {
        meter = window.setInterval(
          () => emit({ type: 'level', payload: { value: Math.abs(Math.sin(Date.now() / 300)) * 0.7 } }),
          80,
        )
      }
    },
    async window_action() {},
    async window_resize() {},
    async pause_hotkeys() {},
    async open_path() {},
    ...createMockCommands((phrase) => void simulate(phrase)),
    async history(query: HistoryQuery) {
      let items = history
      const index = query.before ? items.findIndex((item) => item.id === query.before) : -1
      if (index >= 0) items = items.slice(index + 1)
      const needle = (query.search ?? '').trim().toLowerCase()
      items = items.filter((item) => {
        if (query.filter === 'errors' && item.ok) return false
        if ((query.filter === 'llm' || query.filter === 'local') && item.route !== query.filter) return false
        return !needle || [item.phrase, item.reply, item.error].some((text) => text.toLowerCase().includes(needle))
      })
      const limit = query.limit ?? 50
      return structuredClone({ items: items.slice(0, limit), more: items.length > limit })
    },
    async reload_commands() {
      return { count: 42, issues: [] }
    },
    async timer_cancel(id: string) {
      state.timers = state.timers.filter((alarm) => alarm.id !== id)
      pushState()
      return structuredClone(state)
    },
    async update_check() {
      pushUpdate({ checking: true, error: '' })
      await pause(600)
      pushUpdate({ checking: false, checked: true, release: mockRelease })
      return structuredClone(state.update)
    },
    async update_install() {
      if (!state.update.release || state.update.installing) return structuredClone(state.update)
      pushUpdate({ installing: true, step: 'Готовлю обновление', progress: null })
      void (async () => {
        for (let percent = 0; percent <= 100; percent += 10) {
          await pause(250)
          pushUpdate({ step: `Скачиваю обновление: ${percent}% (${(percent * 1.8).toFixed(0)} МБ из 180 МБ)`, progress: percent / 100 })
        }
        pushUpdate({ step: 'Ставлю обновление — Джарвис перезапустится сам', progress: null })
      })()
      return structuredClone(state.update)
    },
    async update_open_page() {},
    async restart() {},
  }
}
