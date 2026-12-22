import { AudioLines, ExternalLink, Mic, QrCode, RefreshCw, ShieldCheck, Smartphone, Unlink, Wifi } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Badge, Button, Card, CardTitle, IconButton, Select, Toggle } from '../components/ui'
import { call } from '../lib/bridge'
import { screenHint } from '../lib/format'
import type { PhoneAction, PhoneStatus } from '../lib/types'

function usePhone() {
  const [phone, setPhone] = useState<PhoneStatus | null>(null)
  const [pending, setPending] = useState<PhoneAction | null>(null)
  const busy = pending !== null
  const [error, setError] = useState('')
  const serial = useRef(0)
  const qr = useRef('')
  const run = useCallback(async (action: PhoneAction, address?: string) => {
    const version = ++serial.current
    if (action !== 'status') {
      setPending(action)
      setError('')
    }
    const value = await call('phone_control', action, address)
    if (version !== serial.current) {
      if (value?.qr) void call('phone_control', 'cancel')
      return
    }
    setPending(null)
    if (!value) {
      setError('Не удалось связаться с Джарвисом')
      return
    }
    if (!value.seconds || !value.enabled || value.connected) qr.current = ''
    else if (value.qr) qr.current = value.qr
    setPhone({ ...value, qr: qr.current })
    if (value.error) setError(value.error)
    else if (action !== 'status') setError('')
  }, [])
  useEffect(() => {
    void run('status')
    return () => {
      serial.current++
      if (qr.current) void call('phone_control', 'cancel')
      qr.current = ''
    }
  }, [run])
  useEffect(() => {
    if ((!phone?.enabled && !phone?.saved_address) || busy) return
    const id = window.setInterval(() => void run('status'), 1000)
    return () => window.clearInterval(id)
  }, [busy, phone?.enabled, phone?.saved_address, run])
  return { phone, busy, enabling: pending === 'enable', error, run }
}

export function PhonePage() {
  const { phone, run, busy, enabling, error } = usePhone()
  const [selected, setSelected] = useState('')
  const [removing, setRemoving] = useState(false)
  const address = phone?.address || phone?.addresses.find((item) => item.address === selected)?.address || phone?.addresses[0]?.address
  const restoring = Boolean(phone?.saved_address && !phone.enabled)
  const label = phone?.connected ? 'Телефон подключён' : phone?.enabled ? 'Доступ включён'
    : restoring && !error ? 'Восстанавливаю доступ' : 'Доступ выключен'
  return (
    <div className="mx-auto flex max-w-3xl flex-col gap-5 p-7">
      <div className="flex items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-[22px] font-semibold tracking-tight">Телефон</h1>
          <p className="mt-1 text-[13px] text-muted">Голосовое управление компьютером с Android</p>
        </div>
        <Button icon={<ExternalLink size={15} />} onClick={() => void call('update_open_page')}>APK на GitHub</Button>
      </div>
      <Card>
        <CardTitle icon={<Wifi size={17} />} title="Подключение по локальной сети"
          action={phone && <Badge tone={phone.enabled ? 'ok' : 'neutral'}>{label}</Badge>} />
        {phone && <>
          {restoring ? (
            <div className="flex items-center gap-4">
              <p className="flex-1 text-[13px] leading-relaxed">
                {error ? 'Сохранённый адрес ПК' : 'Жду готовности распознавания речи и адреса'} {phone.saved_address}.
                Чтобы выбрать другой адрес, отключите доступ и включите его заново.
              </p>
              <Button disabled={busy} onClick={() => void run('disable')}>Отключить доступ</Button>
            </div>
          ) : phone.enabled ? (
            <div className="flex flex-wrap items-center gap-2">
              <div className="mr-auto flex items-center gap-3">
                <span className="rounded-xl bg-accent/10 p-2.5 text-accent"><Smartphone size={22} /></span>
                <div>
                  <p className="text-sm font-medium">{phone.connected
                    ? phone.active ? 'Голосовой сеанс' : 'Готов к командам'
                    : phone.paired ? 'Откройте Джарвиса на телефоне' : 'Жду подключения'}</p>
                  <p className="mt-0.5 text-[12.5px] text-muted">
                    {phone.connected ? `Телефон · ${phone.connected}` : `ПК · ${address}:${phone.port}`}
                  </p>
                </div>
              </div>
              {!phone.connected && !phone.qr &&
                <Button variant="primary" icon={<QrCode size={16} />} disabled={busy} onClick={() => void run('qr')}>
                  Показать QR-код
                </Button>}
              {phone.active && <Button variant="danger" onClick={() => void run('stop')}>Остановить</Button>}
              <Button disabled={busy} onClick={() => void run('disable')}>Отключить доступ</Button>
            </div>
          ) : (
            <>
              <p className="text-[13px] leading-relaxed">
                Подключите телефон по Wi-Fi к той же сети, что и ПК. Выберите адрес компьютера в этой сети.
              </p>
              <div className="mt-4 flex flex-wrap items-center gap-2">
                {address ?
                  <Select label="Локальный адрес ПК" value={address} onChange={setSelected} className="min-w-0 flex-1"
                    options={phone.addresses.map((item) => ({ value: item.address, title: `${item.name} · ${item.address}` }))} /> :
                  <span className="flex-1 text-[13px] text-warn">Не вижу локальной сети. Проверьте Wi-Fi или Ethernet.</span>}
                <IconButton label="Обновить адреса" disabled={busy} onClick={() => void run('status')}><RefreshCw size={15} /></IconButton>
                <Button variant="primary" busy={enabling} disabled={!address || busy} onClick={() => void run('enable', address)}>
                  {enabling ? 'Подготовка…' : 'Включить доступ'}
                </Button>
              </div>
              <p className="mt-3 text-[12.5px] text-muted">
                {enabling ? 'Готовлю распознавание речи на ПК. Первая загрузка модели может занять несколько минут.' :
                  'После перезапуска Джарвис восстановит доступ на выбранном адресе. Кнопка «Отключить доступ» отменит это.'}
              </p>
            </>
          )}
          {phone.enabled && (
            <p className="mt-3 text-[12.5px] text-muted">
              После перезапуска Джарвис восстановит доступ на {phone.address}.
            </p>
          )}
          <div className="mt-4 flex items-center gap-4 border-t border-line pt-4">
            <div className="flex-1">
              {!phone.enabled && !restoring && <p className="mb-1 text-sm font-medium">Подтверждать рискованные действия</p>}
              <p className="text-[12.5px] leading-relaxed text-muted">
                {phone.confirm_actions
                  ? 'При разовой команде с рискованным действием Джарвис попросит подтвердить его на телефоне.'
                  : 'В режиме «Команда» запросы с телефона и шаги нейросети выполняются сразу, в том числе команды PowerShell.'}
              </p>
              <p className="mt-1 text-[12.5px] leading-relaxed text-muted">
                Выключение ПК всегда нужно подтвердить на телефоне. В Live также требуется подтверждение перезагрузки. Остальные разрешения для Live выберите в настройках ПК в разделе «Безопасность и файлы».
              </p>
            </div>
            {!phone.enabled && !restoring && <Toggle label="Подтверждать рискованные действия" checked={phone.confirm_actions}
              disabled={busy} onChange={(ask) => void run(ask ? 'ask' : 'direct')} />}
          </div>
          {phone.qr && (
            <div className="mt-5 flex flex-wrap items-center gap-5 rounded-xl border border-line bg-surface-2 p-4">
              <img className="w-56 shrink-0 rounded-lg" style={{ imageRendering: 'pixelated' }}
                alt="Одноразовый QR-код для привязки телефона" draggable={false} src={phone.qr} />
              <div className="min-w-52 flex-1 space-y-3 text-[13px] leading-relaxed">
                <h2 className="text-[15px] font-semibold">Откройте «Джарвис» на Android</h2>
                <p>Нажмите «Сканировать QR-код» и наведите камеру на код.</p>
                <p className="text-warn">{phone.paired
                  ? 'Новая привязка отзовёт доступ у предыдущего телефона.'
                  : 'Код даёт управление ПК. Показывайте его только своему телефону.'}</p>
                <div className="flex flex-wrap items-center gap-2 text-muted">
                  <ShieldCheck size={15} className="text-ok" /> Действует ещё {phone.seconds} с
                  <Button variant="ghost" onClick={() => void run('cancel')}>Скрыть</Button>
                </div>
              </div>
            </div>
          )}
          {phone.paired && (
            <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-line pt-3 text-[12.5px] text-muted">
              {removing ? (
                <>
                  Телефон потеряет доступ. Для подключения потребуется новый код.
                  <Button variant="danger" onClick={() => { setRemoving(false); void run('forget') }}>Отозвать доступ</Button>
                  <Button variant="ghost" onClick={() => setRemoving(false)}>Отмена</Button>
                </>
              ) : (
                <>
                  <span className="mr-auto">Телефон привязан. Если адрес ПК изменился, отсканируйте новый код.</span>
                  <Button variant="ghost" icon={<Unlink size={14} />} onClick={() => setRemoving(true)}>Отвязать</Button>
                </>
              )}
            </div>
          )}
        </>}
        {error && <p role="alert" className="mt-3 text-[13px] text-danger">{error}</p>}
        {!phone && !error && <p className="text-[13px] text-muted">Проверяю подключение…</p>}
      </Card>
      {phone && !phone.paired && !phone.qr && (
        <Card>
          <CardTitle icon={<QrCode size={16} />} title="Как привязать телефон" />
          <ol className="space-y-3 text-[13px]">
            {['Установите APK Джарвиса на Android 8 или новее.', 'Включите доступ на этой странице и нажмите «Показать QR-код».',
              'Откройте приложение на телефоне и нажмите «Сканировать QR-код».'].map((step, index) => (
              <li key={step} className="flex items-center gap-3">
                <span className="grid size-6 shrink-0 place-items-center rounded-full bg-accent/10 text-xs font-medium text-accent">{index + 1}</span>
                {step}
              </li>
            ))}
          </ol>
        </Card>
      )}
      <div className="grid grid-cols-2 gap-4">
        <Card>
          <CardTitle icon={<Mic size={16} />} title="Команда" />
          <p className="text-[13px] leading-relaxed">Нажмите на сферу в приложении и скажите одну фразу. После паузы запись завершится.</p>
        </Card>
        <Card>
          <CardTitle icon={<AudioLines size={16} />} title="Live режим" />
          <p className="text-[13px] leading-relaxed">Говорите без имени и перебивайте ответ. Для остановки скажите «стоп» или нажмите на сферу.</p>
        </Card>
      </div>
      <p className="flex items-start gap-2.5 text-[12.5px] leading-relaxed text-muted">
        <ShieldCheck size={16} className="mt-0.5 shrink-0" />
        Речь распознаётся на ПК. Локальные команды не уходят в модель. {phone && screenHint[phone.screen_mode]}{' '}
        Телефон использует голос из настроек ПК. При выборе облачного голоса текст ответа получит сервис озвучки.
      </p>
    </div>
  )
}
