import { ArrowRight, Check, CircleAlert, ListOrdered, MousePointer2, Navigation, Pause, Play, Send, Smartphone, Square } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { call } from '../lib/bridge'
import type { LiveAccessMode, LiveControl, LiveMode, LiveTask } from '../lib/types'
import { useLiveAccess } from '../lib/useLiveAccess'
import { Button, TextInput, cx } from './ui'

const modes = [
  { id: 'act', icon: MousePointer2, label: 'Выполнить', hint: 'Джарвис выполнит шаги и спросит перед рискованным действием.' },
  { id: 'plan', icon: ListOrdered, label: 'Показать план', hint: 'Вы увидите шаги заранее. Джарвис ничего не изменит.' },
  { id: 'guide', icon: Navigation, label: 'Подсказывать', hint: 'Выполняйте шаги сами и говорите «Дальше» после каждого.' },
] as const

function heading(task: LiveTask): string {
  if (task.note) return task.note
  if (task.phase === 'done') return task.mode === 'plan' ? 'План без выполнения' : task.mode === 'guide' ? 'Конец подсказок' : 'Задача завершена'
  if (task.phase === 'cancelled') return 'Задача остановлена'
  if (task.phase === 'failed') return 'Задача не завершена'
  if (task.phase === 'paused') return 'Задача на паузе'
  if (task.phase === 'guide') return 'Выполните шаг и скажите «Дальше»'
  if (task.mode === 'plan') return 'Составляю план…'
  return task.index ? 'Выполняю задачу' : 'Обрабатываю запрос…'
}

function actionHint(access: LiveAccessMode, until: number, dryRun: boolean) {
  if (dryRun) return 'Включён пробный режим. Джарвис только покажет действия.'
  if (access === 'ask') return modes[0].hint
  const when = access === 'month' ? ' до ' + new Date(until * 1000).toLocaleString('ru-RU', { dateStyle: 'short', timeStyle: 'short' }) : ''
  return `Полный доступ${when}. Джарвис спросит только перед выключением и перезагрузкой ПК.`
}

export function LivePanel({ task, live, dryRun, access, until }: {
  task: LiveTask
  live: boolean
  dryRun: boolean
  access: LiveAccessMode
  until: number
}) {
  const hint = actionHint(useLiveAccess(access, until), until, dryRun)
  const running = ['running', 'paused', 'guide'].includes(task.phase)
  const [saving, setSaving] = useState(false)
  const [problem, setProblem] = useState('')
  const [text, setText] = useState('')
  const list = useRef<HTMLOListElement>(null)
  const paused = task.phase === 'paused'
  const mode = modes.find((item) => item.id === task.mode) ?? modes[0]
  const showSteps = running || (task.steps.length > 0 && (live || task.mode === 'plan'))

  useEffect(() => {
    setText('')
    setProblem('')
  }, [task.id])

  useEffect(() => {
    const box = list.current
    const row = box?.querySelector<HTMLElement>('[aria-current="step"]')
    if (box && row && running && task.mode !== 'plan') {
      box.scrollTop = Math.max(0, row.offsetTop - (box.clientHeight - row.offsetHeight) / 2)
    }
  }, [task.index, task.mode, running])

  async function choose(next: LiveMode) {
    if (saving || running || task.mode === next) return
    setSaving(true)
    const ok = await call('live_mode', next)
    setProblem(ok ? '' : 'Не удалось сохранить режим. Попробуйте ещё раз.')
    setSaving(false)
  }

  async function control(action: LiveControl) {
    const ok = await call('live_control', task.id, action, task.index, action === 'steer' ? text.trim() : '')
    if (ok && action === 'steer') setText('')
  }

  return (
    <div className="pb-5">
      {task.origin === 'phone' ? (
        <div className="flex items-center gap-2 border-t border-line pt-4 text-[13px] text-muted">
          <Smartphone size={15} /> Задача с телефона · {mode.label}
        </div>
      ) : (
        <>
          <div role="group" aria-label="Действия в Live" className="inline-flex max-w-full flex-wrap gap-1 rounded-xl border border-line bg-surface-2 p-1">
            {modes.map(({ id, icon: Icon, label, hint: description }) => (
              <button
                type="button" key={id} title={id === 'act' ? hint : description} aria-pressed={task.mode === id}
                onClick={() => void choose(id)} disabled={saving || running}
                className={cx(
                  'inline-flex items-center gap-2 rounded-lg px-3 py-1.5 text-[13px] font-medium transition disabled:cursor-default',
                  task.mode === id ? 'bg-accent/20 text-text ring-1 ring-inset ring-accent/50' : 'text-muted enabled:hover:bg-surface-3 enabled:hover:text-text',
                )}
              >
                <Icon size={15} /> {label}
              </button>
            ))}
          </div>
          {problem && <p role="alert" className="mt-2 text-[13px] text-danger">{problem}</p>}
          {!running && <p className="mt-2 text-[12.5px] text-muted">{mode.id === 'act' ? hint : mode.hint}</p>}
        </>
      )}

      {showSteps && (
        <div className="mt-4 rounded-2xl border border-line bg-surface-2/50 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className={cx('text-[13px] font-medium', paused && 'text-warn')} role="status">{heading(task)}</p>
            {task.steps.length > 0 && task.mode !== 'plan' && (
              <span className="text-[12px] text-muted tabular-nums">Шаг {task.index || 1} из {task.steps.length}</span>
            )}
          </div>
          {task.steps.length > 0 && (
            <ol ref={list} className="relative mt-2 max-h-40 space-y-0.5 overflow-y-auto">
              {task.steps.map((title, i) => {
                const issue = task.issues?.includes(i + 1)
                const current = i + 1 === task.index && running && task.mode !== 'plan'
                const done = !issue && task.mode !== 'plan' && !dryRun && (i + 1 < task.index || (i < task.index && task.phase === 'done'))
                return (
                  <li
                    key={i} aria-current={current ? 'step' : undefined}
                    className={cx('flex items-start gap-2.5 rounded-lg px-2 py-1.5 text-[13px] leading-5', current ? 'bg-accent/10' : done && 'text-muted')}
                  >
                    <span className={cx('flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[11px] font-medium',
                      issue ? 'text-warn' : current ? 'bg-accent/20 text-text' : done ? 'text-ok' : 'bg-surface-3 text-muted')}>
                      {issue ? <CircleAlert aria-label="Результат не подтверждён" size={14} /> : done ? <Check size={14} /> : i + 1}
                    </span>
                    <span className="min-w-0 break-words">{title}{issue && <span className="text-muted"> · не подтверждено</span>}</span>
                  </li>
                )
              })}
            </ol>
          )}
          {running && (
            <>
              <div className="mt-3 flex flex-wrap items-center gap-2">
                {task.phase === 'guide' && (
                  <Button variant="primary" icon={<ArrowRight size={15} />} onClick={() => void control('next')}>Дальше</Button>
                )}
                <Button icon={paused ? <Play size={14} /> : <Pause size={14} />} onClick={() => void control(paused ? 'resume' : 'pause')}>
                  {paused ? 'Продолжить задачу' : 'Приостановить'}
                </Button>
                <Button variant="danger" icon={<Square size={12} fill="currentColor" />} onClick={() => void control('stop')}>
                  Остановить задачу
                </Button>
                <span className="ml-auto text-[12px] text-muted">Дважды Esc — остановить</span>
              </div>
              <form className="mt-3 flex gap-2" onSubmit={(event) => {
                event.preventDefault()
                if (text.trim()) void control('steer')
              }}>
                <TextInput className="min-w-0 flex-1" aria-label="Уточнение задачи" value={text} maxLength={1000}
                  onChange={(event) => {
                    if (!text && event.target.value && !paused) void control('pause')
                    setText(event.target.value)
                  }} placeholder="Уточните задачу голосом или напишите здесь" />
                <Button type="submit" disabled={!text.trim()} icon={<Send size={14} />}>Уточнить</Button>
              </form>
            </>
          )}
        </div>
      )}
    </div>
  )
}
