import {useEffect, useId, useRef, useState, type FormEvent, type ReactNode} from 'react'
import './menus.css'

type CaseSummary = {name: string; loads?: readonly unknown[]}
type CaseDialogProps = {
  cases: readonly CaseSummary[]
  initialCaseName?: string
  onCancel: () => void
}

export type LoadCaseChange = {originalName?: string; name: string}
export type AnalysisOptions = {caseName: string; steps: number}

type ModalProps = {
  title: string
  children: ReactNode
  error?: string
  onSubmit: () => void
  onCancel: () => void
}

function DesktopDialog({title, children, error, onSubmit, onCancel}: ModalProps) {
  const ref = useRef<HTMLDialogElement>(null)
  const titleId = useId()
  const errorId = useId()
  useEffect(() => {
    const dialog = ref.current
    if (!dialog) return
    if (!dialog.open) dialog.showModal()
    return () => {if (dialog.open) dialog.close()}
  }, [])

  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    onSubmit()
  }

  return <dialog ref={ref} className="studio-dialog" aria-labelledby={titleId}
    aria-describedby={error ? errorId : undefined}
    onCancel={e => {e.preventDefault(); onCancel()}}>
    <form className="studio-dialog-form" onSubmit={submit} noValidate>
      <div className="studio-dialog-title">
        <h2 id={titleId}>{title}</h2>
        <button type="button" className="studio-dialog-close" onClick={onCancel} aria-label="Close dialog">×</button>
      </div>
      <div className="studio-dialog-body">
        {children}
        {error && <div className="studio-dialog-error" id={errorId} role="alert">{error}</div>}
      </div>
      <div className="studio-dialog-actions">
        <button type="submit" className="studio-dialog-ok">OK</button>
        <button type="button" onClick={onCancel}>Cancel</button>
      </div>
    </form>
  </dialog>
}

function uniqueCaseName(cases: readonly CaseSummary[]) {
  let index = 1
  while (cases.some(item => item.name === `CASE${index}`)) index++
  return `CASE${index}`
}

/** Define a new or rename an existing static load case, without editing until OK. */
export function LoadCaseDialog({cases, initialCaseName, onCommit, onCancel}: CaseDialogProps & {
  onCommit: (change: LoadCaseChange) => void
}) {
  const initial = cases.find(item => item.name === initialCaseName)?.name ?? ''
  const [originalName, setOriginalName] = useState(initial)
  const [name, setName] = useState(initial || uniqueCaseName(cases))
  const [error, setError] = useState('')
  const selectorId = useId()
  const nameId = useId()
  const typeId = useId()
  const current = cases.find(item => item.name === originalName)

  function choose(value: string) {
    setOriginalName(value)
    setName(value || uniqueCaseName(cases))
    setError('')
  }

  function commit() {
    const trimmed = name.trim()
    if (!trimmed) return setError('Enter a load case name.')
    if (cases.some(item => item.name === trimmed && item.name !== originalName)) {
      return setError('A load case with this name already exists.')
    }
    if (originalName && !current) return setError('This load case no longer exists.')
    onCommit({originalName: originalName || undefined, name: trimmed})
  }

  return <DesktopDialog title="Define Load Case" error={error} onSubmit={commit} onCancel={onCancel}>
    <fieldset className="studio-dialog-group">
      <legend>Load case definition</legend>
      <div className="studio-dialog-field">
        <label htmlFor={selectorId}>Load case</label>
        <select id={selectorId} value={originalName} onChange={e => choose(e.target.value)} autoFocus>
          <option value="">(New load case)</option>
          {cases.map(item => <option key={item.name} value={item.name}>{item.name}</option>)}
        </select>
      </div>
      <div className="studio-dialog-field">
        <label htmlFor={nameId}>Case name</label>
        <input id={nameId} value={name} onChange={e => {setName(e.target.value); setError('')}} required autoComplete="off"/>
      </div>
      <div className="studio-dialog-field">
        <label htmlFor={typeId}>Analysis type</label>
        <select id={typeId} disabled value="static"><option value="static">Static</option></select>
      </div>
      <p className="studio-dialog-note">
        {current ? 'Existing nodal loads are preserved when renaming a case.' : 'New cases start with no applied nodal loads.'}
        {' '}Assign loads separately.
      </p>
    </fieldset>
  </DesktopDialog>
}

/** Pick a load case and static load step count; Cancel leaves both unchanged. */
export function AnalysisOptionsDialog({cases, initialCaseName, initialSteps, onCommit, onCancel}: CaseDialogProps & {
  initialSteps: number
  onCommit: (options: AnalysisOptions) => void
}) {
  const initial = cases.find(item => item.name === initialCaseName)?.name ?? cases[0]?.name ?? ''
  const [caseName, setCaseName] = useState(initial)
  const [steps, setSteps] = useState(String(initialSteps))
  const [error, setError] = useState('')
  const caseId = useId()
  const typeId = useId()
  const stepsId = useId()

  function commit() {
    const count = Number(steps)
    if (!cases.some(item => item.name === caseName)) return setError('Select an existing load case.')
    if (!steps.trim() || !Number.isInteger(count) || count < 1 || count > 100) {
      return setError('Enter a whole number of load steps from 1 to 100.')
    }
    onCommit({caseName, steps: count})
  }

  return <DesktopDialog title="Set Analysis Options" error={error} onSubmit={commit} onCancel={onCancel}>
    <fieldset className="studio-dialog-group">
      <legend>Analysis case</legend>
      <div className="studio-dialog-field">
        <label htmlFor={caseId}>Load case to run</label>
        <select id={caseId} value={caseName} onChange={e => {setCaseName(e.target.value); setError('')}} autoFocus required>
          {cases.map(item => <option key={item.name} value={item.name}>{item.name}</option>)}
          {!cases.length && <option value="">No load cases defined</option>}
        </select>
      </div>
      <div className="studio-dialog-field">
        <label htmlFor={typeId}>Analysis type</label>
        <select id={typeId} value="static" disabled><option value="static">Static</option></select>
      </div>
    </fieldset>
    <fieldset className="studio-dialog-group">
      <legend>Load control</legend>
      <div className="studio-dialog-field">
        <label htmlFor={stepsId}>Number of steps</label>
        <input id={stepsId} type="number" min={1} max={100} step={1} required value={steps}
          onChange={e => {setSteps(e.target.value); setError('')}}/>
      </div>
      <p className="studio-dialog-note">The total load is applied in equal increments.</p>
    </fieldset>
  </DesktopDialog>
}
