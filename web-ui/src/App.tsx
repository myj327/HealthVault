import { useEffect, useMemo, useRef, useState } from 'react'
import SkillReviewPanel from './SkillReviewPanel'
import PersonalSkillPanel from './PersonalSkillPanel'
import SharedExperiencePanel from './SharedExperiencePanel'
import KnowledgeReviewPanel from './KnowledgeReviewPanel'
import EvidenceLocation, { type Evidence } from './EvidenceLocation'
import CalendarPanel from './CalendarPanel'
import Annual from './Annual'
import './unsaved.css'
import { Classify, Records } from './Records'
import {stepNames, emptyArchive, rowsFor, specialties, type Archive, type Label, type Entry, type Routine, type Step} from './archive'
import {departments} from './visitReview'
import { PersonalVisit } from './VisitPlan'
import ImportQueue from './ImportQueue'
import {CheckReport, ImageResults, SourceFile, ReportNotes, ResultTable} from './ReportReview'
import {LabLearning,type Apply} from './EditDialog'
import type {Hint,ResultRow} from './labEdit'

function Wordmark(){
  return <span className="hv-logo"><svg viewBox="0 0 40 40" aria-hidden="true">
    <rect width="40" height="40" rx="13" fill="currentColor"/>
    <path fill="none" stroke="white" strokeWidth="3.4" strokeLinecap="round" strokeLinejoin="round" d="M11 10v20M11 20h7l4 10 7-20"/>
    <circle cx="19" cy="11.5" r="2.6" fill="#cafa99"/>
  </svg><strong>Health<span>Vault</span></strong></span>
}

type Issue = { code: string; message: string; line?: number; quote?: string; indicator_code?: string }
type Indicator = ResultRow & {
  code: string; display_name: string; value: number; unit: string; flag?: string
  reference_range?: { lower: number | null; upper: number | null; text?: string }; evidence?: Evidence
}
type ImagingFinding = {
  finding_id: string; finding_type: string; body_site: string; laterality: string; location: string
  dimensions_mm: number[]; original_dimensions: string; original_unit: string
  state?:string; shape?:string
  evidence?: Evidence
}
type Preview = {
  status: string; can_confirm?: boolean
  report?: { report_id?: string; report_date?: string; facility?: string }
  indicators?: Indicator[]; imaging_findings?: ImagingFinding[]; clinical_items?: Array<{ kind: string; original_text: string; normalized_date?: string | null; date_status?: string; evidence?: Evidence }>
  other_findings?: Array<{ evidence: { line_start: number; line_end: number; quote: string } }>
  issues?: Issue[]; warnings?: Issue[]
  review_rows?:Array<Indicator & {reason:string}>
}
export type Draft = {
  review_preview?:Preview
  lab_suggestions?:Hint[]
  token: string; source_id?: string; report_text: string; input_kind?: 'text' | 'image' | 'pdf'; preview?: Preview | null
  preview_sha256?: string; image_sha256?: string; image_url?: string | null
  original_text?: string; ocr_reviewed?: boolean; processing_status?: string; processing_error?: string | null; saved?: boolean
  archived_at?: string | null; duplicate_of?: { image_filename?: string | null; source_id: string } | null
}
type ReportUpload = { token: string; source_id: string; input_kind: string; image_filename: string | null; processing_status: string; updated_at: string; archived_at?: string | null; duplicate_of?: { source_id: string } | null }
type TimelineReport = { report_id: string; report_date: string; facility: string; indicators: Indicator[]; clinical_items?:Array<{kind:string;original_text:string}>; imaging_findings?: ImagingFinding[] }
type Timeline = { status: string; report_count: number; indicator_count: number; timeline: TimelineReport[] }
type ReportDetail = { report_id: string; report_date: string; facility: string; source_id: string; report_text: string; original_text?: string | null; original_asset: { filename: string; media_type: string; sha256: string } | null }
type AuthAccount = { username: string; profile_id: string; csrf_token: string; is_admin: boolean }
type ComparisonPoint = { report_id: string; report_date: string; value: number; evidence: Evidence }
type Comparison = { code: string; display_name: string; unit: string; earliest: ComparisonPoint; latest: ComparisonPoint; absolute_change: number; relative_change_percent: number | null; trend: { direction: string; slope_per_year: number | null; annual_points: ComparisonPoint[] } }
type Comparisons = { status: string; comparisons: Comparison[]; issues: Issue[]; year_selection?: { start_year: number; end_year: number } }
type AnswerSource = { kind: 'knowledge' | 'record' | 'official_web'; citation_id: string; title: string; detail: string; url: string; publisher?: string; retrieved_on?: string; updated_on?: string | null; report_id?: string; evidence_locator?: Evidence; report_links?: Array<{ report_id: string; title: string; evidence: Evidence }> }
type AnswerResult = { status: 'answered' | 'insufficient_evidence'; question: string; resolved_question?: string; answer: string; sources: AnswerSource[] }
type AnswerHistoryItem = AnswerResult & { mode: 'knowledge' | 'visit'; created_at: string }
type VisitBrief = { brief_markdown: string; report_count: number }
type AgentCapabilities = { status: string; memory: boolean; session_compaction: boolean; task_resume: boolean; mcp: boolean; mcp_scope: string; global_skills: boolean }
type AgentTask = { task_id: string; title: string; version: number; dialogue: Array<{ role: 'user' | 'assistant'; text: string; sources?: AnswerSource[] }>; fold_count: number; updated_at: string | null; checkpoint: { status: string; completed_steps: string[] } | null; answer?: string; tool_names?: string[]; memory_status?: string }
type AgentTaskSummary = { task_id: string; title: string; version: number; message_count: number; fold_count: number; updated_at: string }
type TrendPoint = { date: string; value: number; reportId: string; evidence?: Evidence }
type TrendSeries = { key: string; code: string; name: string; unit: string; points: TrendPoint[] }
type ImagingGroup = { key: string; label: string; rows: Array<{ reportId: string; date: string; finding: ImagingFinding }> }
type View = 'overview' | 'reports' | 'trends' | 'imaging' | 'knowledge' | 'visit' | 'agent' | 'skills' | 'calendar' | 'annual'

const initialTimeline: Timeline = { status: 'empty', report_count: 0, indicator_count: 0, timeline: [] }
const initialComparisons: Comparisons = { status: 'empty', comparisons: [], issues: [] }
let csrfToken = ''

function newSourceId() {
  return `report-${new Date().toISOString().slice(0, 10)}-${crypto.randomUUID().slice(0, 8)}`
}

function newTaskId() {
  return 'task-' + new Date().toISOString().slice(0, 10) + '-' + crypto.randomUUID().slice(0, 8)
}

async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers)
  if (init?.method && init.method !== 'GET' && csrfToken) headers.set('X-CSRF-Token', csrfToken)
  const response = await fetch(url, { ...init, headers, credentials: 'same-origin' })
  const body = await response.json().catch(() => ({}))
  if (!response.ok) {
    if (response.status === 401 && !url.startsWith('/api/auth/')) window.dispatchEvent(new Event('healthvault-auth-expired'))
    const detail = typeof body.detail === 'string' ? body.detail : body.detail?.issues?.[0]?.message || body.detail?.status || body.message
    throw new Error(detail || `请求失败（${response.status}）`)
  }
  return body as T
}

function jsonBody(value: unknown): RequestInit {
  return { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(value) }
}

function formatValue(value: number) {
  return Number.isFinite(value) ? String(value) : '—'
}

function Icon({ name, size = 20 }: { name: 'home' | 'file' | 'trend' | 'book' | 'visit' | 'plus' | 'check' | 'alert' | 'arrow' | 'upload' | 'spark' | 'calendar'; size?: number }) {
  const common = { width: size, height: size, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.8, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const, 'aria-hidden': true as const }
  const paths = {
    home: <><path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z"/><path d="M9 21v-7h6v7"/></>,
    file: <><path d="M5 3h9l5 5v13H5z"/><path d="M14 3v5h5M8 13h8M8 17h6"/></>,
    trend: <><path d="M3 20h18M5 16l5-5 4 3 5-7"/><path d="M16 7h3v3"/></>,
    book: <><path d="M12 6c-3-2-6-2-9-1v14c3-1 6-1 9 1 3-2 6-2 9-1V5c-3-1-6-1-9 1z"/><path d="M12 6v14"/></>,
    visit: <><path d="M8 3h8v4H8zM6 5H5a2 2 0 0 0-2 2v13h18V7a2 2 0 0 0-2-2h-1M7 12h10M7 16h7"/></>,
    calendar: <><rect x="3" y="5" width="18" height="16" rx="2"/><path d="M7 3v4M17 3v4M3 11h18M7 15h2M13 15h2M7 18h2"/></>,
    plus: <><path d="M12 5v14M5 12h14"/></>,
    check: <><path d="m5 12 4 4L19 6"/></>,
    alert: <><path d="M12 3 2 21h20zM12 9v5M12 18h.01"/></>,
    arrow: <><path d="M5 12h14m-6-6 6 6-6 6"/></>,
    upload: <><path d="M12 16V3m-5 5 5-5 5 5M4 16v4h16v-4"/></>,
    spark: <><path d="m12 2 1.7 6.3L20 10l-6.3 1.7L12 18l-1.7-6.3L4 10l6.3-1.7L12 2ZM19 17l.7 2.3L22 20l-2.3.7L19 23l-.7-2.3L16 20l2.3-.7L19 17Z"/></>,
  }
  return <svg {...common}>{paths[name]}</svg>
}

function buildSeries(timeline: Timeline): TrendSeries[] {
  const series = new Map<string, TrendSeries>()
  const reports = [...(timeline.timeline || [])].sort((a, b) => a.report_date.localeCompare(b.report_date) || a.report_id.localeCompare(b.report_id))
  for (const report of reports) {
    for (const item of report.indicators || []) {
      if (!Number.isFinite(item.value)) continue
      const key = `${item.code}::${item.unit}`
      if (!series.has(key)) series.set(key, { key, code: item.code, name: item.display_name, unit: item.unit, points: [] })
      series.get(key)!.points.push({ date: report.report_date, value: item.value, reportId: report.report_id, evidence: item.evidence })
    }
  }
  return [...series.values()].filter(item => item.points.length >= 2).sort((a, b) => a.name.localeCompare(b.name, 'zh-CN'))
}

function buildImagingGroups(timeline: Timeline): ImagingGroup[] {
  const groups = new Map<string, ImagingGroup>()
  for (const report of timeline.timeline || []) {
    for (const finding of report.imaging_findings || []) {
      const key = [finding.finding_type, finding.body_site, finding.laterality, finding.location].join('::')
      const type = finding.finding_type === 'fibroid' ? '肌瘤' : finding.finding_type==='plaque'?'斑块':'结节'
      const side = finding.laterality === 'left' ? '左侧' : finding.laterality === 'right' ? '右侧' : ''
      if (!groups.has(key)) groups.set(key, { key, label: `${finding.body_site}${side}${finding.location} ${type}`, rows: [] })
      groups.get(key)!.rows.push({ reportId: report.report_id, date: report.report_date, finding })
    }
  }
  return [...groups.values()].map(group => ({ ...group, rows: group.rows.sort((a, b) => b.date.localeCompare(a.date)) }))
    .sort((a, b) => a.label.localeCompare(b.label, 'zh-CN'))
}

export default function App() {
  const [view, setView] = useState<View>('overview')
  const [account, setAccount] = useState<AuthAccount | null>(null)
  const [authReady, setAuthReady] = useState(false)
  const [authMode, setAuthMode] = useState<'login' | 'register'>('login')
  const [authUsername, setAuthUsername] = useState('')
  const [authPassword, setAuthPassword] = useState('')
  const [extractionConsent, setExtractionConsent] = useState(false)
  const [answerConsent, setAnswerConsent] = useState(false)
  const [allowWebSearch, setAllowWebSearch] = useState(false)
  const [sourceId, setSourceId] = useState(newSourceId)
  const [reportText, setReportText] = useState('')
  const [sourceOpen, setSourceOpen] = useState(false)
  const [draft, setDraft] = useState<Draft | null>(null)
  const [uploads, setUploads] = useState<ReportUpload[]>([])
  const [uploadFilter, setUploadFilter] = useState('active')
  const [isImage, setIsImage] = useState(false)
  const [ocrReviewed, setOcrReviewed] = useState(false)
  const [timeline, setTimeline] = useState<Timeline>(initialTimeline)
  const [selectedImagingReport, setSelectedImagingReport] = useState('')
  const [reportDetail, setReportDetail] = useState<ReportDetail | null>(null)
  const [selectedEvidence, setSelectedEvidence] = useState<Evidence | null>(null)
  const [comparisons, setComparisons] = useState<Comparisons>(initialComparisons)
  const [selectedTrend, setSelectedTrend] = useState('')
  const [startYear, setStartYear] = useState('')
  const [endYear, setEndYear] = useState('')
  const [knowledgeQuestion, setKnowledgeQuestion] = useState('')
  const [knowledgeAnswer, setKnowledgeAnswer] = useState<AnswerResult | null>(null)
  const [answerHistory, setAnswerHistory] = useState<AnswerHistoryItem[]>([])
  const [visitQuestion, setVisitQuestion] = useState('')
  const [visitAnswer, setVisitAnswer] = useState<AnswerResult | null>(null)
  const [visitBrief, setVisitBrief] = useState<VisitBrief | null>(null)
  const [agentTaskId, setAgentTaskId] = useState(newTaskId)
  const [agentTask, setAgentTask] = useState<AgentTask | null>(null)
  const [agentTaskList, setAgentTaskList] = useState<AgentTaskSummary[]>([])
  const [agentCapabilities, setAgentCapabilities] = useState<AgentCapabilities | null>(null)
  const [agentPrompt, setAgentPrompt] = useState('')
  const [workflowCorrection, setWorkflowCorrection] = useState('')
  const [workflowConfirmed, setWorkflowConfirmed] = useState(false)
  const [workflowConsent, setWorkflowConsent] = useState(false)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [failedRefresh, setFailedRefresh] = useState<{ message: string; run: () => Promise<void> } | null>(null)
  const agentInputRevision = useRef(0)
  const [menuOpen,setMenuOpen] = useState(false)
  const [visitTab,setVisitTab] = useState<'sheet'|'ask'>('sheet')
  const returnView = useRef<View>('overview')
  useEffect(() => {
    setMenuOpen(false)
    window.scrollTo(0,0)
  }, [view])
  const errorRef = useRef<HTMLDivElement>(null)
  const profile = account?.profile_id || ''
  const currentProfile = useRef(profile)
  currentProfile.current = profile

  useEffect(() => { if (error) errorRef.current?.focus() }, [error])

  useEffect(() => {
    let active = true
    api<AuthAccount>('/api/auth/me').then(user => {
      if (active) { csrfToken = user.csrf_token; setAccount(user) }
    }).catch(() => { if (active) setAccount(null) })
      .finally(() => { if (active) setAuthReady(true) })
    const expired = () => { csrfToken = ''; setAccount(null); setAuthMode('login'); setError('登录已过期，请重新登录。') }
    window.addEventListener('healthvault-auth-expired', expired)
    return () => { active = false; window.removeEventListener('healthvault-auth-expired', expired) }
  }, [])

  const [archive,setArchive]=useState<Archive>(emptyArchive)
  const archiveUrl='/api/profiles/'+encodeURIComponent(profile)+'/archive'
  const rows=useMemo(()=>rowsFor(archive,timeline.timeline,departments),[archive,timeline])
  const currentRow=rows.find(r=>r.report?.report_id===reportDetail?.report_id && !!r.report)
  const originalUrl=reportDetail?.original_asset?'/api/profiles/'+encodeURIComponent(profile)+'/reports/'+encodeURIComponent(reportDetail.report_id)+'/original':null
  const isPdf=reportDetail?.original_asset?.media_type==='application/pdf'
  const pendingUploads=uploads.filter(u=>!u.archived_at&&u.processing_status!=='confirmed')
  async function saveEntry({id,...body}:Entry) {
    const result=await api<{version:number}>(archiveUrl+'/entries/'+id,{method:'PUT',...jsonBody(body)})
    if(currentProfile.current!==profile)return
    setArchive(a=>({...a,entries:[{...body,id,version:result.version},...a.entries.filter(e=>e.id!==id)]}))
  }
  async function saveLabel(id:string, label:Label){
    const result=await api<Label>(archiveUrl+'/reports/'+encodeURIComponent(id),{method:'PUT',...jsonBody(label)})
    if(currentProfile.current===profile)setArchive(a=>({...a,labels:{...a.labels,[id]:result}}))
  }
  async function reviseRoutine(steps:Step[]){
    const routine=await api<Routine>(archiveUrl+'/routine',{method:'PUT',...jsonBody({version:archive.routine.version,steps})})
    if(currentProfile.current===profile)setArchive(a=>({...a,routine}))
  }


  useEffect(() => {
    setDraft(null); setReportText(''); setSourceId(newSourceId()); setSourceOpen(false)
    setUploads([])
    setArchive(emptyArchive)
    setUploadFilter('active'); setSelectedEvidence(null)
    setFailedRefresh(null)
    setIsImage(false); setOcrReviewed(false); setVisitAnswer(null); setKnowledgeAnswer(null); setAnswerHistory([])
    setVisitBrief(null)
    setKnowledgeQuestion(''); setVisitQuestion(''); setExtractionConsent(false); setAnswerConsent(false); setAllowWebSearch(false)
    setAgentTaskId(newTaskId()); setAgentTask(null); setAgentTaskList([]); setAgentCapabilities(null); setAgentPrompt('')
    setWorkflowCorrection(''); setWorkflowConfirmed(false); setWorkflowConsent(false)
    setTimeline(initialTimeline); setComparisons(initialComparisons); setSelectedImagingReport(''); setReportDetail(null)
    setStartYear(''); setEndYear('')
    if (!profile) return
    let active = true
    api<Archive>(archiveUrl).then(data=>{if(active)setArchive(data)}).catch((reason:Error)=>{if(active)setError(reason.message)})
    Promise.all([
      api<Timeline>(`/api/profiles/${encodeURIComponent(profile)}/timeline`),
      api<Comparisons>(`/api/profiles/${encodeURIComponent(profile)}/comparisons`),
    ]).then(([history, trends]) => {
      if (active) { setTimeline(history); setComparisons(trends) }
    }).catch((reason: Error) => { if (active) setError(reason.message) })
    Promise.all([
      api<{ tasks: AgentTaskSummary[] }>('/api/profiles/' + encodeURIComponent(profile) + '/agent/tasks'),
      api<AgentCapabilities>('/api/profiles/' + encodeURIComponent(profile) + '/agent/capabilities'),
    ]).then(([tasks, capabilities]) => {
      if (active) { setAgentTaskList(tasks.tasks); setAgentCapabilities(capabilities) }
    }).catch((reason: Error) => { if (active) setError(reason.message) })
    api<{ answers: AnswerHistoryItem[] }>('/api/profiles/' + encodeURIComponent(profile) + '/answers/history')
      .then(result => { if (active) setAnswerHistory(result.answers) })
      .catch((reason: Error) => { if (active) setError(reason.message) })
    api<{ uploads: ReportUpload[] }>('/api/profiles/' + encodeURIComponent(profile) + '/uploads?status=all')
      .then(result => { if (active) setUploads(result.uploads) })
      .catch((reason: Error) => { if (active) setError(reason.message) })
    return () => { active = false }
  }, [profile])

  useEffect(() => {
    if (view !== 'imaging' || !profile) return
    const reportId = selectedImagingReport || [...timeline.timeline].sort((a, b) => b.report_date.localeCompare(a.report_date))[0]?.report_id
    if (!reportId) { setReportDetail(null); return }
    let active = true
    setReportDetail(null)
    api<ReportDetail>('/api/profiles/' + encodeURIComponent(profile) + '/reports/' + encodeURIComponent(reportId))
      .then(detail => { if (active) setReportDetail(detail) })
      .catch((reason: Error) => { if (active) setError(reason.message) })
    return () => { active = false }
  }, [view, profile, selectedImagingReport, timeline])

  useEffect(() => {
    if (view !== 'visit' || !profile) return
    let active = true
    setVisitBrief(null)
    api<VisitBrief>('/api/profiles/' + encodeURIComponent(profile) + '/visit-brief')
      .then(result => { if (active) setVisitBrief(result) })
      .catch((reason: Error) => { if (active) setError(reason.message) })
    return () => { active = false }
  }, [view, profile, timeline])

  const latest = useMemo(() => [...(timeline.timeline || [])].sort((a, b) => b.report_date.localeCompare(a.report_date))[0], [timeline])
  const series = useMemo(() => buildSeries(timeline), [timeline])
  const imagingGroups = useMemo(() => buildImagingGroups(timeline), [timeline])
  const activeSeries = series.find(item => item.key === selectedTrend) || series[0]
  const reportYears = [...new Set(timeline.timeline.map(item => item.report_date.slice(0, 4)))].sort()
  const activeComparison = comparisons.comparisons.find(item => item.code === activeSeries?.code && item.unit === activeSeries?.unit)
  const comparisonIssue = comparisons.issues.find(item => item.indicator_code === activeSeries?.code)
  const activeImagingReportId = selectedImagingReport || latest?.report_id || ''
  const activeImagingRecord = timeline.timeline.find(item => item.report_id === activeImagingReportId)
  const hasFreshPreview = Boolean(draft?.preview && draft.preview_sha256 && draft.report_text === reportText && draft.source_id === sourceId)
  const canConfirm = Boolean(hasFreshPreview && draft?.preview?.can_confirm && !draft.archived_at && (!isImage || ocrReviewed))
  const filteredUploads = uploads.filter(item => uploadFilter === 'archived' ? Boolean(item.archived_at) : !item.archived_at &&
    (uploadFilter === 'active' || (uploadFilter === 'failed' ? item.processing_status === 'extraction_failed' : item.processing_status !== 'extraction_failed')))
  const [discardAction, setDiscardAction] = useState<(() => void) | null>(null)
  const discardDialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    if (discardAction) discardDialog.current?.showModal()
    else discardDialog.current?.close()
  }, [discardAction])
  const hasUnsavedEdits = draft ? draft.report_text !== reportText || draft.source_id !== sourceId : reportText.length > 0
  useEffect(() => {
    if (!hasUnsavedEdits) return
    const warn = (event: BeforeUnloadEvent) => { event.preventDefault(); event.returnValue = '' }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [hasUnsavedEdits])
  function mayDiscardEdits(retry: () => void, approved: boolean) {
    if (!hasUnsavedEdits || approved) return true
    setDiscardAction(() => retry)
    return false
  }

  async function refreshHistory() {
    const [history, trends] = await Promise.all([
      api<Timeline>(`/api/profiles/${encodeURIComponent(profile)}/timeline`),
      api<Comparisons>(`/api/profiles/${encodeURIComponent(profile)}/comparisons`),
    ])
    setTimeline(history); setComparisons(trends); setVisitAnswer(null)
    setStartYear(''); setEndYear('')
  }

  async function compareYears(reset = false) {
    setBusy(true); setError('')
    try {
      const query = reset ? '' : `?start_year=${startYear}&end_year=${endYear}`
      const result = await api<Comparisons>(`/api/profiles/${encodeURIComponent(profile)}/comparisons${query}`)
      setComparisons(result)
      if (reset) { setStartYear(''); setEndYear('') }
    } catch (reason) { setError(reason instanceof Error ? reason.message : '暂时无法比较，请重试。') }
    finally { setBusy(false) }
  }

  async function refreshUploads() {
    const result = await api<{ uploads: ReportUpload[] }>('/api/profiles/' + encodeURIComponent(profile) + '/uploads?status=all')
    if (profile === currentProfile.current) setUploads(result.uploads)
  }

  async function refreshAfterSuccess(run: () => Promise<void>, failureMessage = '已保存，列表更新失败。') {
    try { await run(); setFailedRefresh(null) }
    catch { setFailedRefresh({ message: failureMessage, run }) }
  }

  async function retryRefresh() {
    if (!failedRefresh) return
    setBusy(true)
    try { await failedRefresh.run(); setFailedRefresh(null); setMessage('列表已更新。') }
    catch { /* Keep the saved result and the refresh-only action. */ }
    finally { setBusy(false) }
  }

  async function refreshAnswers() {
    const saved = await api<{ answers: AnswerHistoryItem[] }>('/api/profiles/' + encodeURIComponent(profile) + '/answers/history')
    setAnswerHistory(saved.answers)
  }

  async function refreshAgentTasks() {
    const tasks = await api<{ tasks: AgentTaskSummary[] }>('/api/profiles/' + encodeURIComponent(profile) + '/agent/tasks')
    setAgentTaskList(tasks.tasks)
  }

  function openReport(reportId: string, evidence?: Evidence) {
    if (view !== 'imaging') returnView.current = view
    if (reportDetail?.report_id !== reportId) setReportDetail(null)
    setSelectedImagingReport(reportId); setSelectedEvidence(evidence || null); setView('imaging')
  }

  async function organizeUpload(item: ReportUpload, discardApproved = false) {
    if (draft?.token === item.token && !mayDiscardEdits(() => void organizeUpload(item, true), discardApproved)) return
    setBusy(true); setError(''); setMessage('')
    try {
      const result = await api<Draft>('/api/drafts/' + encodeURIComponent(item.token) + (item.archived_at ? '/restore' : '/archive'), { method: 'POST' })
      if (draft?.token === item.token) {
        if (result.archived_at) { setExtractionConsent(false); setDraft(null); setReportText(''); setSourceId(newSourceId()); setSourceOpen(false); setIsImage(false); setOcrReviewed(false) }
        else setDraft(result)
      }
      setMessage(result.archived_at ? '草稿已归档，原件和文字仍保留，可随时恢复。' : '草稿已恢复，可以继续核对。')
      await refreshAfterSuccess(refreshUploads)
    } catch (reason) { setError((reason as Error).message) }
    finally { setBusy(false) }
  }

  async function openUpload(token: string, discardApproved = false) {
    if (!mayDiscardEdits(() => void openUpload(token, true), discardApproved)) return
    setBusy(true); setError(''); setMessage('')
    try {
      const result = await api<Draft>('/api/drafts/' + encodeURIComponent(token) + '?profile_id=' + encodeURIComponent(profile))
      if(currentProfile.current!==profile)return
      setDraft({...result,preview:result.review_preview||result.preview}); setSourceId(result.source_id || ''); setReportText(result.report_text)
      setIsImage(result.input_kind === 'image' || result.input_kind === 'pdf'); setOcrReviewed(Boolean(result.ocr_reviewed))
      setExtractionConsent(false); setSourceOpen(true); setView('reports')
      window.scrollTo(0,0)
    } catch (reason) { setError((reason as Error).message) }
    finally { setBusy(false) }
  }

  async function saveOriginal() {
    if (!reportText.trim() || !sourceId.trim()) return
    setBusy(true); setError(''); setMessage('')
    try {
      const result = draft && draft.source_id === sourceId
        ? await api<Draft>('/api/drafts/' + encodeURIComponent(draft.token), { method: 'PUT', ...jsonBody({ profile_id: profile, report_text: reportText, reviewed: ocrReviewed, model_consent: false }) })
        : await api<Draft>('/api/drafts/text', { method: 'POST', ...jsonBody({ profile_id: profile, source_id: sourceId, report_text: reportText, auto_extract: false }) })
      if(currentProfile.current!==profile)return
      if(isImage&&!result.preview){
        setDraft(result)
        const refreshed=await api<Draft>('/api/drafts/'+encodeURIComponent(result.token)+'?profile_id='+encodeURIComponent(profile))
        if(currentProfile.current!==profile)return
        setDraft({...refreshed,preview:refreshed.review_preview||refreshed.preview})
      }else setDraft(result)
      setMessage('草稿已保存')
      await refreshAfterSuccess(refreshUploads)
    } catch (reason) { setError((reason as Error).message) }
    finally { setBusy(false) }
  }

  async function askKnowledge() {
    if (knowledgeQuestion.trim().length < 3) { setError('请输入至少 3 个字的问题。'); return }
    if (!answerConsent) { setError('请先确认本次提问会发送到模型服务。'); return }
    setBusy(true); setError(''); setKnowledgeAnswer(null)
    try {
      setKnowledgeAnswer(await api<AnswerResult>('/api/answers/knowledge', { method: 'POST', ...jsonBody({ question: knowledgeQuestion.trim(), context_question: knowledgeAnswer?.resolved_question || knowledgeAnswer?.question || '', allow_query_rewrite: true, model_consent: answerConsent, allow_web_search: allowWebSearch }) }))
      await refreshAfterSuccess(refreshAnswers, '回答已显示，历史列表更新失败。')
    } catch (reason) { setError((reason as Error).message) }
    finally { setBusy(false) }
  }

  async function askVisit() {
    if (visitQuestion.trim().length < 3) { setError('请输入至少 3 个字的问题。'); return }
    if (!answerConsent) { setError('请先确认本次提问和必要记录证据会发送到模型服务。'); return }
    setBusy(true); setError(''); setVisitAnswer(null)
    try {
      setVisitAnswer(await api<AnswerResult>(`/api/profiles/${encodeURIComponent(profile)}/answers/visit`, { method: 'POST', ...jsonBody({ question: visitQuestion.trim(), context_question: visitAnswer?.resolved_question || visitAnswer?.question || '', model_consent: answerConsent }) }))
      await refreshAfterSuccess(refreshAnswers, '回答已显示，历史列表更新失败。')
    } catch (reason) { setError((reason as Error).message) }
    finally { setBusy(false) }
  }

  async function loadAgentTask(taskId: string) {
    if (!taskId.trim()) return
    setBusy(true); setError('')
    try {
      const task = await api<AgentTask>('/api/profiles/' + encodeURIComponent(profile) + '/agent/tasks/' + encodeURIComponent(taskId.trim()))
      setAgentTaskId(task.task_id); setAgentTask(task)
      setWorkflowCorrection(''); setWorkflowConfirmed(false); setWorkflowConsent(false)
    } catch (reason) { setError((reason as Error).message) }
    finally { setBusy(false) }
  }

  function prepareVisitQuestion(question:string) {
    if (busy) return
    if (agentPrompt.trim() && !window.confirm('健康助手中有未发送的问题，要替换为复诊问题吗？')) return
    agentInputRevision.current++
    setAgentTaskId(newTaskId()); setAgentTask(null); setAgentPrompt(question)
    setAnswerConsent(false); setAllowWebSearch(false)
    setWorkflowCorrection(''); setWorkflowConfirmed(false); setWorkflowConsent(false)
    setError(''); setMessage('已填入复诊问题。请核对后再发送。'); setView('agent')
  }

  async function sendAgentMessage() {
    if (agentPrompt.trim().length < 3) return
    if (!answerConsent) { setError('请先确认本次对话会发送到模型服务。'); return }
    const submittedPrompt = agentPrompt
    const submittedRevision = agentInputRevision.current
    setBusy(true); setError('')
    try {
      const url = '/api/profiles/' + encodeURIComponent(profile) + '/agent/tasks/' + encodeURIComponent(agentTaskId) + '/messages'
      const task = await api<AgentTask>(url, {
        method: 'POST', ...jsonBody({ prompt: submittedPrompt.trim(), expected_version: agentTask?.version || 0, model_consent: answerConsent, allow_web_search: allowWebSearch }),
      })
      setAgentTask(task)
      if (agentInputRevision.current === submittedRevision) setAgentPrompt(current => current === submittedPrompt ? '' : current)
      await refreshAfterSuccess(refreshAgentTasks, '对话已保存，历史列表更新失败。')
    } catch (reason) { setError((reason as Error).message) }
    finally { setBusy(false) }
  }

  async function compactAgentTask() {
    if (!agentTask) return
    if (!answerConsent) { setError('整理上下文会使用模型服务，请先确认。'); return }
    setBusy(true); setError('')
    try {
      const url = '/api/profiles/' + encodeURIComponent(profile) + '/agent/tasks/' + encodeURIComponent(agentTask.task_id) + '/compact'
      const task = await api<AgentTask>(url, {
        method: 'POST', ...jsonBody({ expected_version: agentTask.version, model_consent: answerConsent }),
      })
      setAgentTask(task); setMessage('已整理较长的对话，可以继续提问。')
    } catch (reason) { setError((reason as Error).message) }
    finally { setBusy(false) }
  }

  async function submitWorkflowCorrection() {
    if (!agentTask || !workflowConfirmed || !workflowConsent) return
    setBusy(true); setError(''); setMessage('')
    try {
      const result = await api<{ status: string; reason?: string; candidate?: { status: string } }>('/api/profiles/' + encodeURIComponent(profile) + '/agent/tasks/' + encodeURIComponent(agentTask.task_id) + '/workflow-feedback', {
        method: 'POST', ...jsonBody({ correction: workflowCorrection.trim(), confirmed: workflowConfirmed, model_consent: workflowConsent }),
      })
      setMessage(result.status === 'candidate_created' ? result.candidate?.status === 'published' ? '个人工作流已通过检查，只对你生效。' : '纠正已保存，可在我的工作流查看验证状态。' : result.reason || '纠正未达到候选门槛。')
      setWorkflowCorrection(''); setWorkflowConfirmed(false); setWorkflowConsent(false)
    } catch (reason) { setError((reason as Error).message) }
    finally { setBusy(false) }
  }

  const applyCells:Apply=async (value,fields,previous)=>{
    if(!draft||busy)throw Error('请重新打开草稿。')
    const preview=await api<Preview>('/api/drafts/'+encodeURIComponent(draft.token)+'/local-preview',{
      method:'POST', ...jsonBody({profile_id:profile,report_text:value,reviewed:false})})
    if(currentProfile.current!==profile)return
    const match=preview.indicators?.find(i=>(i.editor?.abbr===fields.name.trim().toUpperCase()||i.display_name===fields.name.trim()||
      (previous?.code===i.code&&fields.name.trim()===previous.display_name))&&i.value===Number(fields.value)&&(!previous?.editor||i.editor?.start===previous.editor.start))
    if(!match||fields.range.trim()&&match.flag==='unknown')
      throw Error('无法确认这一行。请核实项目、单位和完整范围，或在原文中保留待核对内容。')
    setReportText(value);setOcrReviewed(false)
    setDraft({...draft,preview,preview_sha256:undefined,lab_suggestions:draft.lab_suggestions?.filter(h=>h.source!==previous?.code)})
  }

  async function previewReport() {
    if (!profile || !reportText.trim() || !sourceId.trim()) { setError('请填写报告文本和来源 ID。'); setSourceOpen(true); return }
    if (isImage && !ocrReviewed) { setError('请先核对 OCR 文字并勾选“已核对”。'); setSourceOpen(true); return }
    const needsModel = !(reportText.includes('result|') && reportText.includes('report_id:'))
    setBusy(true); setError(''); setMessage('')
    try {
      const result = draft && draft.source_id === sourceId
        ? await api<Draft>(`/api/drafts/${encodeURIComponent(draft.token)}`, { method: 'PUT', ...jsonBody({ profile_id: profile, report_text: reportText, reviewed: ocrReviewed, model_consent: extractionConsent }) })
        : await api<Draft>('/api/drafts/text', { method: 'POST', ...jsonBody({ profile_id: profile, source_id: sourceId, report_text: reportText, auto_extract: needsModel && extractionConsent, model_consent: extractionConsent }) })
      setDraft(result); setSourceId(result.source_id || sourceId); setReportText(result.report_text || reportText)
      setSourceOpen(true)
      setMessage(result.processing_error?'原件已保存，提取未完成。':'')
      window.scrollTo(0,0)
      await refreshAfterSuccess(refreshUploads)
    } catch (reason) { setError((reason as Error).message) }
    finally { setBusy(false) }
  }

  async function confirmReport(remember=false) {
    if (!draft || !canConfirm) return
    setBusy(true); setError(''); setMessage('')
    try {
      const result = await api<{ status: string; confirmed?: boolean; learned_count?:number;learning_failed?:boolean }>(`/api/drafts/${encodeURIComponent(draft.token)}/confirm`, {
        method: 'POST', ...jsonBody({ profile_id: profile, report_text: reportText, preview_sha256: draft.preview_sha256, acknowledged: true, remember_layout:remember }),
      })
      if (result.status !== 'confirmed' && !result.confirmed) throw new Error(`确认未完成：${result.status}`)
      setMessage('报告已入档。'+(result.learning_failed?'未能保存核对经验。':result.learned_count?'记住了 '+result.learned_count+' 条同版式修正。':remember?'本次没有可复用的修正。':'打开原件可指定科室。'))
      setDraft(null); setReportText(''); setSourceId(newSourceId()); setSourceOpen(false)
      setOcrReviewed(false); setIsImage(false); setExtractionConsent(false)
      setView(uploads.some(item => !item.archived_at && item.token !== draft.token && item.processing_status !== 'confirmed') ? 'reports' : 'overview')
      await refreshAfterSuccess(async () => { await Promise.all([refreshHistory(), refreshUploads()]) })
    } catch (reason) { setError((reason as Error).message) }
    finally { setBusy(false) }
  }

  function startNew(discardApproved = false) {
    if (!mayDiscardEdits(() => startNew(true), discardApproved)) return
    setDraft(null); setReportText(''); setSourceId(newSourceId()); setSourceOpen(false)
    setExtractionConsent(false); setIsImage(false); setOcrReviewed(false); setError(''); setMessage(''); setView('reports')
  }

  async function submitAuth() {
    setBusy(true); setError('')
    try {
      const user = await api<AuthAccount>('/api/auth/' + authMode, {
        method: 'POST', ...jsonBody({ username: authUsername.trim(), password: authPassword }),
      })
      csrfToken = user.csrf_token
      setAccount(user); setAuthPassword(''); setMessage('')
    } catch (reason) { setError((reason as Error).message) }
    finally { setBusy(false) }
  }

  async function logout(discardApproved = false) {
    if (!mayDiscardEdits(() => void logout(true), discardApproved)) return
    setBusy(true); setError('')
    try {
      await api<{ logged_out: boolean }>('/api/auth/logout', { method: 'POST' })
      csrfToken = ''; setAccount(null); setAuthMode('login'); setAuthUsername(''); setAuthPassword('')
      setExtractionConsent(false); setAnswerConsent(false); setView('overview')
    } catch (reason) { setError((reason as Error).message) }
    finally { setBusy(false) }
  }

  if (!authReady) return <div className="auth-shell"><div className="auth-card">正在加载 HealthVault…</div></div>
  if (!account) return <div className="hx-login"><div><Wordmark/><section className="auth-card">
    <h2>{authMode==='login'?'登录 HealthVault':'创建个人档案'}</h2>
    {error && <div className="notice error" role="alert" tabIndex={-1} ref={errorRef}>{error}</div>}
    <form onSubmit={event => { event.preventDefault(); void submitAuth() }}>
      <label className="field-label">用户名<input placeholder="3 至 40 个字符" autoComplete="username" value={authUsername} onChange={event => setAuthUsername(event.target.value)} minLength={3} maxLength={40} required/></label>
      <label className="field-label">密码<input type="password" placeholder={authMode === 'login' ? '请输入密码' : '至少 12 个字符'} autoComplete={authMode === 'register' ? 'new-password' : 'current-password'} value={authPassword} onChange={event => setAuthPassword(event.target.value)} minLength={authMode === 'register' ? 12 : 1} maxLength={128} required/></label>
      <button type="submit" className="primary-button" disabled={busy}>{busy ? '请稍候…' : authMode === 'login' ? '登录' : '创建账户'}</button>
    </form>
    <button type="button" className="text-button auth-switch" disabled={busy} onClick={() => { setAuthMode(authMode === 'login' ? 'register' : 'login'); setError('') }}>{authMode === 'login' ? '没有账户？创建账户' : '已有账户？登录'}</button>
    <p className="auth-note">档案保存在本机。模型辅助功能需单独同意。</p>
  </section></div></div>

  const pageTitle = { annual:'年度复盘', overview: '我的档案', reports: '添加报告', trends: '指标趋势', imaging: '报告原件', knowledge: '健康知识', visit: '复诊准备', agent: '健康助手', skills: '助手学习设置', calendar: '健康日历' }[view]
  const technicalError = /(?:Error|Exception|Traceback|HTTP|status_code|invalid_|failed_|协议|结构无法核验|Agent 调用)/i.test(error)

  return <div className="app-shell">
    <datalist id="hv-departments">{specialties.map(d=><option key={d} value={d}/>)}</datalist>
    <dialog ref={discardDialog} className="unsaved-dialog" aria-labelledby="unsaved-title" aria-describedby="unsaved-description" onCancel={() => setDiscardAction(null)}>
      <h2 id="unsaved-title">报告编辑尚未保存</h2>
      <p id="unsaved-description">继续会放弃尚未保存的编辑。你也可以继续编辑，先保存原文。</p>
      <div className="review-actions">
        <button type="button" autoFocus className="subtle-button" onClick={() => setDiscardAction(null)}>继续编辑</button>
        <button type="button" className="primary-button" onClick={() => { const pending = discardAction; setDiscardAction(null); pending?.() }}>放弃编辑并继续</button>
      </div>
    </dialog>
    <aside className="sidebar">
      <a className="brand" href="#overview" onClick={event => { event.preventDefault(); setView('overview') }} aria-label="HealthVault 首页">
        <Wordmark/>
      </a>
      <button className="hv-menu" type="button" aria-controls="hv-nav" aria-expanded={menuOpen} onClick={()=>setMenuOpen(!menuOpen)}>{menuOpen?'收起导航':'菜单'} <Icon name={menuOpen?'check':'plus'} size={18}/></button>
      <nav id="hv-nav" aria-label="主导航" className={'nav-list'+(menuOpen?' hv-open':'')} onClick={()=>setMenuOpen(false)}>
        {([
          ['overview','home','我的档案'],['reports','upload','添加报告'],['visit','visit','复诊准备'],
          ['annual','book','年度复盘'],['trends','trend','指标趋势'],['calendar','calendar','健康日历'],['agent','spark','健康助手'],['knowledge','book','健康知识'],
        ] as const).map(([id, icon, label]) => <button key={id} type="button" aria-current={view === id ? 'page' : undefined} className={view === id ? 'nav-item active' : 'nav-item'} onClick={() => setView(id)}><Icon name={icon}/>{label}</button>)}
        <button type="button" aria-current={view === 'skills' ? 'page' : undefined} className={view === 'skills' ? 'nav-item active' : 'nav-item'} onClick={() => setView('skills')}><Icon name="check"/>学习设置</button>
      </nav>
    </aside>

    <main className="main-content">
      <header className="topbar">
        <h1>{pageTitle}</h1>
        <div className="account-control"><strong>{account.username}</strong><button type="button" disabled={busy} onClick={() => void logout()}>退出</button></div>
      </header>
      {error && <div className="notice error" role="alert" tabIndex={-1} ref={errorRef}><Icon name="alert" size={18}/><div>{technicalError ? <><strong>这次处理未能完成</strong><p>请稍后重试。你输入的内容仍保留在页面中。</p><details><summary>查看错误详情</summary><p>{error}</p></details></> : error}</div><button type="button" onClick={() => setError('')} aria-label="关闭错误">×</button></div>}
      {busy && <div className="operation-progress" role="status"><span className="progress-dot"/>正在处理，请保留当前页面。完成后会显示结果。</div>}
      {message && <div className="notice success" role="status"><Icon name="check" size={18}/>{message}<button type="button" onClick={() => setMessage('')} aria-label="关闭提示">×</button></div>}
      {failedRefresh && <div className="notice refresh-warning" role="status"><Icon name="alert" size={18}/>{failedRefresh.message}<button type="button" className="subtle-button" disabled={busy} onClick={() => void retryRefresh()}>刷新列表</button></div>}
      {view === 'skills' && <><LabLearning key={profile} request={api}/><PersonalSkillPanel request={api}/>{account.is_admin && <details className="admin-settings"><summary>管理共享经验与知识来源</summary><SharedExperiencePanel request={api}/><SkillReviewPanel request={api}/><KnowledgeReviewPanel request={api}/></details>}</>}
      {(view==='annual'||view==='imaging'&&returnView.current==='annual')&&<div hidden={view!=='annual'}>
        <Annual key={profile} rows={rows} open={openReport} add={()=>startNew()} ask={q=>prepareVisitQuestion([q,...archive.routine.steps.map(step=>stepNames[step])].join('\n'))}/>
      </div>}
      {(view==='calendar'||view==='imaging'&&returnView.current==='calendar')&&<div hidden={view!=='calendar'}>
        <CalendarPanel rows={rows} key={profile} profile={profile} request={api} onOpenReport={id => openReport(id)}/>
      </div>}
      {view==='reports'&&!draft&&!sourceOpen && uploads.length > 0 && <details className="hv-drafts"><summary>草稿与归档（{uploads.length}）</summary><section className="panel pending-uploads"><div className="panel-heading"><div><h2>草稿</h2></div><label className="upload-filter">显示<select value={uploadFilter} onChange={event => setUploadFilter(event.target.value)}><option value="active">全部待处理</option><option value="pending">待核对</option><option value="failed">处理失败</option><option value="archived">已归档</option></select></label></div><div className="pending-upload-list">{filteredUploads.map(item => <div className="upload-row" key={item.token}><button type="button" className="agent-task-choice" disabled={busy} onClick={() => void openUpload(item.token)}><strong>{item.image_filename || item.source_id}</strong><small>{item.archived_at ? '已归档' : item.processing_status === 'extraction_failed' ? '处理失败 · 原件已保存' : '待核对'} · {new Date(item.updated_at).toLocaleString('zh-CN')}{item.duplicate_of ? ' · 文件或文字已上传过' : ''}</small></button><button type="button" className="subtle-button" disabled={busy} onClick={() => void organizeUpload(item)}>{item.archived_at ? '恢复草稿' : '归档草稿'}</button></div>)}</div>{!filteredUploads.length && <p className="muted-empty">这个分类下没有草稿。</p>}</section></details>}

      {(view==='overview'||(view==='imaging'&&returnView.current==='overview'))&&<div hidden={view!=='overview'}>
        <Records key={profile} rows={rows} add={()=>startNew()} pending={pendingUploads} resume={openUpload} save={saveEntry} open={openReport}/>
      </div>}
      {view==='reports'&&<section className="hx-paper hx-intake">
        {!sourceOpen&&!draft?<><ImportQueue key={profile} profile={profile} request={api} uploads={uploads} onOpen={openUpload} onChanged={refreshUploads} busy={busy}/>
          <button type="button" className="subtle-button" onClick={()=>setSourceOpen(true)}>粘贴报告文字</button>
        </>:<CheckReport apply={applyCells} key={draft?.source_id||'new'} draft={draft} text={reportText}
          edit={value=>{setReportText(value);setOcrReviewed(false)}} reviewed={ocrReviewed} mark={setOcrReviewed}
          model={extractionConsent} consent={setExtractionConsent} save={saveOriginal} recheck={previewReport}
          confirm={confirmReport} ready={canConfirm} busy={busy} leave={()=>startNew()}/>}
      </section>}

      {view === 'trends' && <section className="panel trends-panel"><div className="panel-heading"><div><span className="eyebrow">历次检查变化</span><h2>按时间比较指标</h2><p>选择一个指标，查看所有已确认的同单位记录；不自动换算单位。</p></div></div>
        {reportYears.length > 1 && <form className="year-comparison-controls" onSubmit={event => { event.preventDefault(); void compareYears() }}>
          <label htmlFor="comparison-start-year">起始年份<select id="comparison-start-year" value={startYear} onChange={event => setStartYear(event.target.value)} disabled={busy} required><option value="">请选择</option>{reportYears.map(year => <option key={year} value={year}>{year} 年</option>)}</select></label>
          <label htmlFor="comparison-end-year">结束年份<select id="comparison-end-year" value={endYear} onChange={event => setEndYear(event.target.value)} disabled={busy} required><option value="">请选择</option>{reportYears.map(year => <option key={year} value={year} disabled={Boolean(startYear && year <= startYear)}>{year} 年</option>)}</select></label>
          <button type="submit" className="primary-button" disabled={busy || !startYear || !endYear || startYear >= endYear}>比较这两年</button>
          {comparisons.year_selection && <button type="button" className="text-button" disabled={busy} onClick={() => void compareYears(true)}>恢复全部年份</button>}
          <p className="review-hint">每年取最后一次已确认结果；所选年份缺少该指标时会明确提示。{startYear && endYear && startYear >= endYear ? '请选择晚于起始年份的结束年份。' : ''}</p>
        </form>}
        {activeSeries ? <div className="trend-workspace"><div className="trend-selector" aria-label="选择指标">{series.map(item => <button type="button" key={item.key} className={activeSeries.key === item.key ? 'trend-choice active' : 'trend-choice'} aria-pressed={activeSeries.key === item.key} onClick={() => setSelectedTrend(item.key)}><span>{item.name}</span><small>{item.unit} · {item.points.length} 次记录</small></button>)}</div><TrendChart series={activeSeries} comparison={activeComparison} yearSelection={comparisons.year_selection} issue={comparisonIssue} onOpenReport={openReport}/></div> : <EmptyState title="还没有可比较的指标" detail="同一指标至少需要两次同单位的已确认记录。" action={() => startNew()}/>}
      </section>}

      {view === 'trends' && <section className="panel imaging-history"><div className="panel-heading"><div><span className="eyebrow">影像记录</span><h2>历年影像所见</h2><p>同部位的记录可能属于不同病灶。</p></div></div>
        {imagingGroups.length ? imagingGroups.map(group => <div className="imaging-group" key={group.key}><h3>{group.label}</h3><div className="imaging-history-list">{group.rows.map((row, index) => <div className="imaging-history-row" key={row.reportId + '-' + row.finding.finding_id + '-' + index}><time dateTime={row.date}>{row.date}</time><div><strong>{row.finding.state}　{row.finding.original_dimensions} {row.finding.original_unit}</strong><small>{row.finding.shape} · {row.reportId}</small><details className="evidence"><summary>查看报告原文</summary><code>{row.finding.evidence?.quote || '无原文摘录'}</code></details></div></div>)}</div></div>) : <p className="muted-empty">暂无影像记录。</p>}
      </section>}
      {view === 'imaging' && <><button type="button" className="text-button hv-return" onClick={()=>setView(returnView.current)}>← 返回{({annual:'年度复盘',visit:'复诊准备',agent:'健康助手',knowledge:'健康知识',trends:'指标趋势',calendar:'健康日历'} as Partial<Record<View,string>>)[returnView.current] || '我的档案'}</button><div className="hx-library">
        <section className="hx-paper hx-detail">{reportDetail?<div key={reportDetail.report_id}>
          <div className="hv-between"><h2>{reportDetail.report_date}　{reportDetail.facility!=='未注明机构'?reportDetail.facility:''}</h2>
            {currentRow&&<Classify row={currentRow} save={label=>saveLabel(reportDetail.report_id,label)}/>}
          </div>
          {selectedEvidence&&<div className="hx-warning"><b>引用的原文</b><p>{selectedEvidence.quote}</p><EvidenceLocation evidence={selectedEvidence} imageUrl={originalUrl} pdf={isPdf}/></div>}
          <div className="hx-split">
            <aside>
              <SourceFile url={originalUrl} pdf={isPdf} text={reportDetail.original_text||reportDetail.report_text}/>
              {originalUrl&&reportDetail.original_text&&<details><summary>最初识别的文字</summary><pre>{reportDetail.original_text}</pre></details>}
              {(originalUrl||reportDetail.original_text&&reportDetail.original_text!==reportDetail.report_text)&&<details><summary>核对后的文字</summary><pre>{reportDetail.report_text}</pre></details>}
            </aside>
            <div className="hx-results">
              <ReportNotes text={reportDetail.report_text} items={activeImagingRecord?.clinical_items}/>
              <ImageResults items={activeImagingRecord?.imaging_findings} url={originalUrl} pdf={isPdf}/>
              {!!activeImagingRecord?.indicators.length&&<ResultTable items={activeImagingRecord.indicators} pdf={isPdf} url={originalUrl}/>}
            </div>
          </div>
        </div>:<p>正在读取原件…</p>}</section>
      </div></>}
      {view === 'agent' && <div className="agent-layout">
        <section className="panel agent-sidebar"><div className="panel-heading"><div><span className="eyebrow">随时继续提问</span><h2>对话记录</h2></div></div>
          <button type="button" className="primary-button new-conversation" disabled={busy} onClick={() => { setAgentTaskId(newTaskId()); setAgentTask(null); setAgentPrompt('') }}><Icon name="plus" size={18}/>新对话</button>
          <div className="section-heading"><h3>最近对话</h3><span>{agentTaskList.length} 段</span></div>
          <div className="agent-task-list">{agentTaskList.map(item => <button type="button" key={item.task_id} className={agentTaskId === item.task_id ? 'agent-task-choice active' : 'agent-task-choice'} disabled={busy} onClick={() => void loadAgentTask(item.task_id)}><strong>{item.title}</strong><small>{item.updated_at.slice(0, 16).replace('T', ' ')} · {item.message_count} 条消息{item.fold_count ? ' · 已整理上下文' : ''}</small></button>)}</div>
          <details className="agent-technical"><summary>对话如何保存</summary><p>对话、摘要与任务进度保存在本机，并按当前档案隔离。医疗数据在回答时从已确认报告读取。</p><p>模型：{agentCapabilities?.status === 'ready' ? '已配置' : '待配置'} · 工具在网页服务内运行</p></details>
        </section>
        <section className="panel agent-conversation"><div className="panel-heading"><div><span className="eyebrow">根据记录，为你整理</span><h2>{agentTask?.title || '新对话'}</h2><p>继续问体检变化、影像记录或下次就诊准备。</p></div>{agentTask && <button type="button" className="subtle-button" disabled={busy || agentTask.dialogue.length < 4} onClick={() => void compactAgentTask()}>整理上下文</button>}</div>
          <div className="agent-session-meta"><span>{agentTask?.version ? '已保存，可随时继续' : '发送第一条消息后保存'}</span>{Boolean(agentTask?.fold_count) && <span>长对话已整理 {agentTask?.fold_count} 次</span>}</div>
          <div className="agent-messages" aria-live="polite">{agentTask?.dialogue.length ? agentTask.dialogue.map((item, index) => <div className={item.role === 'user' ? 'agent-message user' : 'agent-message assistant'} key={index}><strong>{item.role === 'user' ? '你' : '健康助手'}</strong>{item.role === 'user' ? <p>{item.text}</p> : <AnswerBody text={item.text} sources={item.sources} onOpenReport={openReport}/>}</div>) : <EmptyState title="有什么想了解的？" detail={timeline.report_count ? '可以问历次检查的变化，或整理就诊时想问医生的问题。' : '你可以先了解通用健康知识。询问个人检查结果前，请添加并确认报告。'}/>}</div>
          <label className="review-check model-consent"><input type="checkbox" checked={answerConsent} onChange={event => setAnswerConsent(event.target.checked)}/>同意发送问题、相关对话和所需档案摘录给模型，用于回答、摘要和流程学习。</label>
          <label className="review-check model-consent"><input type="checkbox" checked={allowWebSearch} onChange={event => setAllowWebSearch(event.target.checked)}/>允许联网查询官方网页（仅查通用主题）</label>
          <form onSubmit={event => { event.preventDefault(); void sendAgentMessage() }}><label className="question-label" htmlFor="agent-prompt">输入你的问题</label><textarea id="agent-prompt" value={agentPrompt} onChange={event => { agentInputRevision.current += 1; setAgentPrompt(event.target.value) }} maxLength={2000} rows={4} placeholder="例如：继续上次的分析，结节尺寸有哪些变化？复诊时该问什么？"/><div className="question-actions"><small>{agentPrompt.length}/2000</small><button type="submit" className="primary-button" disabled={busy || agentPrompt.trim().length < 3 || !agentTaskId.trim()}><Icon name="spark" size={18}/>{busy ? '处理中…' : '发送'}</button></div></form>
          <p className="qa-privacy">查看历史不调用模型。发送消息或整理摘要时才会提交内容。</p>
          {agentTask && <details className="workflow-feedback"><summary>告诉助手怎样做更合适</summary><p>可提交工具选择、执行顺序或停止条件的纠正。请只描述通用流程，不填写报告内容、个人偏好或医疗结论。</p><label className="field-label">这次应该怎样处理<textarea value={workflowCorrection} onChange={event => setWorkflowCorrection(event.target.value)} rows={3} maxLength={500}/></label><label className="review-check"><input type="checkbox" checked={workflowConfirmed} onChange={event => setWorkflowConfirmed(event.target.checked)}/>我确认这项纠正适用于相同条件下的通用工作流程。</label><label className="review-check"><input type="checkbox" checked={workflowConsent} onChange={event => setWorkflowConsent(event.target.checked)}/>我同意将这次应该怎样处理和脱敏工具轨迹发送至模型服务，用于生成和验证我的个人工作流候选。</label><button type="button" className="subtle-button" disabled={busy || workflowCorrection.trim().length < 3 || !workflowConfirmed || !workflowConsent} onClick={() => void submitWorkflowCorrection()}>提交反馈</button></details>}
        </section>
      </div>}
      {view === 'knowledge' && <QuestionPage kind="knowledge" question={knowledgeQuestion} setQuestion={setKnowledgeQuestion} onSubmit={askKnowledge} answer={knowledgeAnswer} history={answerHistory.filter(item => item.mode === 'knowledge')} onSelectHistory={setKnowledgeAnswer} busy={busy} modelConsent={answerConsent} setModelConsent={setAnswerConsent} allowWebSearch={allowWebSearch} setAllowWebSearch={setAllowWebSearch} onOpenReport={openReport}/>}
      {view==='visit' && <div className="hv-tabs" role="group" aria-label="复诊工具">
        <button aria-pressed={visitTab==='sheet'} onClick={()=>setVisitTab('sheet')}>跨报告清单</button>
        <button aria-pressed={visitTab==='ask'} onClick={()=>setVisitTab('ask')}>就诊问答与摘要</button>
      </div>}
      {(view==='visit' || (view==='imaging' && returnView.current==='visit')) && visitTab==='sheet' &&
        <div hidden={view!=='visit'}><PersonalVisit key={profile} request={api} profile={profile} rows={rows} routine={archive.routine} updateRoutine={reviseRoutine}
          open={openReport} add={() => startNew()} ask={prepareVisitQuestion} calendar={()=>setView('calendar')}/></div>}
      {view === 'visit' && visitTab === 'ask' && <QuestionPage kind="visit" question={visitQuestion} setQuestion={setVisitQuestion} onSubmit={askVisit} answer={visitAnswer} history={answerHistory.filter(item => item.mode === 'visit')} onSelectHistory={setVisitAnswer} busy={busy} reportCount={timeline.report_count} modelConsent={answerConsent} setModelConsent={setAnswerConsent} onOpenReport={openReport} brief={visitBrief}/>}
    </main>
  </div>
}

function TrendChart({ series, comparison, yearSelection, issue, onOpenReport }: { series: TrendSeries; comparison?: Comparison; yearSelection?: Comparisons['year_selection']; issue?: Issue; onOpenReport: (reportId: string, evidence?: Evidence) => void }) {
  const points = series.points.slice(-200)
  const values = points.map(item => item.value)
  const low = Math.min(...values); const high = Math.max(...values)
  const padding = Math.max((high - low) * 0.15, Math.abs(high) * 0.02, 0.1)
  const yMin = low - padding; const yMax = high + padding
  const firstDate = Date.parse(points[0].date)
  const elapsed = Math.max(Date.parse(points.at(-1)!.date) - firstDate, 1)
  const position = (index: number) => (Date.parse(points[index].date) - firstDate) / elapsed
  const x = (index: number) => 62 + position(index) * 654
  const y = (value: number) => 222 - ((value - yMin) / (yMax - yMin)) * 188
  const line = points.map((item, index) => `${x(index)},${y(item.value)}`).join(' ')
  const changeUnit = series.unit === '%' ? '个百分点' : series.unit
  const signed = (value: number) => `${value > 0 ? '+' : ''}${Number(value.toFixed(3))}`
  const trendLabels: Record<string, string> = { increased: '逐年升高', decreased: '逐年降低', unchanged: '持平', fluctuating: '有升有降，呈波动', insufficient_data: '不足两年，暂不能判断长期趋势' }
  return <div className="chart-panel"><div className="chart-heading"><div><span className="eyebrow">历次检查</span><h3>{series.name}</h3><p>{series.unit} · {series.points.length} 次记录</p></div></div>
    <section className="comparison-summary" aria-live="polite">
      <h4>{yearSelection ? `${yearSelection.start_year} 年与 ${yearSelection.end_year} 年比较` : '最早与最新记录比较'}</h4>
      {comparison ? <>
        <div className="comparison-values">{[comparison.earliest, comparison.latest].map((point, index) => <button type="button" className="comparison-value" key={`${point.report_id}-${index}`} onClick={() => onOpenReport(point.report_id, point.evidence)}><span>{index === 0 ? '起点' : '终点'} · {point.report_date}</span><strong>{formatValue(point.value)} <small>{series.unit}</small></strong><span>查看原报告 ↗</span></button>)}</div>
        <p>变化量：<strong>{signed(comparison.absolute_change)} {changeUnit}</strong>{comparison.relative_change_percent !== null && <> · 相对起点变化 {signed(comparison.relative_change_percent)}%</>}</p>
        {comparison.trend && <><h4>{yearSelection ? '所选期间的年度趋势' : '全部年份的年度趋势'}</h4><p>{trendLabels[comparison.trend.direction]}{comparison.trend.slope_per_year !== null && <> · 拟合年均变化 {signed(comparison.trend.slope_per_year)} {changeUnit}/年</>}</p><p className="review-hint">依据 {comparison.trend.annual_points.length} 个年份的最后一次记录，按实际日期计算；缺失年份不补值。仅描述记录变化，不代表病情判断。</p></>}
      </> : <p>{issue?.code === 'unit_mismatch' ? '记录单位不一致，暂不计算变化量。' : issue?.code === 'missing_year' ? issue.message : yearSelection ? '所选年份没有足够的该指标记录，未使用其他年份替代。' : '至少需要两次同单位记录才能比较。'}</p>}
    </section>
    <p className="review-hint">下图和明细保留全部年份记录，横轴按实际日期间隔显示。</p>
    <div className="chart-wrap"><svg className="chart-desktop" viewBox="0 0 760 270" role="img" aria-label={`${series.name}趋势折线图，共${points.length}个记录点`}>
      {[0, 1, 2, 3].map(index => { const value = yMax - index * (yMax - yMin) / 3; const yy = y(value); return <g key={index}><line x1="62" x2="716" y1={yy} y2={yy} stroke="#e3ece7"/><text x="52" y={yy + 4} textAnchor="end" className="axis-text">{Number(value.toFixed(2))}</text></g> })}
      <polyline points={line} fill="none" stroke="#217a57" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round"/>
      {points.map((item, index) => <circle key={`${item.reportId}-${index}`} cx={x(index)} cy={y(item.value)} r="5.5" fill="#fff" stroke="#217a57" strokeWidth="3" tabIndex={0}><title>{`${item.date} · ${item.value} ${series.unit} · ${item.reportId}`}</title></circle>)}
      <text x="62" y="258" className="axis-text">{points[0].date}</text><text x="716" y="258" textAnchor="end" className="axis-text">{points.at(-1)!.date}</text>
    </svg><svg className="chart-mobile" viewBox="0 0 320 220" role="img" aria-label={`${series.name}趋势折线图，共${points.length}个记录点`}>
      {[0, 1, 2].map(index => { const yy = 30 + index * 75; return <line key={index} x1="24" x2="304" y1={yy} y2={yy} stroke="#e3ece7"/> })}
      <polyline points={points.map((item, index) => `${24 + position(index) * 280},${180 - ((item.value - yMin) / (yMax - yMin)) * 150}`).join(' ')} fill="none" stroke="#217a57" strokeWidth="2.5" strokeLinejoin="round" strokeLinecap="round"/>
      {points.map((item, index) => <circle key={`${item.reportId}-${index}`} cx={24 + position(index) * 280} cy={180 - ((item.value - yMin) / (yMax - yMin)) * 150} r="4" fill="#fff" stroke="#217a57" strokeWidth="2.5" tabIndex={0}><title>{`${item.date} · ${item.value} ${series.unit} · ${item.reportId}`}</title></circle>)}
      <text x="24" y="211" className="axis-text">{points[0].date}</text><text x="304" y="211" textAnchor="end" className="axis-text">{points.at(-1)!.date}</text>
    </svg></div>
    {series.points.length > 200 && <p className="review-hint">折线图显示最近 200 次记录；下表保留全部记录。</p>}
    <div className="trend-table-wrap"><table className="trend-table"><caption>完整记录明细</caption><thead><tr><th scope="col">报告日期</th><th scope="col">结果</th><th scope="col">来源报告</th></tr></thead><tbody>{series.points.map((item, index) => <tr key={`${item.reportId}-${index}`}><td>{item.date}</td><td><strong>{formatValue(item.value)} {series.unit}</strong></td><td><button type="button" className="text-button" onClick={() => onOpenReport(item.reportId, item.evidence)}>查看原报告 · {item.reportId}</button></td></tr>)}</tbody></table></div>
  </div>
}

function AnswerBody({ text, sources = [], onOpenReport }: { text: string; sources?: AnswerSource[]; onOpenReport: (id: string, evidence?: Evidence) => void }) {
  const [sourcesOpen, setSourcesOpen] = useState(false)
  const [selectedSource, setSelectedSource] = useState<number | null>(null)
  const sourceElements = useRef<Array<HTMLDivElement | null>>([])
  const parts = text.split(/(\[(?:REC|HVK|HVW):[^\]]+\])/g)
  const citationIndex = (part: string) => sources.findIndex(source => '[' + source.citation_id + ']' === part)
  const isCitation = (part: string) => /^\[(?:REC|HVK|HVW):[^\]]+\]$/.test(part)
  const missingSources = parts.some(part => isCitation(part) && citationIndex(part) < 0)
  useEffect(() => { setSelectedSource(null); setSourcesOpen(false) }, [text])
  useEffect(() => { if (sourcesOpen && selectedSource !== null) sourceElements.current[selectedSource]?.focus() }, [selectedSource, sourcesOpen])
  return <div className="answer-body">
    <p className="answer-text">{parts.map((part, index) => {
      if (!isCitation(part)) return part
      const sourceIndex = citationIndex(part)
      if (sourceIndex < 0) return null
      return <button type="button" className="citation-link" key={index} aria-label={`查看来源：${sources[sourceIndex].title}`} onClick={() => { setSelectedSource(sourceIndex); setSourcesOpen(true); if (sourcesOpen) sourceElements.current[sourceIndex]?.focus() }}>来源</button>
    })}</p>
    {sources.length > 0 && <details className="answer-sources" open={sourcesOpen} onToggle={event => setSourcesOpen(event.currentTarget.open)}><summary>查看回答依据（{sources.length}）</summary><div className="source-card-list">{sources.map((source, index) => <div key={source.citation_id} ref={element => { sourceElements.current[index] = element }} tabIndex={-1} className={selectedSource === index ? 'selected-source' : undefined}><AnswerSourceCard source={source} onOpenReport={onOpenReport}/></div>)}</div></details>}
    {missingSources && <p className="review-hint">这条历史回答的部分来源详情未保存，重新提问即可查看新回答的依据。</p>}
  </div>
}

function AnswerSourceCard({ source, onOpenReport }: { source: AnswerSource; onOpenReport: (id: string, evidence?: Evidence) => void }) {
  const kindLabel = source.kind === 'record' ? '已确认记录' : source.kind === 'official_web' ? '官方网页' : '本地知识库'
  const retrieved = source.retrieved_on ? new Date(`${source.retrieved_on}T00:00:00`).toLocaleDateString('zh-CN') : null
  return <article className="answer-source">
    <span>{kindLabel}</span>
    <h4>{source.title}</h4>
    {source.kind === 'official_web' && <p className="source-meta">{source.publisher || 'MedlinePlus'}{retrieved ? ` · 检索于 ${retrieved}` : ''}{source.updated_on ? ` · 更新于 ${source.updated_on}` : ' · 页面未提供更新日期'}</p>}
    <p>{source.detail}</p>
    {source.report_id && <button type="button" className="text-button" onClick={() => onOpenReport(source.report_id!, { ...source.evidence_locator, quote: source.detail })}>查看原报告与字段位置</button>}
    {source.report_links?.map(link => <button type="button" className="text-button" key={link.report_id} onClick={() => onOpenReport(link.report_id, link.evidence)}>查看 {link.title} 原报告</button>)}
    {source.url.startsWith('https://') && <a href={source.url} target="_blank" rel="noopener noreferrer">查看原始来源 ↗</a>}
  </article>
}

function QuestionPage({ kind, question, setQuestion, onSubmit, answer, history, onSelectHistory, busy, reportCount, modelConsent, setModelConsent, allowWebSearch, setAllowWebSearch, onOpenReport, brief }: {
  kind: 'knowledge' | 'visit'; question: string; setQuestion: (value: string) => void
  onSubmit: () => Promise<void>; answer: AnswerResult | null; history: AnswerHistoryItem[]
  onSelectHistory: (answer: AnswerResult) => void; busy: boolean; reportCount?: number
  modelConsent: boolean; setModelConsent: (value: boolean) => void
  allowWebSearch?: boolean; setAllowWebSearch?: (value: boolean) => void
  onOpenReport: (id: string, evidence?: Evidence) => void; brief?: VisitBrief | null
}) {
  const isVisit = kind === 'visit'
  const [copyMessage, setCopyMessage] = useState('')
  const [manualCopy, setManualCopy] = useState('')
  async function copyVisit() {
    if (!brief?.brief_markdown) return
    const text = [brief.brief_markdown, ...(answer?.status === 'answered' ? ['本次提问：' + answer.question, answer.answer.replace(/\[(?:REC|HVK|HVW):[^\]]+\]/g, ''),
      '回答来源：', ...answer.sources.map(source => `${source.title}\n${source.detail}${source.url ? '\n' + source.url : ''}`)] : [])].join('\n\n')
    try { await navigator.clipboard.writeText(text); setCopyMessage('已复制就诊摘要、报告日期、关键数值、待问问题和来源。'); setManualCopy('') }
    catch { setCopyMessage('自动复制未完成，可以选中下方文字复制。'); setManualCopy(text) }
  }
  return <div className="qa-layout"><section className="panel qa-composer"><div className="panel-heading"><div><span className="eyebrow">{isVisit ? '带着问题去就诊' : '有来源的健康知识'}</span><h2>{isVisit ? '想为就诊准备什么？' : '你想了解什么？'}</h2><p>{isVisit ? '根据当前档案已确认的报告，整理可与医生讨论的信息。' : '先检索本地知识；仅在你允许且证据不足时查询获批的官方健康主题。'}</p></div></div>
    {isVisit && <div className="context-note"><Icon name="file" size={18}/><span>当前档案有 <strong>{reportCount ?? 0}</strong> 份已确认报告</span></div>}
    {isVisit && brief && brief.report_count > 0 && <div className="visit-copy"><button type="button" className="subtle-button" onClick={() => void copyVisit()}>一键复制就诊准备</button><details><summary>查看已有就诊摘要</summary><pre className="review-code">{brief.brief_markdown}</pre></details>{copyMessage && <p role="status">{copyMessage}</p>}{manualCopy && <label className="field-label">可复制的就诊准备<textarea readOnly value={manualCopy} rows={10} onFocus={event => event.target.select()}/></label>}</div>}
    <label className="review-check model-consent"><input type="checkbox" checked={modelConsent} onChange={event => setModelConsent(event.target.checked)}/>{isVisit ? '我同意将本次问题及用于回答的已确认记录摘录发送至已配置模型服务，用于回答与证据复核。' : '我同意将本次问题及检索到的知识摘录发送至已配置模型服务，用于回答与证据复核。'}</label>
    {!isVisit && <label className="review-check model-consent"><input type="checkbox" checked={allowWebSearch ?? false} onChange={event => setAllowWebSearch?.(event.target.checked)}/>允许联网查询官方网页（默认关闭；本地知识不足时仅发送通用主题词）。</label>}
    <form onSubmit={event => { event.preventDefault(); void onSubmit() }}><label className="question-label" htmlFor={`${kind}-question`}>你的问题</label><textarea id={`${kind}-question`} value={question} onChange={event => setQuestion(event.target.value)} maxLength={1000} rows={5} placeholder={isVisit ? '例如：最近的血糖结果有什么变化？就诊时我应该问医生什么？' : '例如：糖化血红蛋白反映什么？它和空腹血糖有什么区别？'}/><div className="question-actions"><small>{question.length}/1000</small><button type="submit" className="primary-button" disabled={busy || question.trim().length < 3}><Icon name="spark" size={18}/>{busy ? '正在整理回答…' : '获取回答'}</button></div></form>
    <p className="qa-privacy">{isVisit ? '提问时，问题及当前档案中用于回答的已确认记录摘要会发送到已配置模型服务。' : '问题与所选证据会发送到已配置模型服务；选择联网后，必要时从已批准的官方站点查询通用主题资料。'}</p>
  </section><section className="panel qa-answer"><div className="panel-heading"><div><span className="eyebrow">内容与来源</span><h2>回答与依据</h2></div></div>
    {answer ? <div aria-live="polite"><span className={answer.status === 'answered' ? 'answer-status' : 'answer-status muted'}>{answer.status === 'answered' ? '已生成回答' : '资料不足'}</span><h3 className="answer-question">{answer.question}</h3><AnswerBody text={answer.answer} sources={answer.sources} onOpenReport={onOpenReport}/></div> : <div className="answer-placeholder"><div className="answer-placeholder-icon"><Icon name="spark" size={26}/></div><h3>回答会显示在这里</h3><p>{isVisit ? '输入就诊相关问题，回答会附上当前档案中的原始记录依据。' : '输入健康知识问题，回答会附上可查看的知识来源。'}</p></div>}
    {history.length > 0 && <details className="answer-sources saved-answers"><summary>历史回答与引用（{history.length}）</summary><div className="saved-answer-list">{history.map((item, index) => <button type="button" key={`${item.created_at}-${index}`} onClick={() => onSelectHistory(item)}><time>{item.created_at}</time><span>{item.question}</span><small>{item.sources.length} 条来源</small></button>)}</div></details>}
  </section></div>
}

function EmptyState({ title, detail, action }: { title: string; detail: string; action?: () => void }) {
  return <div className="empty-state"><div className="empty-icon"><Icon name="file" size={27}/></div><h3>{title}</h3><p>{detail}</p>{action && <button type="button" className="text-button" onClick={action}>添加报告 <Icon name="arrow" size={16}/></button>}</div>
}
