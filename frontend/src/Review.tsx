import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle, CheckCircle2, ChevronLeft, ChevronRight, Lock,
  Plus, RefreshCw, ShieldAlert, Trash2,
} from 'lucide-react'

const base = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')

export type ReviewStep = 'review_1' | 'review_2' | 'adjudicated' | 'approved'
export type ReviewSplit = 'train' | 'validation' | 'test'

export type SegmentDraft = {
  segment_id: string
  start: number
  end: number
  intent: string
  dialogue_act: string
}

export type SlotDraft = {
  slot_id: string
  name: string
  value: string
  start: number
  end: number
  segment_id: string | null
}

export type ComparisonParticipantDraft = {
  participant_id: string
  entity_type: string
  entity_value: string
  slot_id: string
}

export type ComparisonDraft = {
  comparison_id: string
  segment_id: string
  operation: string
  participants: ComparisonParticipantDraft[]
}

export type EmotionEvidenceDraft = {
  label: string
  start: number
  end: number
  quote: string
}

export type UnresolvedIssueDraft = {
  task: string
  description: string
  status: 'open' | 'resolved'
}

export type AnnotationRecord = {
  schema_version: string
  id: string
  text: string
  normalized_text: string
  normalization_version: string
  split: ReviewSplit
  language: string
  dialect: string
  script_style: string
  orthography: string
  emotion: string[]
  segments: SegmentDraft[]
  slots: SlotDraft[]
  comparisons: ComparisonDraft[]
}

type Taxonomy = {
  steps: ReviewStep[]
  dimensions: string[]
  intents: string[]
  dialogue_acts: string[]
  slot_types: string[]
  emotions: string[]
  languages: string[]
  dialects: string[]
  script_styles: string[]
  orthographies: string[]
  comparison_entity_types: string[]
  comparison_operations: string[]
  held_out_enabled: boolean
}

type SplitSummary = {
  total: number
  unreviewed: number
  in_review: number
  review_1_completed: number
  two_reviews_completed: number
  disagreement_messages: number
  needs_adjudication: number
  agreed_awaiting_signoff: number
  blocked_unresolved: number
  adjudicated_awaiting_approval: number
  adjudicated_total: number
  approved_gold: number
  unique_reviewers?: number
  protected?: boolean
  source?: string
}

type ProgressReport = {
  status: string
  held_out_enabled: boolean
  test_live_included: boolean
  test_aggregate_included: boolean
  totals: SplitSummary
  splits: Record<string, SplitSummary>
  recurring_issues: {
    disagreements_by_task: Record<string, number>
    adjudicated_changes_vs_candidate_by_task: Record<string, number>
    open_unresolved_by_task: Record<string, number>
  }
}

type QueueSlot = { completed: boolean; reviewer: string | null; recorded_at: string | null; reason: string | null }
type QueueEntry = {
  queue_position: number
  id: string
  split: ReviewSplit
  group: string
  candidate_status: string
  char_length: number
  review_state: string
  claimed?: boolean
  review_1: QueueSlot
  review_2: QueueSlot
  adjudicated: QueueSlot
  approved: QueueSlot
  disagreement_tasks: string[]
  open_issue_count: number
}

type StoredPayload = {
  reviewer: string
  reason: string
  record: AnnotationRecord
  emotion_evidence: EmotionEvidenceDraft[]
  unresolved_issues: UnresolvedIssueDraft[]
  issue_tags: string[]
}

type RecordDetail = {
  queue_position: number
  id: string
  split: ReviewSplit
  snapshot: string
  group: string
  candidate_status: string
  provenance: Record<string, string>
  immutable_record: {
    id: string
    text: string
    split: ReviewSplit
    normalized_text: string
    normalization_version: string
    schema_version: string
  }
  next_step: ReviewStep | null
  completed_steps: ReviewStep[]
  prior_reviewers: string[]
  blind_mode: boolean
  status: {
    queue_state: string
    ledger_state: string
    disagreement_tasks: string[]
    adjudication_required: boolean
    unresolved_issues: UnresolvedIssueDraft[]
    open_issue_count: number
    issue_tags: string[]
  }
  history: {
    decision: ReviewStep
    reviewer: string
    recorded_at: string | null
    reason: string
    unresolved_issues: UnresolvedIssueDraft[]
    issue_tags: string[]
  }[]
  comparison_reviews: { review_1: StoredPayload; review_2: StoredPayload } | null
  locked_payload: StoredPayload | null
}

/** Convert UTF-16 DOM selection offsets to Python Unicode code-point offsets. */
export function utf16ToCodePoint(text: string, utf16Index: number): number {
  return Array.from(text.slice(0, utf16Index)).length
}

/** Slice a string using half-open Python Unicode code-point bounds [start, end). */
export function sliceCodePoints(text: string, start: number, end: number): string {
  const chars = Array.from(text)
  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start || end > chars.length) {
    return ''
  }
  return chars.slice(start, end).join('')
}

const stateLabels: Record<string, string> = {
  pending_review: 'بانتظار المراجعة',
  in_review: 'مراجعة واحدة',
  needs_adjudication: 'اختلاف · يحتاج تحكيم',
  agreed_awaiting_signoff: 'متفق · بانتظار التوقيع',
  blocked_unresolved: 'موقوف بمشكلة مفتوحة',
  adjudicated: 'محكّم · بانتظار الاعتماد',
  approved: 'معتمد Gold',
}

const stepLabels: Record<ReviewStep, string> = {
  review_1: 'المراجعة 1',
  review_2: 'المراجعة 2',
  adjudicated: 'التحكيم',
  approved: 'الاعتماد النهائي',
}

const stages: Record<string, ReviewStep> = {
  pending_review: 'review_1', in_review: 'review_2', needs_adjudication: 'adjudicated',
  agreed_awaiting_signoff: 'adjudicated', adjudicated: 'approved',
}

type Lease = { claim_token: string; expires_at: number }

const exclusiveEmotions = new Set(['neutral', 'unknown'])

function emptyDraft(imm: RecordDetail['immutable_record']): AnnotationRecord {
  return {
    schema_version: imm.schema_version,
    id: imm.id,
    text: imm.text,
    normalized_text: imm.normalized_text,
    normalization_version: imm.normalization_version,
    split: imm.split,
    language: '',
    dialect: '',
    script_style: '',
    orthography: '',
    emotion: [],
    segments: [],
    slots: [],
    comparisons: [],
  }
}

export default function Review({ onWorkChange }: { onWorkChange?: (active: boolean) => void }) {
  const [taxonomy, setTaxonomy] = useState<Taxonomy | null>(null)
  const [progress, setProgress] = useState<ProgressReport | null>(null)
  const [reviewer, setReviewer] = useState('')
  const [lease, setLease] = useState<Lease | null>(null)
  const [expired, setExpired] = useState(false)
  const queueRequest = useRef(0)
  const progressRequest = useRef(0)
  const [split, setSplit] = useState<ReviewSplit>('train')
  const [heldOutConfirm, setHeldOutConfirm] = useState(false)
  const [stateFilter, setStateFilter] = useState('')
  const [search, setSearch] = useState('')
  const [offset, setOffset] = useState(0)
  const [queueTotal, setQueueTotal] = useState(0)
  const [items, setItems] = useState<QueueEntry[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<RecordDetail | null>(null)
  const [draft, setDraft] = useState<AnnotationRecord | null>(null)
  const [evidence, setEvidence] = useState<EmotionEvidenceDraft[]>([])
  const [issues, setIssues] = useState<UnresolvedIssueDraft[]>([])
  const [issueTags, setIssueTags] = useState<string[]>([])
  const [reason, setReason] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const sourceRef = useRef<HTMLDivElement | null>(null)

  const pageSize = 20
  const useHeldOut = split === 'test' && heldOutConfirm && Boolean(taxonomy?.held_out_enabled)

  useEffect(() => {
    onWorkChange?.(busy || Boolean(lease))
  }, [busy, lease, onWorkChange])

  function clearEditor() {
    setLease(null)
    setExpired(false)
    setSelectedId(null)
    setDetail(null)
    setDraft(null)
    setEvidence([])
    setIssues([])
    setIssueTags([])
    setReason('')
  }

  const loadProgress = useCallback(async (heldOut = false) => {
    const seq = ++progressRequest.current
    const query = heldOut ? '?held_out_review=true' : ''
    const r = await fetch(`${base}/review/progress${query}`)
    if (!r.ok) throw new Error('تعذّر تحميل إحصاءات المراجعة.')
    const data = await r.json()
    if (seq === progressRequest.current) setProgress(data)
  }, [])

  const loadTaxonomy = useCallback(async () => {
    const r = await fetch(`${base}/review/taxonomy`)
    if (!r.ok) throw new Error('تعذّر تحميل تصنيفات V2.')
    setTaxonomy(await r.json())
  }, [])

  const loadQueue = useCallback(async () => {
    const seq = ++queueRequest.current
    if (split === 'test' && !useHeldOut) {
      setItems([])
      setQueueTotal(0)
      return
    }
    const params = new URLSearchParams({ offset: String(offset), limit: String(pageSize) })
    if (stateFilter) params.set('state', stateFilter)
    if (search.trim()) params.set('search', search.trim())
    if (useHeldOut) params.set('held_out_review', 'true')
    const r = await fetch(`${base}/review/queue/${split}?${params.toString()}`)
    if (!r.ok) {
      const payload = await r.json().catch(() => null)
      throw new Error(payload?.detail || 'تعذّر تحميل صف المراجعة.')
    }
    const data = await r.json()
    if (seq !== queueRequest.current) return
    if (offset > 0 && offset >= data.total) setOffset(Math.max(0, Math.ceil(data.total / pageSize) - 1) * pageSize)
    setItems(data.items)
    setQueueTotal(data.total)
  }, [split, offset, stateFilter, search, useHeldOut])

  const refresh = useCallback(async () => {
    try {
      await Promise.all([loadProgress(useHeldOut), loadQueue()])
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'تعذّر تحديث الصف.')
    }
  }, [loadProgress, loadQueue, useHeldOut])

  useEffect(() => {
    const tick = () => { if (!document.hidden) void refresh() }
    const timer = window.setInterval(tick, 15000)
    window.addEventListener('focus', tick)
    return () => {
      window.clearInterval(timer)
      window.removeEventListener('focus', tick)
    }
  }, [refresh])

  useEffect(() => {
    if (!lease || !detail || expired) return
    let cancelled = false
    const warn = (e: BeforeUnloadEvent) => { e.preventDefault(); e.returnValue = true }
    const timer = window.setInterval(async () => {
      if (document.hidden || busy) return
      try {
        const r = await fetch(`${base}/review/records/${detail.split}/${encodeURIComponent(detail.id)}/claim`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reviewer: reviewer.trim(), decision: detail.next_step, claim_token: lease.claim_token }),
        })
        if (r.status === 409 && !cancelled) setExpired(true)
        if (!r.ok) throw new Error()
        const renewed: Lease = await r.json()
        if (!cancelled) setLease(renewed)
      } catch {
        if (!cancelled) setError('تعذّر تجديد الحجز. تحقّق من الاتصال قبل الإرسال.')
      }
    }, 60000)
    window.addEventListener('beforeunload', warn)
    return () => {
      cancelled = true
      window.clearInterval(timer)
      window.removeEventListener('beforeunload', warn)
    }
  }, [lease, detail, reviewer, expired, busy])

  async function releaseRecord() {
    if (!lease || !detail) return
    setBusy(true)
    try {
      if (!expired) {
        const r = await fetch(`${base}/review/records/${detail.split}/${encodeURIComponent(detail.id)}/release`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reviewer: reviewer.trim(), decision: detail.next_step, claim_token: lease.claim_token }),
        })
        if (!r.ok && r.status !== 409) throw new Error()
      }
      clearEditor()
      setError('')
      await refresh()
    } catch {
      setError('تعذّر تحرير الحجز.')
    } finally {
      setBusy(false)
    }
  }

  async function openRecord(item?: QueueEntry) {
    if (lease || busy) return
    setError('')
    setNotice('')
    setBusy(true)
    try {
      const step = item && stages[item.review_state]
      const reserve = split !== 'test' && (!item || Boolean(step))
      if (reserve && !reviewer.trim()) throw new Error('أدخل معرّف المراجع البشري أولًا.')
      const filters = new URLSearchParams()
      if (stateFilter) filters.set('state', stateFilter)
      if (search.trim()) filters.set('search', search.trim())
      const path = item
        ? `records/${split}/${encodeURIComponent(item.id)}${reserve ? '/claim' : useHeldOut ? '?held_out_review=true' : ''}`
        : `next/${split}?${filters}`
      const r = await fetch(`${base}/review/${path}`, reserve ? {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reviewer: reviewer.trim(), decision: step }),
      } : undefined)
      const payload = await r.json()
      if (!r.ok) {
        if (r.status === 409) void refresh()
        throw new Error(payload?.detail || 'تعذّر فتح السجل.')
      }
      const data: RecordDetail = reserve ? payload.record_detail : payload
      setLease(reserve ? { claim_token: payload.claim_token, expires_at: payload.expires_at } : null)
      setSelectedId(data.id)
      setDetail(data)
      setReason('')
      if (data.locked_payload) {
        setDraft(structuredClone(data.locked_payload.record))
        setEvidence(structuredClone(data.locked_payload.emotion_evidence))
        setIssues(structuredClone(data.locked_payload.unresolved_issues || []))
        setIssueTags(structuredClone(data.locked_payload.issue_tags || []))
      } else if (data.comparison_reviews) {
        setDraft(emptyDraft(data.immutable_record))
        setEvidence([])
        setIssues(structuredClone(data.status.unresolved_issues || []))
        setIssueTags(structuredClone(data.status.issue_tags || []))
      } else {
        setDraft(emptyDraft(data.immutable_record))
        setEvidence([])
        setIssues([])
        setIssueTags([])
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'تعذّر فتح السجل.')
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    void (async () => {
      try {
        await Promise.all([loadTaxonomy(), loadProgress(false)])
      } catch (caught) {
        setError(caught instanceof Error ? caught.message : 'تعذّر تهيئة وحدة المراجعة.')
      }
    })()
  }, [loadTaxonomy, loadProgress])

  useEffect(() => {
    void loadQueue().catch((caught) => setError(caught instanceof Error ? caught.message : 'خطأ في تحميل الصف.'))
  }, [loadQueue])

  const readSelectionBounds = (): { start: number; end: number; quote: string } | null => {
    if (!detail || !sourceRef.current) return null
    const selection = window.getSelection()
    if (!selection || selection.rangeCount === 0 || selection.isCollapsed) return null
    const range = selection.getRangeAt(0)
    if (!sourceRef.current.contains(range.startContainer) || !sourceRef.current.contains(range.endContainer)) {
      return null
    }
    const text = detail.immutable_record.text
    const before = document.createRange()
    before.selectNodeContents(sourceRef.current)
    before.setEnd(range.startContainer, range.startOffset)
    const startUtf16 = before.toString().length
    const selectedUtf16Len = range.toString().length
    const start = utf16ToCodePoint(text, startUtf16)
    const end = utf16ToCodePoint(text, startUtf16 + selectedUtf16Len)
    const quote = sliceCodePoints(text, start, end)
    if (!quote) return null
    return { start, end, quote }
  }

  const readOnlyPayload = detail?.next_step === 'approved' || detail?.next_step === null
  const isDuplicateReviewer = useMemo(() => {
    if (!detail || !detail.next_step || detail.next_step === 'approved') return false
    const current = reviewer.trim().toLowerCase()
    return Boolean(current && detail.prior_reviewers.some((r) => r.trim().toLowerCase() === current))
  }, [detail, reviewer])

  const hasOpenIssues = issues.some((item) => item.status === 'open')
  const totalCodePoints = useMemo(() => (detail ? Array.from(detail.immutable_record.text).length : 0), [detail])

  function applyComparisonDraft(which: 'review_1' | 'review_2') {
    if (!detail?.comparison_reviews) return
    const src = detail.comparison_reviews[which]
    setDraft(structuredClone(src.record))
    setEvidence(structuredClone(src.emotion_evidence))
    setIssues(structuredClone(src.unresolved_issues || []))
    setIssueTags(structuredClone(src.issue_tags || []))
    setNotice(`تم تحميل مسودة ${which === 'review_1' ? 'المراجعة 1' : 'المراجعة 2'} للتحكيم.`)
  }

  function toggleEmotion(label: string) {
    if (!draft || readOnlyPayload) return
    let next: string[]
    if (exclusiveEmotions.has(label)) {
      next = draft.emotion.includes(label) ? [] : [label]
      setEvidence([])
    } else {
      const cleaned = draft.emotion.filter((e) => !exclusiveEmotions.has(e))
      next = cleaned.includes(label) ? cleaned.filter((e) => e !== label) : [...cleaned, label]
      if (exclusiveEmotions.has(next[0]!)) {
        setEvidence([])
      } else {
        setEvidence((prev) => prev.filter((item) => next.includes(item.label)))
      }
    }
    setDraft({ ...draft, emotion: next })
  }

  function addSegment(useSelection: boolean) {
    if (!draft || !detail || readOnlyPayload) return
    const sel = useSelection ? readSelectionBounds() : null
    const nextIdx = draft.segments.length + 1
    const start = sel ? sel.start : 0
    const end = sel ? sel.end : Math.max(1, totalCodePoints)
    setDraft({
      ...draft,
      segments: [...draft.segments, { segment_id: `s${nextIdx}`, start, end, intent: '', dialogue_act: '' }],
    })
  }

  function addSlot(useSelection: boolean) {
    if (!draft || !detail || readOnlyPayload) return
    const sel = useSelection ? readSelectionBounds() : null
    const nextIdx = draft.slots.length + 1
    const start = sel ? sel.start : 0
    const end = sel ? sel.end : 1
    const value = sliceCodePoints(detail.immutable_record.text, start, end)
    setDraft({
      ...draft,
      slots: [...draft.slots, { slot_id: `e${nextIdx}`, name: '', value, start, end, segment_id: null }],
    })
  }

  function addEvidence(label?: string) {
    if (!draft || !detail || readOnlyPayload) return
    const active = draft.emotion.filter((e) => !exclusiveEmotions.has(e))
    const targetLabel = label ?? ''
    if (!active.length) return
    const sel = readSelectionBounds()
    const start = sel ? sel.start : 0
    const end = sel ? sel.end : Math.max(1, totalCodePoints)
    const quote = sliceCodePoints(detail.immutable_record.text, start, end)
    setEvidence([...evidence, { label: targetLabel, start, end, quote }])
  }

  function addComparison() {
    if (!draft || readOnlyPayload) return
    const cmpSeg = draft.segments.find((s) => s.intent === 'compare_paths')
    if (!cmpSeg) return
    setDraft({
      ...draft,
      comparisons: [
        ...draft.comparisons,
        {
          comparison_id: `c${draft.comparisons.length + 1}`,
          segment_id: '',
          operation: 'compare',
          participants: [],
        },
      ],
    })
  }

  async function submitDecision() {
    if (!detail || !draft || !detail.next_step || expired || (!lease && split !== 'test')) return
    setError('')
    setNotice('')
    if (!reviewer.trim()) {
      setError('يجب إدخال معرّف المراجع البشري قبل الإرسال.')
      return
    }
    if (!reason.trim()) {
      setError('يجب كتابة سبب أو ملاحظة القرار قبل الإرسال.')
      return
    }
    if (!draft.language || !draft.dialect || !draft.orthography || !draft.script_style ||
        !draft.emotion.length || !draft.segments.length || draft.segments.some(s=>!s.intent || !s.dialogue_act) ||
        draft.slots.some(s=>!s.name) || evidence.some(e=>!e.label)) {
      setError('أكمل خصائص الرسالة والمشاعر ومقطعًا واحدًا على الأقل وحدّد جميع الوسوم قبل الإرسال.')
      return
    }
    setBusy(true)
    try {
      const response = await fetch(`${base}/review/records/${detail.split}/${encodeURIComponent(detail.id)}/submit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          claim_token: lease?.claim_token,
          snapshot: detail.snapshot,
          decision: detail.next_step,
          reviewer: reviewer.trim(),
          reason: reason.trim(),
          record: draft,
          emotion_evidence: evidence,
          unresolved_issues: issues,
          issue_tags: issueTags,
          held_out_review: detail.split === 'test' && useHeldOut,
        }),
      })
      const payload = await response.json().catch(() => null)
      if (!response.ok) {
        if (response.status === 409) setExpired(true)
        throw new Error(payload?.detail || 'رفضت بوابة المراجعة هذا القرار.')
      }
      setNotice(`تم تسجيل المرحلة (${stepLabels[detail.next_step]}) بنجاح عبر بوابة review.py.`)
      clearEditor()
      if (payload?.reports_refreshed === false) setError('حُفظ القرار وتعذّر تحديث التقرير. لا تُعد الإرسال.')
      await refresh()
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'تعذّر إرسال قرار المراجعة.')
    } finally {
      setBusy(false)
    }
  }

  const devCount = (key: keyof SplitSummary) =>
    Number(progress?.splits.train?.[key] ?? 0) + Number(progress?.splits.validation?.[key] ?? 0)

  return (
    <div className="rv">
      <section className="nl-panel rv-stats">
        <p className="rv-blind">لمراجعات المرحلة السابعة افتح رابط التكليف الخاص من مسؤول البيانات. هذه القائمة تخصّ سير العمل السابق.</p>
        <header>
          <div>
            <h2>مراجعة Train وValidation · {devCount('total')} سجلًا</h2>
            <small>تحديث تلقائي كل 15 ثانية · تشمل الأعداد السجلات المحجوزة حتى إرسال القرار</small>
            <p className="nl-hint">تمر كل عملية إرسال مباشرة عبر <code>review.py</code> ولا يوجد أي مسار اعتماد بديل. لا توجد موافقات بشرية وهمية.</p>
          </div>
          <button type="button" onClick={() => void refresh()} disabled={busy}>
            <RefreshCw size={15} /> تحديث
          </button>
        </header>

        {progress && (
          <>
            <div className="rv-kpis">
              <div><small>بانتظار المراجعة 1</small><strong>{devCount('unreviewed')}</strong></div>
              <div><small>بانتظار المراجعة 2</small><strong>{devCount('in_review')}</strong></div>
              <div><small>اختلاف يحتاج تحكيم</small><strong>{devCount('needs_adjudication')}</strong></div>
              <div><small>اتفاق بانتظار التوقيع</small><strong>{devCount('agreed_awaiting_signoff')}</strong></div>
              <div><small>موقوف (مشكلات مفتوحة)</small><strong>{devCount('blocked_unresolved')}</strong></div>
              <div><small>محكّم بانتظار الاعتماد</small><strong>{devCount('adjudicated_awaiting_approval')}</strong></div>
              <div className="rv-kpi-gold"><small>معتمد Gold</small><strong>{devCount('approved_gold')}</strong></div>
            </div>

            <table>
              <thead>
                <tr>
                  <th>Split</th><th>Total</th><th>Pending</th><th>In Review</th><th>Disagreements</th>
                  <th>Blocked</th><th>Adjudicated</th><th>Approved Gold</th><th>Protection</th>
                </tr>
              </thead>
              <tbody>
                {(['train', 'validation', 'test'] as const).map((key) => {
                  const s = progress.splits[key]
                  if (!s) return null
                  return (
                    <tr key={key}>
                      <th>{key}</th>
                      <td>{s.total}</td>
                      <td>{s.unreviewed}</td>
                      <td>{s.in_review}</td>
                      <td>{s.disagreement_messages}</td>
                      <td>{s.blocked_unresolved}</td>
                      <td>{s.adjudicated_total}</td>
                      <td>{s.approved_gold}</td>
                      <td>{key === 'test' ? (progress.test_live_included ? 'Protected · live' : 'Protected · aggregates only') : 'Development'}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>

            <details>
              <summary>Task disagreement &amp; unresolved counters (recurring issues)</summary>
              <table>
                <thead><tr><th>Task</th><th>Disagreements</th><th>Changed vs Candidate</th><th>Open Unresolved</th></tr></thead>
                <tbody>
                  {Object.keys(progress.recurring_issues.disagreements_by_task).map((task) => (
                    <tr key={task}>
                      <th>{task}</th>
                      <td>{progress.recurring_issues.disagreements_by_task[task]}</td>
                      <td>{progress.recurring_issues.adjudicated_changes_vs_candidate_by_task[task]}</td>
                      <td>{progress.recurring_issues.open_unresolved_by_task[task] ?? 0}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          </>
        )}
      </section>

      <section className="nl-panel rv-bar">
        <label>
          <span>هوية المراجع البشري</span>
          <input
            type="text"
            dir="auto"
            value={reviewer}
            disabled={busy || Boolean(lease)}
            onChange={(e) => setReviewer(e.target.value)}
            placeholder="مثال: reviewer-sara"
          />
        </label>
        <p className="nl-hint">يلزم 3 مراجعين بشر مختلفين بين المراجعة 1 والمراجعة 2 والتحكيم. تُرفض المعرّفات الآلية أو AI تلقائيًا.</p>
      </section>

      {lease && (
        <section className="nl-panel rv-bar">
          <strong>{expired ? 'انتهى الحجز. لا يمكن إرسال هذه المسودة.' : 'السجل محجوز لك لمدة 15 دقيقة تتجدّد تلقائيًا أثناء ظهور الصفحة. أرسل القرار أو حرّر الحجز قبل الانتقال.'}</strong>
          <button type="button" disabled={busy} onClick={() => void releaseRecord()}>تحرير الحجز وإلغاء المسودة</button>
        </section>
      )}
      {error && <p className="rv-alert" role="alert"><AlertTriangle size={16} /> {error}</p>}
      {notice && <p className="rv-ok" role="status"><CheckCircle2 size={16} /> {notice}</p>}

      <div className="rv-layout">
        <aside className="nl-panel rv-queue">
          <div className="nl-switch" role="tablist" aria-label="اختر التقسيم">
            {(['train', 'validation', 'test'] as const).map((s) => (
              <button
                type="button"
                key={s}
                aria-pressed={split === s}
                disabled={busy || Boolean(lease)}
                onClick={() => { if (split !== s) { setItems([]); setSplit(s); setOffset(0); clearEditor(); setError(''); setNotice('') } }}
              >
                {s === 'test' && <Lock size={13} />} {s}
              </button>
            ))}
          </div>

          {split === 'test' && !useHeldOut ? (
            <div className="rv-lock">
              <ShieldAlert size={24} />
              <strong>تقسيم Test محمي ومعزول</strong>
              {taxonomy?.held_out_enabled ? (
                <>
                  <p>الخادم يسمح بمراجعة Test لأمين البيانات فقط. فعّل الإقرار التالي لعرض سجلات Test المعزولة.</p>
                  <label className="rv-check">
                    <input type="checkbox" checked={heldOutConfirm} onChange={(e) => setHeldOutConfirm(e.target.checked)} />
                    <span>أؤكد أنني مراجع مخوّل لـTest ولن أستخدمه لضبط النماذج</span>
                  </label>
                </>
              ) : (
                <p>عرض ومراجعة سجلات Test مغلقان افتراضيًا لحمايته. يقتصر الوصول على التشغيل المصرّح به عبر <code>ALLOW_HELD_OUT_REVIEW=1</code>.</p>
              )}
            </div>
          ) : (
            <>
              <div className="rv-filters">
                <input
                  type="search"
                  dir="ltr"
                  value={search}
                  onChange={(e) => { setSearch(e.target.value); setOffset(0) }}
                  placeholder="Filter ID or group..."
                />
                <select value={stateFilter} onChange={(e) => { setStateFilter(e.target.value); setOffset(0) }}>
                  <option value="">كل الحالات</option>
                  {Object.entries(stateLabels).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                </select>
              </div>
              {split !== 'test' && (
                <button type="button" disabled={busy || Boolean(lease) || !reviewer.trim()} onClick={() => void openRecord()}>
                  حجز التالي المتاح ضمن الفلتر
                </button>
              )}
              <small>المطابق: {queueTotal} سجل</small>
              <ul className="rv-list">
                {items.map((item) => (
                  <li key={item.id}>
                    <button
                      type="button"
                      className={selectedId === item.id ? 'active' : ''}
                      disabled={busy || Boolean(lease) || item.claimed}
                      onClick={() => void openRecord(item)}
                    >
                      <span dir="ltr">#{item.queue_position} · {item.id}</span>
                      {item.claimed && <small>محجوز</small>}
                      <small>{stateLabels[item.review_state] ?? item.review_state}</small>
                      {item.open_issue_count > 0 && <small className="rv-warn">مشكلات مفتوحة: {item.open_issue_count}</small>}
                      {item.disagreement_tasks.length > 0 && <small className="rv-warn">اختلاف: {item.disagreement_tasks.length}</small>}
                    </button>
                  </li>
                ))}
              </ul>
              <div className="rv-pager">
                <button type="button" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - pageSize))}><ChevronRight size={15} /> السابق</button>
                <span dir="ltr">{queueTotal ? `${offset + 1}-${Math.min(offset + pageSize, queueTotal)} / ${queueTotal}` : '0 / 0'}</span>
                <button type="button" disabled={offset + pageSize >= queueTotal} onClick={() => setOffset(offset + pageSize)}>التالي <ChevronLeft size={15} /></button>
              </div>
            </>
          )}
        </aside>

        <section className="nl-panel rv-editor">
          {!detail || !draft || !taxonomy ? (
            <p className="nl-hint">اختر سجلًا من الصف لبدء المراجعة البشرية المستقلة.</p>
          ) : (
            <>
              <header>
                <div>
                  <strong dir="ltr">{detail.id}</strong>
                  <small> · {detail.split} · #{detail.queue_position} · {stateLabels[detail.status.queue_state] ?? detail.status.queue_state}</small>
                </div>
                <span className="rv-badge">{detail.next_step ? `المرحلة المطلوبة: ${stepLabels[detail.next_step]}` : 'مكتمل ومعتمد Gold'}</span>
              </header>

              <div className="rv-stepper">
                {(['review_1', 'review_2', 'adjudicated', 'approved'] as const).map((step) => {
                  const done = detail.history.find((h) => h.decision === step)
                  const active = detail.next_step === step
                  return (
                    <div key={step} className={done ? 'done' : active ? 'active' : ''}>
                      <strong>{stepLabels[step]}</strong>
                      <small>{done ? done.reviewer : active ? 'المرحلة الحالية' : 'مقفلة'}</small>
                    </div>
                  )
                })}
              </div>

              {detail.blind_mode && (
                <p className="rv-blind">وضع المراجعة العمياء نشط: الوسوم المقترحة وأي مراجعة سابقة مخفية لضمان الاستقلالية الكاملة.</p>
              )}
              {isDuplicateReviewer && (
                <p className="rv-alert" role="alert"><AlertTriangle size={15} /> هذا المعرّف سبق أن راجع هذا السجل في مرحلة سابقة؛ يجب اختيار مراجع بشري مستقل.</p>
              )}

              <div className="rv-box">
                <small>النص الأصلي غير القابل للتعديل ({totalCodePoints} نقطة Unicode · فهارس Python <code>[start, end)</code>)</small>
                <div ref={sourceRef} className="rv-source" dir="auto">{detail.immutable_record.text}</div>
                <small dir="ltr">source: {detail.provenance.source} · group: {detail.group} · snapshot: {detail.snapshot.slice(0, 12)}…</small>
              </div>

              {detail.comparison_reviews && (
                <div className="rv-box rv-diff">
                  <h3>مقارنة المراجعتين للتحكيم</h3>
                  <p className="nl-hint">
                    {detail.status.disagreement_tasks.length
                      ? `المهام المختلف عليها: ${detail.status.disagreement_tasks.join('، ')}`
                      : 'المراجعتان متفقتان في جميع الأبعاد؛ يرجى التحقق والتوقيع كمرحلة تحكيم.'}
                  </p>
                  <div className="rv-diff-actions">
                    <button type="button" onClick={() => applyComparisonDraft('review_1')}>تحميل مسودة المراجعة 1 ({detail.comparison_reviews.review_1.reviewer})</button>
                    <button type="button" onClick={() => applyComparisonDraft('review_2')}>تحميل مسودة المراجعة 2 ({detail.comparison_reviews.review_2.reviewer})</button>
                  </div>
                </div>
              )}

              {readOnlyPayload && (
                <p className="rv-blind">الحمولة في هذه المرحلة مقفلة لتطابق قرار التحكيم حرفيًا دون أي تعديل.</p>
              )}

              <fieldset disabled={readOnlyPayload || busy} className="rv-fieldset">
                <legend>المقاطع والنوايا والأفعال الحوارية ({draft.segments.length})</legend>
                <div className="rv-row-actions">
                  <button type="button" onClick={() => addSegment(true)}><Plus size={14} /> إضافة مقطع من التحديد</button>
                  <button type="button" onClick={() => addSegment(false)}><Plus size={14} /> إضافة مقطع يدوي</button>
                </div>
                {draft.segments.map((seg, i) => (
                  <div key={i} className="rv-item">
                    <input dir="ltr" value={seg.segment_id} onChange={(e) => {
                      const next = [...draft.segments]; next[i] = { ...seg, segment_id: e.target.value }; setDraft({ ...draft, segments: next })
                    }} placeholder="segment_id" />
                    <input type="number" min={0} value={seg.start} onChange={(e) => {
                      const next = [...draft.segments]; next[i] = { ...seg, start: Number(e.target.value) }; setDraft({ ...draft, segments: next })
                    }} aria-label="segment start" />
                    <input type="number" min={1} value={seg.end} onChange={(e) => {
                      const next = [...draft.segments]; next[i] = { ...seg, end: Number(e.target.value) }; setDraft({ ...draft, segments: next })
                    }} aria-label="segment end" />
                    <select value={seg.intent} onChange={(e) => {
                      const next = [...draft.segments]; next[i] = { ...seg, intent: e.target.value }; setDraft({ ...draft, segments: next })
                    }} aria-label="segment intent">
                      <option value="">—</option>{taxonomy.intents.map((v) => <option key={v} value={v}>{v}</option>)}
                    </select>
                    <select value={seg.dialogue_act} onChange={(e) => {
                      const next = [...draft.segments]; next[i] = { ...seg, dialogue_act: e.target.value }; setDraft({ ...draft, segments: next })
                    }} aria-label="segment dialogue act">
                      <option value="">—</option>{taxonomy.dialogue_acts.map((v) => <option key={v} value={v}>{v}</option>)}
                    </select>
                    <button type="button" aria-label="حذف مقطع" onClick={() => setDraft({ ...draft, segments: draft.segments.filter((_, idx) => idx !== i) })}><Trash2 size={14} /></button>
                    <small className="rv-quote" dir="auto">{sliceCodePoints(detail.immutable_record.text, seg.start, seg.end) || '⚠ نطاق غير صالح'}</small>
                  </div>
                ))}
              </fieldset>

              <fieldset disabled={readOnlyPayload || busy} className="rv-fieldset">
                <legend>الكيانات الثمانية والملكية ({draft.slots.length})</legend>
                <div className="rv-row-actions">
                  <button type="button" onClick={() => addSlot(true)}><Plus size={14} /> إضافة كيان من التحديد</button>
                  <button type="button" onClick={() => addSlot(false)}><Plus size={14} /> إضافة كيان يدوي</button>
                </div>
                {draft.slots.map((slot, i) => (
                  <div key={i} className="rv-item">
                    <input dir="ltr" value={slot.slot_id} onChange={(e) => {
                      const next = [...draft.slots]; next[i] = { ...slot, slot_id: e.target.value }; setDraft({ ...draft, slots: next })
                    }} placeholder="slot_id" />
                    <select value={slot.name} onChange={(e) => {
                      const next = [...draft.slots]; next[i] = { ...slot, name: e.target.value }; setDraft({ ...draft, slots: next })
                    }} aria-label="slot type">
                      <option value="">—</option>{taxonomy.slot_types.map((v) => <option key={v} value={v}>{v}</option>)}
                    </select>
                    <input type="number" min={0} value={slot.start} onChange={(e) => {
                      const start = Number(e.target.value)
                      const next = [...draft.slots]
                      next[i] = { ...slot, start, value: sliceCodePoints(detail.immutable_record.text, start, slot.end) }
                      setDraft({ ...draft, slots: next })
                    }} aria-label="slot start" />
                    <input type="number" min={1} value={slot.end} onChange={(e) => {
                      const end = Number(e.target.value)
                      const next = [...draft.slots]
                      next[i] = { ...slot, end, value: sliceCodePoints(detail.immutable_record.text, slot.start, end) }
                      setDraft({ ...draft, slots: next })
                    }} aria-label="slot end" />
                    <select value={slot.segment_id ?? ''} onChange={(e) => {
                      const next = [...draft.slots]; next[i] = { ...slot, segment_id: e.target.value || null }; setDraft({ ...draft, slots: next })
                    }} aria-label="slot ownership">
                      <option value="">null (مشترك / غير محسوم)</option>
                      {draft.segments.map((s) => <option key={s.segment_id} value={s.segment_id}>{s.segment_id}</option>)}
                    </select>
                    <button type="button" aria-label="حذف كيان" onClick={() => setDraft({ ...draft, slots: draft.slots.filter((_, idx) => idx !== i) })}><Trash2 size={14} /></button>
                    <small className="rv-quote" dir="auto">{slot.value || '⚠ نطاق غير صالح'}</small>
                  </div>
                ))}
              </fieldset>

              <fieldset disabled={readOnlyPayload || busy} className="rv-fieldset">
                <legend>علاقات المقارنة (`compare_paths`: {draft.comparisons.length})</legend>
                <div className="rv-row-actions">
                  <button type="button" onClick={addComparison}><Plus size={14} /> إضافة علاقة مقارنة</button>
                </div>
                {draft.comparisons.map((cmp, ci) => (
                  <div key={ci} className="rv-item rv-cmp">
                    <input dir="ltr" value={cmp.comparison_id} onChange={(e) => {
                      const next = [...draft.comparisons]; next[ci] = { ...cmp, comparison_id: e.target.value }; setDraft({ ...draft, comparisons: next })
                    }} />
                    <select value={cmp.segment_id} onChange={(e) => {
                      const next = [...draft.comparisons]; next[ci] = { ...cmp, segment_id: e.target.value }; setDraft({ ...draft, comparisons: next })
                    }}>
                      <option value="">—</option>{draft.segments.map((s) => <option key={s.segment_id} value={s.segment_id}>{s.segment_id} ({s.intent})</option>)}
                    </select>
                    <button type="button" onClick={() => {
                      const next = [...draft.comparisons]
                      next[ci] = {
                        ...cmp,
                        participants: [
                          ...cmp.participants,
                          { participant_id: `p${cmp.participants.length + 1}`, entity_type: '', entity_value: '', slot_id: '' },
                        ],
                      }
                      setDraft({ ...draft, comparisons: next })
                    }}><Plus size={13} /> مشارك</button>
                    <button type="button" onClick={() => setDraft({ ...draft, comparisons: draft.comparisons.filter((_, idx) => idx !== ci) })}><Trash2 size={14} /></button>
                    {cmp.participants.map((p, pi) => (
                      <div key={pi} className="rv-sub">
                        <input dir="ltr" value={p.participant_id} onChange={(e) => {
                          const next = [...draft.comparisons]; const ps = [...cmp.participants]
                          ps[pi] = { ...p, participant_id: e.target.value }; next[ci] = { ...cmp, participants: ps }; setDraft({ ...draft, comparisons: next })
                        }} />
                        <select value={p.entity_type} onChange={(e) => {
                          const next = [...draft.comparisons]; const ps = [...cmp.participants]
                          ps[pi] = { ...p, entity_type: e.target.value }; next[ci] = { ...cmp, participants: ps }; setDraft({ ...draft, comparisons: next })
                        }}>
                          <option value="">—</option>{taxonomy.comparison_entity_types.map((v) => <option key={v} value={v}>{v}</option>)}
                        </select>
                        <select value={p.slot_id} onChange={(e) => {
                          const target = draft.slots.find((s) => s.slot_id === e.target.value)
                          const next = [...draft.comparisons]; const ps = [...cmp.participants]
                          ps[pi] = { ...p, slot_id: e.target.value, entity_value: target?.value || '' }
                          next[ci] = { ...cmp, participants: ps }; setDraft({ ...draft, comparisons: next })
                        }}>
                          <option value="">—</option>{draft.slots.map((s) => <option key={s.slot_id} value={s.slot_id}>{s.slot_id}: {s.value}</option>)}
                        </select>
                        <button type="button" onClick={() => {
                          const next = [...draft.comparisons]
                          next[ci] = { ...cmp, participants: cmp.participants.filter((_, idx) => idx !== pi) }
                          setDraft({ ...draft, comparisons: next })
                        }}><Trash2 size={13} /></button>
                      </div>
                    ))}
                  </div>
                ))}
              </fieldset>

              <fieldset disabled={readOnlyPayload || busy} className="rv-fieldset">
                <legend>المشاعر (Multi-label) وأدلتها النصية</legend>
                <div className="rv-pills">
                  {taxonomy.emotions.map((label) => (
                    <button type="button" key={label} aria-pressed={draft.emotion.includes(label)} onClick={() => toggleEmotion(label)}>{label}</button>
                  ))}
                </div>
                {draft.emotion.some((e) => !exclusiveEmotions.has(e)) && (
                  <>
                    <div className="rv-row-actions">
                      <button type="button" onClick={() => addEvidence()}><Plus size={14} /> إضافة دليل شعوري من التحديد</button>
                    </div>
                    {evidence.map((ev, i) => (
                      <div key={i} className="rv-item">
                        <select value={ev.label} onChange={(e) => {
                          const next = [...evidence]; next[i] = { ...ev, label: e.target.value }; setEvidence(next)
                        }}>
                          <option value="">—</option>{draft.emotion.filter((e) => !exclusiveEmotions.has(e)).map((v) => <option key={v} value={v}>{v}</option>)}
                        </select>
                        <input type="number" min={0} value={ev.start} onChange={(e) => {
                          const start = Number(e.target.value)
                          const next = [...evidence]
                          next[i] = { ...ev, start, quote: sliceCodePoints(detail.immutable_record.text, start, ev.end) }
                          setEvidence(next)
                        }} />
                        <input type="number" min={1} value={ev.end} onChange={(e) => {
                          const end = Number(e.target.value)
                          const next = [...evidence]
                          next[i] = { ...ev, end, quote: sliceCodePoints(detail.immutable_record.text, ev.start, end) }
                          setEvidence(next)
                        }} />
                        <button type="button" onClick={() => setEvidence(evidence.filter((_, idx) => idx !== i))}><Trash2 size={14} /></button>
                        <small className="rv-quote" dir="auto">{ev.quote || '⚠ نطاق غير صالح'}</small>
                      </div>
                    ))}
                  </>
                )}
              </fieldset>

              <fieldset disabled={readOnlyPayload || busy} className="rv-fieldset rv-axes">
                <legend>اللغة واللهجة والخط والإملاء</legend>
                <label><span>Language</span><select value={draft.language} onChange={(e) => setDraft({ ...draft, language: e.target.value })}><option value="">—</option>{taxonomy.languages.map((v) => <option key={v} value={v}>{v}</option>)}</select></label>
                <label><span>Dialect</span><select value={draft.dialect} onChange={(e) => setDraft({ ...draft, dialect: e.target.value })}><option value="">—</option>{taxonomy.dialects.map((v) => <option key={v} value={v}>{v}</option>)}</select></label>
                <label><span>Script Style</span><select value={draft.script_style} onChange={(e) => setDraft({ ...draft, script_style: e.target.value })}><option value="">—</option>{taxonomy.script_styles.map((v) => <option key={v} value={v}>{v}</option>)}</select></label>
                <label><span>Orthography</span><select value={draft.orthography} onChange={(e) => setDraft({ ...draft, orthography: e.target.value })}><option value="">—</option>{taxonomy.orthographies.map((v) => <option key={v} value={v}>{v}</option>)}</select></label>
              </fieldset>

              <fieldset disabled={busy || detail.next_step === null} className="rv-fieldset">
                <legend>المشكلات غير المحسومة (Unresolved Issues — لا يُحذف السجل)</legend>
                <div className="rv-row-actions">
                  <button type="button" onClick={() => setIssues([...issues, { task: 'general', description: '', status: 'open' }])}><Plus size={14} /> تسجيل مشكلة</button>
                </div>
                {issues.map((issue, i) => (
                  <div key={i} className="rv-item rv-issue">
                    <select value={issue.task} onChange={(e) => {
                      const next = [...issues]; next[i] = { ...issue, task: e.target.value }; setIssues(next)
                    }}>
                      {taxonomy.dimensions.map((d) => <option key={d} value={d}>{d}</option>)}
                    </select>
                    <input dir="auto" value={issue.description} onChange={(e) => {
                      const next = [...issues]; next[i] = { ...issue, description: e.target.value }; setIssues(next)
                    }} placeholder="وصف المشكلة أو الغموض..." />
                    <select value={issue.status} onChange={(e) => {
                      const next = [...issues]; next[i] = { ...issue, status: e.target.value as 'open' | 'resolved' }; setIssues(next)
                    }}>
                      <option value="open">open (يمنع الاعتماد)</option>
                      <option value="resolved">resolved</option>
                    </select>
                    <button type="button" onClick={() => setIssues(issues.filter((_, idx) => idx !== i))}><Trash2 size={14} /></button>
                  </div>
                ))}
                <label className="rv-reason">
                  <span>سبب / ملاحظة القرار (إلزامي)</span>
                  <textarea rows={2} value={reason} onChange={(e) => setReason(e.target.value)} placeholder="وضّح أساس القرار أو نقاط التحكيم..." />
                </label>
              </fieldset>

              {detail.next_step && detail.status.queue_state !== 'blocked_unresolved' && (
                <footer>
                  {detail.next_step === 'approved' && hasOpenIssues && (
                    <small className="rv-warn">لا يمكن الاعتماد النهائي مع وجود مشكلات مفتوحة.</small>
                  )}
                  <button
                    type="button"
                    className="nl-submit"
                    disabled={busy || expired || !reviewer.trim() || !reason.trim() || isDuplicateReviewer}
                    onClick={() => void submitDecision()}
                  >
                    إرسال {stepLabels[detail.next_step]} عبر review.py
                  </button>
                </footer>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  )
}
