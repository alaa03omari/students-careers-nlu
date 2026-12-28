import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import Review, { sliceCodePoints, utf16ToCodePoint } from './Review'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  localStorage.clear()
})

const taxonomyPayload = {
  steps: ['review_1', 'review_2', 'adjudicated', 'approved'],
  dimensions: ['segments', 'intent', 'no_task_vs_out_of_scope', 'dialogue_act', 'slots', 'slot_ownership', 'comparisons', 'emotion', 'emotion_evidence', 'language', 'dialect', 'script_style', 'orthography', 'offsets'],
  intents: ['no_task', 'out_of_scope', 'ask_tuition_fees', 'compare_paths'],
  dialogue_acts: ['statement', 'question', 'greeting', 'thanks'],
  slot_types: ['major', 'university', 'city', 'job_title', 'degree_level', 'admission_year', 'country', 'industry'],
  emotions: ['neutral', 'unknown', 'anxiety', 'excitement'],
  languages: ['arabic', 'english', 'mixed', 'other', 'unknown'],
  dialects: ['unknown', 'msa', 'egyptian', 'not_applicable'],
  script_styles: ['arabic_script', 'latin_script', 'mixed_arabic_latin', 'other', 'unknown'],
  orthographies: ['standard_arabic', 'informal_arabic', 'arabizi', 'standard_english', 'mixed', 'other', 'unknown'],
  comparison_entity_types: ['major', 'job', 'industry'],
  comparison_operations: ['compare'],
  held_out_enabled: false,
}

const emptySummary = (total: number) => ({
  total, unreviewed: total, in_review: 0, review_1_completed: 0, two_reviews_completed: 0,
  disagreement_messages: 0, needs_adjudication: 0, agreed_awaiting_signoff: 0,
  blocked_unresolved: 0, adjudicated_awaiting_approval: 0, adjudicated_total: 0, approved_gold: 0,
})

const progressPayload = {
  status: 'pending_human_review',
  held_out_enabled: false,
  test_live_included: false,
  test_aggregate_included: true,
  totals: emptySummary(2016),
  splits: {
    train: emptySummary(1411),
    validation: emptySummary(302),
    test: { ...emptySummary(303), protected: true, source: 'aggregate_report' },
  },
  recurring_issues: {
    disagreements_by_task: { segments: 0, intent: 0 },
    adjudicated_changes_vs_candidate_by_task: { segments: 0, intent: 0 },
    open_unresolved_by_task: {},
  },
}

describe('Human Annotation Review UI', () => {
  it('converts UTF-16 indices to exact Python Unicode code-point offsets with emoji', () => {
    const sample = '🎓 أدرس في جامعة اليرموك'
    const startUtf16 = sample.indexOf('جامعة')
    const startCp = utf16ToCodePoint(sample, startUtf16)
    const endCp = startCp + Array.from('جامعة اليرموك').length
    expect(startCp).toBe(10)
    expect(endCp).toBe(23)
    expect(sliceCodePoints(sample, startCp, endCp)).toBe('جامعة اليرموك')
  })

  it('shows split progress, keeps test protected, and submits blind review through review.py endpoint', async () => {
    const user = userEvent.setup()
    const recordText = 'مرحبا كم رسوم الطب؟'
    const queuePayload = {
      split: 'train',
      total: 1,
      offset: 0,
      limit: 20,
      items: [{
        queue_position: 1,
        id: 'sc-test-001',
        split: 'train',
        group: 'fam-1',
        candidate_status: 'generated_candidate',
        char_length: recordText.length,
        review_state: 'pending_review',
        review_1: { completed: false, reviewer: null, recorded_at: null, reason: null },
        review_2: { completed: false, reviewer: null, recorded_at: null, reason: null },
        adjudicated: { completed: false, reviewer: null, recorded_at: null, reason: null },
        approved: { completed: false, reviewer: null, recorded_at: null, reason: null },
        disagreement_tasks: [],
        open_issue_count: 0,
      }],
    }
    const detailPayload = {
      queue_position: 1,
      id: 'sc-test-001',
      split: 'train',
      snapshot: 'abc123snap',
      group: 'fam-1',
      candidate_status: 'generated_candidate',
      provenance: { source: 'internal' },
      immutable_record: {
        id: 'sc-test-001',
        text: recordText,
        split: 'train',
        normalized_text: 'مرحبا كم رسوم الطب؟',
        normalization_version: 'v2.0',
        schema_version: '2.0',
      },
      next_step: 'review_1',
      completed_steps: [],
      prior_reviewers: [],
      blind_mode: true,
      status: {
        queue_state: 'pending_review',
        ledger_state: 'pending_review',
        disagreement_tasks: [],
        adjudication_required: false,
        unresolved_issues: [],
        open_issue_count: 0,
        issue_tags: [],
      },
      history: [],
      comparison_reviews: null,
      locked_payload: null,
    }

    const fetcher = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.includes('/review/taxonomy')) return { ok: true, json: async () => taxonomyPayload }
      if (url.includes('/review/progress')) return { ok: true, json: async () => progressPayload }
      if (url.includes('/review/queue/train')) return { ok: true, json: async () => queuePayload }
      if (url.includes('/review/next/train') || url.endsWith('/claim')) {
        expect(JSON.parse(String(init?.body)).reviewer).toBe('sara')
        return { ok: true, json: async () => ({ claim_token: 'local-lease', record_detail: detailPayload }) }
      }
      if (url.endsWith('/release')) {
        expect(JSON.parse(String(init?.body)).claim_token).toBe('local-lease')
        return { ok: true }
      }
      if (url.includes('/review/records/train/sc-test-001/submit')) {
        const body = JSON.parse(String(init?.body))
        expect(body.claim_token).toBe('local-lease')
        expect(body.decision).toBe('review_1')
        expect(body.reviewer).toBe('sara')
        expect(body.record.text).toBe(recordText)
        expect(body.unresolved_issues).toHaveLength(1)
        return { ok: true, json: async () => ({ ok: true, next_step: 'review_2' }) }
      }
      if (url.includes('/review/records/train/sc-test-001')) return { ok: true, json: async () => detailPayload }
      throw new Error(`Unexpected fetch: ${url}`)
    })
    vi.stubGlobal('fetch', fetcher)

    render(<Review />)
    expect((await screen.findAllByText('1411')).length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('302').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('303').length).toBeGreaterThanOrEqual(1)

    // Test split stays locked when ALLOW_HELD_OUT_REVIEW is disabled.
    await user.click(screen.getByRole('button', { name: 'test' }))
    expect(await screen.findByText(/تقسيم Test محمي ومعزول/)).toBeTruthy()

    // Switch back to train and open a blind record.
    await user.click(screen.getByRole('button', { name: 'train' }))
    expect(await screen.findByText('1713')).toBeTruthy()
    const identity = screen.getByPlaceholderText('مثال: reviewer-sara') as HTMLInputElement
    await user.type(identity, 'sara')
    await user.click(await screen.findByText(/sc-test-001/))
    await screen.findByText(/تحرير الحجز/)
    expect(identity.disabled).toBe(true)
    await user.click(screen.getByText(/تحرير الحجز/))
    expect(identity.disabled).toBe(false)
    await user.click(screen.getByText(/حجز التالي المتاح/))
    expect(await screen.findByText(/وضع المراجعة العمياء نشط/)).toBeTruthy()

    // Add an unresolved issue, provide reason, and submit with the new claim.
    await user.click(screen.getByRole('button', { name: /تسجيل مشكلة/ }))
    await user.type(screen.getByPlaceholderText(/وصف المشكلة/), 'تحقق من حدود المقطع')
    await user.type(screen.getByPlaceholderText(/وضّح أساس القرار/), 'مراجعة أولية مستقلة')
    expect((screen.getByRole('combobox',{name:'Language'}) as HTMLSelectElement).value).toBe('')
    expect(screen.getByRole('button',{name:'neutral'}).getAttribute('aria-pressed')).toBe('false')
    await user.click(screen.getByRole('button', {name:/إرسال المراجعة 1 عبر review\.py/}))
    expect(await screen.findByText(/أكمل خصائص الرسالة/)).toBeTruthy()
    await user.selectOptions(screen.getByLabelText('Language'),'arabic')
    await user.selectOptions(screen.getByLabelText('Dialect'),'unknown')
    await user.selectOptions(screen.getByLabelText('Script Style'),'arabic_script')
    await user.selectOptions(screen.getByLabelText('Orthography'),'informal_arabic')
    await user.click(screen.getByRole('button',{name:'neutral'}))
    await user.click(screen.getByRole('button',{name:'إضافة مقطع يدوي'}))
    await user.selectOptions(screen.getByLabelText('segment intent'),'ask_tuition_fees')
    await user.selectOptions(screen.getByLabelText('segment dialogue act'),'question')
    await user.click(screen.getByRole('button', { name: /إرسال المراجعة 1 عبر review\.py/ }))

    expect(await screen.findByText(/تم تسجيل المرحلة/)).toBeTruthy()
    expect(screen.queryByText(/تحرير الحجز/)).toBeNull()
    expect(screen.queryByText(/وضع المراجعة العمياء نشط/)).toBeNull()
  })
})
