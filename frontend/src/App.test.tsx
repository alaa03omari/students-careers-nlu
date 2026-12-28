import { cleanup, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import * as api from './api'

vi.mock('./api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./api')>()
  return { ...actual, getHealth: vi.fn(), compare: vi.fn(), getEvidence: vi.fn(), projectOriginalSlots: vi.fn() }
})

beforeEach(() => {
  vi.resetAllMocks()
  vi.mocked(api.getHealth).mockResolvedValue({ status: 'ready', device: 'cpu', disclaimer: 'experimental' })
  vi.mocked(api.getEvidence).mockRejectedValue(new api.ApiError(503, 'unavailable'))
  vi.mocked(api.projectOriginalSlots).mockResolvedValue([null])
})
afterEach(cleanup)

describe('analysis workspace', () => {
  it('shows the empty state and submits the selected example to the backend', async () => {
    const user = userEvent.setup()
    vi.mocked(api.compare).mockResolvedValue({
      normalized_text: 'بدي اعرف هندسة البرمجيات', disclaimer: 'experimental source disclaimer',
      results: [{ model: 'arabert', status: 'success', latency_ms: 12, error: null, prediction: {
        normalized_text: 'بدي اعرف هندسة البرمجيات',
        intent: 'ask_major_courses',
        slots: [{ name: 'major', value: 'هندسة البرمجيات', start: 10, end: 25 }],
        disclaimer: 'experimental source disclaimer',
      } }],
    })
    render(<App />)
    expect(screen.getByText('كل سؤال يحمل معنى')).toBeTruthy()
    expect(await screen.findByText('الخدمة متصلة')).toBeTruthy()
    await user.click(screen.getByRole('button', { name: /جرّب سؤالًا جاهزًا/ }))
    const input = screen.getByRole('textbox', { name: 'نص السؤال' }) as HTMLTextAreaElement
    const submitted = input.value
    expect(submitted).toContain('هندسة البرمجيات')
    await user.click(screen.getByRole('button', { name: /حلّل السؤال/ }))
    await waitFor(() => expect(api.compare).toHaveBeenCalledWith(submitted, 'arabert'))
    expect(await screen.findByText('مواد التخصص')).toBeTruthy()
    expect(screen.getByText('هندسة البرمجيات')).toBeTruthy()
    expect(screen.getByText(submitted, { selector: 'p' })).toBeTruthy()
    expect(screen.getByText('بدي اعرف هندسة البرمجيات')).toBeTruthy()
    expect(screen.getByText('نتيجة تجريبية وليست مراجَعة بشريًا')).toBeTruthy()
  })

  it('shows loading and a truthful error when the request fails', async () => {
    const user = userEvent.setup()
    let reject!: (error: Error) => void
    vi.mocked(api.compare).mockReturnValue(new Promise((_, rejectPromise) => { reject = rejectPromise }))
    render(<App />)
    await user.type(screen.getByRole('textbox', { name: 'نص السؤال' }), 'سؤال')
    await user.click(screen.getByRole('button', { name: /حلّل السؤال/ }))
    expect(screen.getByText('نحلّل السؤال الآن')).toBeTruthy()
    reject(new api.ApiError(0, 'تعذّر الاتصال بالخدمة.'))
    expect((await screen.findByRole('alert')).textContent).toContain('تعذّر الاتصال بالخدمة.')
    expect(screen.getByText('الخدمة غير متصلة')).toBeTruthy()
  })

  it('renders a genuine empty-entities result', async () => {
    const user = userEvent.setup()
    vi.mocked(api.compare).mockResolvedValue({
      normalized_text: 'مرحبا', disclaimer: 'experimental',
      results: [{ model: 'arabert', status: 'success', latency_ms: 9, error: null, prediction: {
        normalized_text: 'مرحبا', intent: 'out_of_scope', slots: [], disclaimer: 'experimental',
      } }],
    })
    render(<App />)
    await user.type(screen.getByRole('textbox', { name: 'نص السؤال' }), 'مرحبا')
    await user.click(screen.getByRole('button', { name: /حلّل السؤال/ }))
    expect(await screen.findByText('لم يتعرّف النموذج على كيانات في هذا السؤال.')).toBeTruthy()
  })

  it('rechecks service health after a server error', async () => {
    const user = userEvent.setup()
    vi.mocked(api.getHealth)
      .mockResolvedValueOnce({ status: 'ready', device: 'cpu', disclaimer: 'experimental' })
      .mockRejectedValueOnce(new api.ApiError(0, 'offline'))
    vi.mocked(api.compare).mockRejectedValue(new api.ApiError(500, 'فشل التحليل'))
    render(<App />)
    expect(await screen.findByText('الخدمة متصلة')).toBeTruthy()
    await user.type(screen.getByRole('textbox', { name: 'نص السؤال' }), 'سؤال')
    await user.click(screen.getByRole('button', { name: /حلّل السؤال/ }))
    expect(await screen.findByText('الخدمة غير متصلة')).toBeTruthy()
  })

  it('displays both live predictions, latency and disagreement', async () => {
    const user = userEvent.setup()
    const prediction = {
      normalized_text: 'هندسة', intent: 'ask_salary',
      slots: [{ name: 'major', value: 'هندسة', start: 0, end: 5 }], disclaimer: 'experimental',
    }
    vi.mocked(api.compare).mockResolvedValue({
      normalized_text: 'هندسة', disclaimer: 'experimental',
      results: [
        { model: 'arabert', status: 'success', latency_ms: 10, prediction, error: null },
        { model: 'qwen', status: 'success', latency_ms: 1200, error: null,
          prediction: { ...prediction, intent: 'ask_major_courses', slots: [] } },
      ],
    })
    render(<App />)
    await user.click(screen.getByRole('radio', { name: 'مقارنة النموذجين' }))
    await user.type(screen.getByRole('textbox', { name: 'نص السؤال' }), 'هندسة')
    await user.click(screen.getByRole('button', { name: /حلّل السؤال/ }))
    expect(await screen.findByText('النية: مختلفة')).toBeTruthy()
    expect(screen.getByText('الكيانات: مختلفة')).toBeTruthy()
    expect(screen.getByText('10.0 ms')).toBeTruthy()
    expect(screen.getByText('1200.0 ms')).toBeTruthy()
    expect(api.compare).toHaveBeenCalledWith('هندسة', 'both')
    expect(screen.getByText('هندسة', { selector: 'strong' }).closest('.entity')?.className).toContain('entity-different')
  })

  it('retains the successful model when Qwen fails', async () => {
    const user = userEvent.setup()
    vi.mocked(api.compare).mockResolvedValue({
      normalized_text: 'مرحبا', disclaimer: 'experimental',
      results: [
        { model: 'arabert', status: 'success', latency_ms: 1, error: null,
          prediction: { normalized_text: 'مرحبا', intent: 'out_of_scope', slots: [], disclaimer: 'experimental' } },
        { model: 'qwen', status: 'error', latency_ms: 2, prediction: null,
          error: { code: 'invalid_response', message: 'invalid' } },
      ],
    })
    render(<App />)
    await user.click(screen.getByRole('radio', { name: 'مقارنة النموذجين' }))
    await user.type(screen.getByRole('textbox', { name: 'نص السؤال' }), 'مرحبا')
    await user.click(screen.getByRole('button', { name: /حلّل السؤال/ }))
    expect(await screen.findByText('خارج نطاق الدراسة والعمل')).toBeTruthy()
    expect(screen.getByText('المقارنة غير مكتملة؛ تحقّق من حالة كل نموذج.')).toBeTruthy()
    expect(screen.getByRole('alert').textContent).toContain('نتيجة غير صالحة')
    expect(screen.queryByText('النية: متفقة')).toBeNull()
  })

  it('displays verified original spans and clears old results when input changes', async () => {
    const user = userEvent.setup()
    vi.mocked(api.compare).mockResolvedValue({
      normalized_text: '🎓 هندسة', disclaimer: 'experimental',
      results: [{ model: 'arabert', status: 'success', latency_ms: 2, error: null, prediction: {
        normalized_text: '🎓 هندسة', intent: 'ask_major_courses',
        slots: [{ name: 'major', value: 'هندسة', start: 2, end: 7 }], disclaimer: 'experimental',
      } }],
    })
    vi.mocked(api.projectOriginalSlots).mockResolvedValue([{ value: 'هندسة', start: 4, end: 9 }])
    render(<App />)
    const input = screen.getByRole('textbox', { name: 'نص السؤال' })
    await user.type(input, '🎓   هندسة')
    await user.click(screen.getByRole('button', { name: /حلّل السؤال/ }))
    expect(await screen.findByText('normalized [2, 7)')).toBeTruthy()
    expect(screen.getByText('[4, 9)')).toBeTruthy()
    await user.type(input, '؟')
    expect(screen.queryByText('normalized [2, 7)')).toBeNull()
  })

  it('keeps normalized slots and explains when original projection fails', async () => {
    const user = userEvent.setup()
    vi.mocked(api.compare).mockResolvedValue({
      normalized_text: 'هندسة', disclaimer: 'experimental',
      results: [{ model: 'arabert', status: 'success', latency_ms: 2, error: null, prediction: {
        normalized_text: 'هندسة', intent: 'ask_major_courses',
        slots: [{ name: 'major', value: 'هندسة', start: 0, end: 5 }], disclaimer: 'experimental',
      } }],
    })
    vi.mocked(api.projectOriginalSlots).mockRejectedValue(new api.ApiError(503, 'unavailable'))
    render(<App />)
    await user.type(screen.getByRole('textbox', { name: 'نص السؤال' }), 'هندسة')
    await user.click(screen.getByRole('button', { name: /حلّل السؤال/ }))
    expect(await screen.findByText('normalized [0, 5)')).toBeTruthy()
    expect(screen.getByText('موضع النص الأصلي غير متاح بثقة')).toBeTruthy()
    expect(screen.getByText(/تعذّر الاتصال بخدمة ربط حدود النص الأصلي/)).toBeTruthy()
  })

  it('distinguishes unavailable held-out evaluation from historical evidence', async () => {
    const metrics = {
      intent_accuracy: 0.5, slot_precision: 0.4, slot_recall: 0.3, slot_f1: 0.34,
      full_message_accuracy: 0.2, oos_recall: 0.1, latency_p50_ms: 5, latency_p95_ms: 10,
      failure_count: 2, slot_counts: { true_positives: 2, false_positives: 3, false_negatives: 4 },
    }
    const distribution = { count: 2, intent: { out_of_scope: 2 }, language: { arabizi: 2 } }
    vi.mocked(api.getEvidence).mockResolvedValue({
      report_id: 'historical-report', report_source: 'report.json', manifest_source: 'manifest.json',
      validation_sha256: 'hash', record_count: 2, arabert_device: 'cpu',
      systems: { arabert: metrics, qwen_zero_shot: metrics },
      distributions: { train: distribution, validation: distribution, test: distribution },
    })
    render(<App />)
    expect(screen.getByText('Held-out human test: Not evaluated')).toBeTruthy()
    expect(await screen.findByText('historical-report')).toBeTruthy()
    expect(screen.getByText(/لا الحدود الدقيقة/)).toBeTruthy()
    expect(screen.getAllByText('50.00%')).toHaveLength(2)
    expect(screen.getByText(/ليست نتائج حية/)).toBeTruthy()
  })
})
