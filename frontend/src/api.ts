export type Slot = {
  name: string
  value: string
  start: number
  end: number
}

export type Prediction = {
  normalized_text: string
  intent: string
  slots: Slot[]
  disclaimer: string
}

export type Health = {
  status: string
  device: string
  disclaimer: string
}

export type Model = 'arabert' | 'qwen'
export type ModelSelection = Model | 'both'
export type ModelResult =
  | { model: Model; status: 'success'; latency_ms: number; prediction: Prediction; error: null }
  | { model: Model; status: 'error'; latency_ms: number; prediction: null; error: { code: string; message: string } }

export type Comparison = {
  normalized_text: string
  results: ModelResult[]
  disclaimer: string
}

export type OriginalSlot = { start: number; end: number; value: string }

export type EvidenceMetrics = {
  intent_accuracy: number
  slot_precision: number | null
  slot_recall: number | null
  slot_f1: number | null
  full_message_accuracy: number
  oos_recall: number | null
  latency_p50_ms: number
  latency_p95_ms: number
  failure_count: number
  slot_counts: { true_positives: number; false_positives: number; false_negatives: number }
}

export type Distribution = { count: number; intent: Record<string, number>; language: Record<string, number> }
export type Evidence = {
  report_id: string
  report_source: string
  manifest_source: string
  validation_sha256: string
  record_count: number
  arabert_device: string
  systems: { arabert: EvidenceMetrics; qwen_zero_shot: EvidenceMetrics }
  distributions: { train: Distribution; validation: Distribution; test: Distribution }
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message)
  }
}

const apiBase = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

async function request(path: string, init?: RequestInit): Promise<unknown> {
  let response: Response
  try {
    response = await fetch(`${apiBase}${path}`, init)
  } catch (error) {
    if (error instanceof Error && error.name === 'AbortError') throw error
    throw new ApiError(0, 'تعذّر الاتصال بالخدمة. تأكد من تشغيل الخادم ثم حاول مجددًا.')
  }
  if (!response.ok) {
    if (response.status === 422) {
      throw new ApiError(422, 'تعذّر تحليل النص. تأكد من أنه غير فارغ ولا يتجاوز 128 رمزًا بعد تقسيمه.')
    }
    throw new ApiError(response.status, 'تعذّر إكمال التحليل الآن. حاول مجددًا بعد قليل.')
  }
  try {
    return await response.json()
  } catch {
    throw new ApiError(response.status, 'استجابة الخدمة غير صالحة. حاول مجددًا.')
  }
}

export async function getHealth(signal?: AbortSignal): Promise<Health> {
  const value = await request('/health', signal ? { signal } : undefined)
  if (
    !isObject(value) || typeof value.status !== 'string' ||
    typeof value.device !== 'string' || typeof value.disclaimer !== 'string'
  ) {
    throw new ApiError(200, 'استجابة حالة الخدمة غير صالحة.')
  }
  return { status: value.status, device: value.device, disclaimer: value.disclaimer }
}

function parsePrediction(value: unknown): Prediction {
  if (
    !isObject(value) || typeof value.normalized_text !== 'string' ||
    typeof value.intent !== 'string' || typeof value.disclaimer !== 'string' ||
    !Array.isArray(value.slots)
  ) {
    throw new ApiError(200, 'استجابة التحليل غير صالحة. حاول مجددًا.')
  }
  const characters = Array.from(value.normalized_text)
  const slots: Slot[] = value.slots.map((slot: unknown) => {
    if (
      !isObject(slot) || typeof slot.name !== 'string' || typeof slot.value !== 'string' ||
      typeof slot.start !== 'number' || typeof slot.end !== 'number' ||
      !Number.isInteger(slot.start) || !Number.isInteger(slot.end) ||
      slot.start < 0 || slot.start >= slot.end || slot.end > characters.length ||
      characters.slice(slot.start, slot.end).join('') !== slot.value
    ) {
      throw new ApiError(200, 'تعذّر التحقق من تفاصيل الكيانات في الاستجابة.')
    }
    return { name: slot.name, value: slot.value, start: slot.start, end: slot.end }
  })
  return {
    normalized_text: value.normalized_text,
    intent: value.intent,
    slots,
    disclaimer: value.disclaimer,
  }
}

export async function predict(text: string): Promise<Prediction> {
  const value = await request('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  })
  return parsePrediction(value)
}

export async function projectOriginalSlots(
  text: string, normalizedText: string, slots: Slot[],
): Promise<(OriginalSlot | null)[]> {
  const value = await request('/project-slots', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, normalized_text: normalizedText, slots }),
  })
  if (!isObject(value) || !Array.isArray(value.slots) || value.slots.length !== slots.length) {
    throw new ApiError(200, 'تعذّر التحقق من مواقع الكيانات في النص الأصلي.')
  }
  const characters = Array.from(text)
  return value.slots.map((slot: unknown) => {
    if (slot === null) return null
    if (
      !isObject(slot) || typeof slot.start !== 'number' || typeof slot.end !== 'number' ||
      typeof slot.value !== 'string' || !Number.isInteger(slot.start) || !Number.isInteger(slot.end) ||
      slot.start < 0 || slot.start >= slot.end || slot.end > characters.length ||
      characters.slice(slot.start, slot.end).join('') !== slot.value
    ) {
      throw new ApiError(200, 'تعذّر التحقق من مواقع الكيانات في النص الأصلي.')
    }
    return { start: slot.start, end: slot.end, value: slot.value }
  })
}

function isNonnegativeNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function isNullableRate(value: unknown): value is number | null {
  return value === null || (isNonnegativeNumber(value) && value <= 1)
}

function parseMetrics(value: unknown): EvidenceMetrics {
  if (
    !isObject(value) || !isNullableRate(value.intent_accuracy) || value.intent_accuracy === null ||
    !isNullableRate(value.slot_precision) || !isNullableRate(value.slot_recall) || !isNullableRate(value.slot_f1) ||
    !isNullableRate(value.full_message_accuracy) || value.full_message_accuracy === null ||
    !isNullableRate(value.oos_recall) || !isNonnegativeNumber(value.latency_p50_ms) ||
    !isNonnegativeNumber(value.latency_p95_ms) || !isNonnegativeNumber(value.failure_count) ||
    !isObject(value.slot_counts) || !isNonnegativeNumber(value.slot_counts.true_positives) ||
    !isNonnegativeNumber(value.slot_counts.false_positives) || !isNonnegativeNumber(value.slot_counts.false_negatives)
  ) throw new ApiError(200, 'تقرير التقييم المسجل غير صالح.')
  return {
    intent_accuracy: value.intent_accuracy, slot_precision: value.slot_precision,
    slot_recall: value.slot_recall, slot_f1: value.slot_f1,
    full_message_accuracy: value.full_message_accuracy, oos_recall: value.oos_recall,
    latency_p50_ms: value.latency_p50_ms, latency_p95_ms: value.latency_p95_ms,
    failure_count: value.failure_count,
    slot_counts: {
      true_positives: value.slot_counts.true_positives,
      false_positives: value.slot_counts.false_positives,
      false_negatives: value.slot_counts.false_negatives,
    },
  }
}

function parseDistribution(value: unknown): Distribution {
  if (
    !isObject(value) || !isNonnegativeNumber(value.count) ||
    !isObject(value.intent) || !isObject(value.language)
  ) throw new ApiError(200, 'توزيع البيانات المسجل غير صالح.')
  function counts(source: Record<string, unknown>): Record<string, number> {
    return Object.fromEntries(Object.entries(source).map(([key, count]) => {
      if (!isNonnegativeNumber(count)) throw new ApiError(200, 'توزيع البيانات المسجل غير صالح.')
      return [key, count]
    }))
  }
  return {
    count: value.count,
    intent: counts(value.intent),
    language: counts(value.language),
  }
}

export async function getEvidence(signal?: AbortSignal): Promise<Evidence> {
  const value = await request('/evaluation', signal ? { signal } : undefined)
  if (
    !isObject(value) || typeof value.report_id !== 'string' || typeof value.report_source !== 'string' ||
    typeof value.manifest_source !== 'string' || typeof value.validation_sha256 !== 'string' ||
    typeof value.arabert_device !== 'string' ||
    !isNonnegativeNumber(value.record_count) || !isObject(value.systems) || !isObject(value.distributions)
  ) throw new ApiError(200, 'تقرير التقييم المسجل غير صالح.')
  return {
    report_id: value.report_id, report_source: value.report_source, manifest_source: value.manifest_source,
    validation_sha256: value.validation_sha256, record_count: value.record_count, arabert_device: value.arabert_device,
    systems: { arabert: parseMetrics(value.systems.arabert), qwen_zero_shot: parseMetrics(value.systems.qwen_zero_shot) },
    distributions: {
      train: parseDistribution(value.distributions.train),
      validation: parseDistribution(value.distributions.validation),
      test: parseDistribution(value.distributions.test),
    },
  }
}

export async function compare(text: string, model: ModelSelection): Promise<Comparison> {
  const value = await request('/compare', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, model }),
  })
  if (
    !isObject(value) || typeof value.normalized_text !== 'string' ||
    typeof value.disclaimer !== 'string' || !Array.isArray(value.results)
  ) {
    throw new ApiError(200, 'استجابة المقارنة غير صالحة.')
  }
  const normalizedText = value.normalized_text
  const results: ModelResult[] = value.results.map((item: unknown) => {
    if (
      !isObject(item) || (item.model !== 'arabert' && item.model !== 'qwen') ||
      typeof item.latency_ms !== 'number' || !Number.isFinite(item.latency_ms) || item.latency_ms < 0
    ) {
      throw new ApiError(200, 'تفاصيل نتيجة النموذج غير صالحة.')
    }
    if (item.status === 'success' && item.error === null) {
      const prediction = parsePrediction(item.prediction)
      if (prediction.normalized_text !== normalizedText) {
        throw new ApiError(200, 'النص المحلّل غير متطابق بين النتائج.')
      }
      return { model: item.model, status: 'success', latency_ms: item.latency_ms, prediction, error: null }
    }
    if (
      item.status === 'error' && item.prediction === null && isObject(item.error) &&
      typeof item.error.code === 'string' && typeof item.error.message === 'string'
    ) {
      return {
        model: item.model, status: 'error', latency_ms: item.latency_ms, prediction: null,
        error: { code: item.error.code, message: item.error.message },
      }
    }
    throw new ApiError(200, 'حالة نتيجة النموذج غير صالحة.')
  })
  const expected = model === 'both' ? ['arabert', 'qwen'] : [model]
  if (results.length !== expected.length || results.some((item, index) => item.model !== expected[index])) {
    throw new ApiError(200, 'نماذج المقارنة المطلوبة غير متطابقة.')
  }
  return { normalized_text: normalizedText, results, disclaimer: value.disclaimer }
}
