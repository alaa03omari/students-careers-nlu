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
