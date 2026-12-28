import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiError, compare, getEvidence, getHealth, predict, projectOriginalSlots } from './api'

afterEach(() => vi.unstubAllGlobals())

function response(data: unknown, status = 200) {
  return new Response(JSON.stringify(data), { status, headers: { 'Content-Type': 'application/json' } })
}

describe('backend API', () => {
  it('uses the health and prediction endpoints and preserves Python character offsets', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(response({ status: 'ready', device: 'cpu', disclaimer: 'experimental' }))
      .mockResolvedValueOnce(response({
        normalized_text: '🎓 هندسة',
        intent: 'ask_major_courses',
        slots: [{ name: 'major', value: 'هندسة', start: 2, end: 7 }],
        disclaimer: 'experimental',
      }))
    vi.stubGlobal('fetch', fetchMock)
    expect((await getHealth()).status).toBe('ready')
    const result = await predict('🎓 هندسة')
    expect(result.slots[0]?.value).toBe('هندسة')
    expect(fetchMock).toHaveBeenNthCalledWith(1, '/api/health', undefined)
    expect(fetchMock).toHaveBeenNthCalledWith(2, '/api/predict', expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({ text: '🎓 هندسة' }),
    }))
  })

  it('rejects invalid slot offsets rather than presenting incorrect entities', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response({
      normalized_text: 'هندسة',
      intent: 'ask_major_courses',
      slots: [{ name: 'major', value: 'طب', start: 0, end: 2 }],
      disclaimer: 'experimental',
    })))
    await expect(predict('هندسة')).rejects.toThrow('تعذّر التحقق')
  })

  it('surfaces validation and connection failures', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(response({ detail: 'too long' }, 422))
      .mockRejectedValueOnce(new TypeError('network'))
    vi.stubGlobal('fetch', fetchMock)
    await expect(predict('long')).rejects.toMatchObject({ status: 422 })
    await expect(getHealth()).rejects.toBeInstanceOf(ApiError)
  })

  it('checks comparison input, per-model results and partial errors', async () => {
    const payload = {
      normalized_text: '🎓 هندسة', disclaimer: 'experimental',
      results: [
        { model: 'arabert', status: 'success', latency_ms: 2, error: null, prediction: {
          normalized_text: '🎓 هندسة', intent: 'ask_major_courses',
          slots: [{ name: 'major', value: 'هندسة', start: 2, end: 7 }], disclaimer: 'experimental',
        } },
        { model: 'qwen', status: 'error', latency_ms: 40, prediction: null,
          error: { code: 'invalid_response', message: 'invalid' } },
      ],
    }
    const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(response(payload)))
    vi.stubGlobal('fetch', fetchMock)
    const result = await compare('🎓 هندسة', 'both')
    expect(result.results[0]?.status).toBe('success')
    expect(result.results[1]?.status).toBe('error')
    expect(fetchMock).toHaveBeenCalledWith('/api/compare', expect.objectContaining({
      body: JSON.stringify({ text: '🎓 هندسة', model: 'both' }),
    }))
    await expect(compare('🎓 هندسة', 'arabert')).rejects.toThrow('غير متطابقة')
  })

  it('validates original Unicode offsets returned by the projection endpoint', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(response({ slots: [{ start: 4, end: 9, value: 'هندسة' }] }))
      .mockResolvedValueOnce(response({ slots: [{ start: 1, end: 6, value: 'هندسة' }] }))
    vi.stubGlobal('fetch', fetchMock)
    const slots = [{ name: 'major', value: 'هندسة', start: 2, end: 7 }]
    expect(await projectOriginalSlots('🎓   هندسة', '🎓 هندسة', slots)).toEqual([
      { start: 4, end: 9, value: 'هندسة' },
    ])
    await expect(projectOriginalSlots('🎓   هندسة', '🎓 هندسة', slots)).rejects.toThrow('تعذّر التحقق')
  })

  it('rejects an incomplete evaluation report rather than displaying metrics', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response({
      report_id: 'report', report_source: 'report.json', manifest_source: 'manifest.json',
      validation_sha256: 'hash', record_count: 251, systems: {}, distributions: {},
    })))
    await expect(getEvidence()).rejects.toThrow('تقرير التقييم المسجل غير صالح')
  })
})
