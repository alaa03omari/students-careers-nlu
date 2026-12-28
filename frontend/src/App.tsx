import { useCallback, useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import {
  ArrowDownLeft, ArrowLeft, ArrowUpLeft, BookOpenText, Check, ChevronLeft,
  Compass, CornerDownLeft, FileText, Info, Layers2, LoaderCircle,
  MessageSquareText, RefreshCw, ScanText, TriangleAlert,
} from 'lucide-react'
import { ApiError, compare, getHealth, projectOriginalSlots } from './api'
import type { Comparison, Model, ModelResult, ModelSelection, OriginalSlot, Prediction, Slot } from './api'
import Evaluation from './Evaluation'

const example = 'بدي أعرف شو المواد اللي بدرسها تخصص هندسة البرمجيات'

const intentNames: Record<string, string> = {
  compare_paths: 'مقارنة المسارات',
  ask_admission_score: 'الاستفسار عن معدل القبول',
  ask_salary: 'الاستفسار عن الراتب',
  ask_university_info: 'معلومات عن جامعة',
  ask_tuition_fees: 'الاستفسار عن الرسوم الدراسية',
  ask_scholarship: 'الاستفسار عن المنح الدراسية',
  ask_job_requirements: 'متطلبات الوظيفة',
  ask_career_path: 'المسار المهني',
  ask_university_location: 'موقع الجامعة',
  ask_major_courses: 'مواد التخصص',
  ask_job_opportunities: 'فرص العمل',
  out_of_scope: 'خارج نطاق الدراسة والعمل',
  no_task: 'لا توجد مهمة',
}

const slotNames: Record<string, string> = {
  major: 'التخصص',
  university: 'الجامعة',
  city: 'المدينة',
  job_title: 'المسمى الوظيفي',
  degree_level: 'الدرجة العلمية',
  admission_year: 'سنة القبول',
  country: 'الدولة',
  industry: 'القطاع',
}

type Connection = 'checking' | 'ready' | 'offline'
type Result = {
  input: string
  comparison: Comparison
  projections: Partial<Record<Model, (OriginalSlot | null)[]>>
  projectionError: boolean
}

const modelNames = { arabert: 'AraBERT', qwen: 'Qwen 3.5 · 4B' }
const errorMessages: Record<string, string> = {
  invalid_input: 'يتجاوز النص الحد الذي يقبله هذا النموذج.',
  unavailable: 'خدمة Qwen غير متاحة أو انتهت مهلة الاتصال بها.',
  invalid_response: 'أعاد Qwen نتيجة غير صالحة؛ لم تُعرض كتوقع ناجح.',
  inference_failed: 'تعذّر تحليل السؤال بهذا النموذج.',
}

function slotKey(slot: Slot) {
  return JSON.stringify([slot.name, slot.value, slot.start, slot.end])
}

function Brand() {
  return (
    <a className="brand" href="#workspace" aria-label="Career Compass، إلى مساحة التحليل">
      <span className="brand-mark"><Compass size={23} strokeWidth={1.5} /></span>
      <span className="brand-copy" dir="ltr">
        <strong>Career Compass</strong>
        <span>STUDENTS & CAREERS</span>
      </span>
    </a>
  )
}

function Sidebar() {
  return (
    <aside className="sidebar">
      <Brand />
      <div className="sidebar-content">
        <p className="nav-caption">المساحة</p>
        <nav className="nav" aria-label="التنقل الرئيسي">
          <a className="nav-link active" href="#workspace" aria-current="page">
            <ScanText size={19} strokeWidth={1.7} />
            <span>تحليل السؤال</span>
            <ChevronLeft className="nav-chevron" size={16} />
          </a>
          <a className="nav-link" href="#model-selection">
            <Layers2 size={19} strokeWidth={1.7} />
            <span>مقارنة النموذجين</span>
          </a>
          <a className="nav-link" href="#about">
            <BookOpenText size={19} strokeWidth={1.7} />
            <span>نظرة عامة</span>
          </a>
          <a className="nav-link" href="#evaluation">
            <FileText size={19} strokeWidth={1.7} />
            <span>التقييم</span>
          </a>
          <a className="nav-link" href="#methodology">
            <Layers2 size={19} strokeWidth={1.7} />
            <span>البيانات والمنهجية</span>
          </a>
        </nav>
      </div>
      <div className="sidebar-bottom">
        <div className="sidebar-note">
          <div className="sidebar-note-icon"><Info size={16} /></div>
          <div>
            <strong>مساحة تجريبية</strong>
            <p>لفهم الأسئلة، لا لتقديم الإجابات أو التوصيات.</p>
          </div>
        </div>
        <p className="sidebar-footer" dir="ltr">CAREER COMPASS <span> / </span> EXPERIMENTAL</p>
      </div>
    </aside>
  )
}

function Status({ connection, onRetry }: { connection: Connection; onRetry: () => void }) {
  return (
    <div className={`connection connection-${connection}`} role="status" aria-live="polite">
      <span className="status-dot" />
      <span>{connection === 'ready' ? 'الخدمة متصلة' : connection === 'checking' ? 'جارٍ التحقق من الخدمة' : 'الخدمة غير متصلة'}</span>
      {connection === 'offline' && (
        <button className="status-retry" type="button" onClick={onRetry} aria-label="إعادة التحقق من اتصال الخدمة">
          <RefreshCw size={14} />
        </button>
      )}
    </div>
  )
}

function EmptyResult() {
  return (
    <div className="empty-result">
      <div className="empty-illustration" aria-hidden="true">
        <div className="illustration-sheet">
          <span /><span /><span />
        </div>
        <div className="illustration-search"><ScanText size={24} strokeWidth={1.35} /></div>
        <i className="illustration-dot dot-one" />
        <i className="illustration-dot dot-two" />
      </div>
      <h3>كل سؤال يحمل معنى</h3>
      <p>اكتب سؤالًا وحلّله لتظهر هنا النية والكلمات المهمة التي تعرّف عليها النموذج.</p>
      <span className="empty-caption"><span /> بانتظار سؤالك</span>
    </div>
  )
}

function PredictionContent({ prediction, other, originalSlots }: {
  prediction: Prediction
  other?: Prediction
  originalSlots?: (OriginalSlot | null)[]
}) {
  const otherSlots = other ? new Set(other.slots.map(slotKey)) : null
  return (
    <div className="result-content">
      <div className="result-block intent-block">
        <div className="result-block-heading">
          <span className="field-label">النية المكتشفة</span>
          {other && <span className={prediction.intent === other.intent ? 'agreement' : 'disagreement'}>
            {prediction.intent === other.intent ? 'متفقان' : 'مختلفان'}
          </span>}
        </div>
        <div className="intent-line">
          <span className="intent-icon"><Layers2 size={19} strokeWidth={1.7} /></span>
          <div>
            <strong>{intentNames[prediction.intent] ?? prediction.intent}</strong>
            <span className="technical-label" dir="ltr">{prediction.intent}</span>
          </div>
          {prediction.intent === 'out_of_scope' && <p className="intent-note">توقع النموذج طلبًا خارج نطاق الدراسة والعمل؛ هذه الفئة لا تعني عدم وجود طلب.</p>}
          {prediction.intent === 'no_task' && <p className="intent-note">لا توجد مهمة فعلية في هذا التوقع؛ وهي مختلفة عن طلب خارج النطاق.</p>}
        </div>
      </div>
      <div className="result-block">
        <div className="result-block-heading">
          <span className="field-label">الكيانات المستخرجة</span>
          <span className="result-count">{prediction.slots.length.toString().padStart(2, '0')}</span>
        </div>
        {prediction.slots.length > 0 ? (
          <div className="entities">
            {prediction.slots.map((slot, index) => (
              <div className={`entity ${otherSlots && !otherSlots.has(slotKey(slot)) ? 'entity-different' : ''}`} key={`${slot.name}-${slot.start}-${slot.end}-${index}`}>
                <span>{slotNames[slot.name] ?? slot.name}</span>
                <strong dir="auto">{slot.value}</strong>
                <small dir="ltr">normalized [{slot.start}, {slot.end})</small>
                {originalSlots?.[index] ? <small dir="auto">
                  الأصلي: {originalSlots[index]?.value} <b dir="ltr">[{originalSlots[index]?.start}, {originalSlots[index]?.end})</b>
                </small> : <small>موضع النص الأصلي غير متاح بثقة</small>}
              </div>
            ))}
          </div>
        ) : <p className="no-entities">لم يتعرّف النموذج على كيانات في هذا السؤال.</p>}
      </div>
    </div>
  )
}

function ModelCard({ result, other, originalSlots }: {
  result: ModelResult
  other?: Prediction
  originalSlots?: (OriginalSlot | null)[]
}) {
  return (
    <article className="model-card">
      <div className="model-card-header">
        <div><strong dir="ltr">{modelNames[result.model]}</strong>
          <span className={result.status === 'success' ? 'model-status-success' : 'model-status-error'}>
            {result.status === 'success' ? <><Check size={13} /> اكتمل التحليل</> : <><TriangleAlert size={13} /> تعذّر التحليل</>}
          </span>
        </div>
        <div className="model-latency"><span>الوقت</span><strong dir="ltr">{result.latency_ms.toFixed(1)} ms</strong></div>
      </div>
      {result.status === 'success'
        ? <PredictionContent prediction={result.prediction} {...(other ? { other } : {})} {...(originalSlots ? { originalSlots } : {})} />
        : <div className="model-error" role="alert"><p>{errorMessages[result.error.code] ?? result.error.message}</p></div>}
    </article>
  )
}

function ResultContent({ result }: { result: Result }) {
  const { comparison } = result
  const [first, second] = comparison.results
  const bothSucceeded = first?.status === 'success' && second?.status === 'success'
  const slotsAgree = bothSucceeded && JSON.stringify(first.prediction.slots.map(slotKey).sort()) ===
    JSON.stringify(second.prediction.slots.map(slotKey).sort())
  return (
    <div className="comparison-content">
      {comparison.results.length === 2 && (
        <div className={`comparison-summary ${bothSucceeded ? '' : 'comparison-incomplete'}`}>
          {bothSucceeded ? <>
            <span>مقارنة مباشرة</span>
            <strong>النية: {first.prediction.intent === second.prediction.intent ? 'متفقة' : 'مختلفة'}</strong>
            <strong>الكيانات: {slotsAgree ? 'متفقة' : 'مختلفة'}</strong>
          </> : <strong>المقارنة غير مكتملة؛ تحقّق من حالة كل نموذج.</strong>}
        </div>
      )}
      <div className={`model-results ${comparison.results.length === 2 ? 'two-models' : ''}`}>
        {comparison.results.map((item, index) => {
          const other = comparison.results[index === 0 ? 1 : 0]
          return <ModelCard key={item.model} result={item} {...(other?.status === 'success' && item.status === 'success' ? { other: other.prediction } : {})} {...(result.projections[item.model] ? { originalSlots: result.projections[item.model] } : {})} />
        })}
      </div>
      <div className="result-shared">
        <p className="latency-note">الوقت لكل طلب مباشر يبدأ بعد تهيئة النص المشتركة؛ يتضمن تنفيذ النموذج وخدمة Ollama وقد يتأثر بالتحميل، وليس قياسًا معياريًا.</p>
        <p className="latency-note">الحدود بنقاط Unicode وبداية مشمولة ونهاية مستثناة. حدود النموذج على النص بعد التهيئة؛ تُعرض حدود الأصل فقط عند تحقق المطابقة. ربط الحدود لا يدخل في زمن النموذج.</p>
        {result.projectionError && <p className="projection-error" role="status">تعذّر الاتصال بخدمة ربط حدود النص الأصلي؛ تبقى حدود النص المهيّأ متاحة.</p>}
        <div className="text-details">
        <div>
          <span className="field-label">السؤال الأصلي</span>
          <p dir="auto">{result.input}</p>
        </div>
        <div>
          <span className="field-label">النص بعد التهيئة</span>
          <p dir="auto">{comparison.normalized_text}</p>
        </div>
      </div>
      <div className="result-disclaimer">
        <Info size={16} />
        <div>
          <strong>نتيجة تجريبية وليست مراجَعة بشريًا</strong>
          <p>تعتمد التوقعات على بيانات ذات تسميات ضعيفة، وقد تكون غير دقيقة.</p>
          <details>
            <summary>تنويه النموذج الأصلي</summary>
            <p lang="en" dir="ltr">{comparison.disclaimer}</p>
          </details>
        </div>
      </div>
      </div>
    </div>
  )
}

function App() {
  const [text, setText] = useState('')
  const [connection, setConnection] = useState<Connection>('checking')
  const [loading, setLoading] = useState(false)
  const [model, setModel] = useState<ModelSelection>('arabert')
  const [result, setResult] = useState<Result | null>(null)
  const [error, setError] = useState('')

  const refreshHealth = useCallback(async (signal?: AbortSignal) => {
    setConnection('checking')
    try {
      const health = await getHealth(signal)
      setConnection(health.status === 'ready' ? 'ready' : 'offline')
    } catch (caught) {
      if (caught instanceof Error && caught.name === 'AbortError') return
      setConnection('offline')
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    void refreshHealth(controller.signal)
    return () => controller.abort()
  }, [refreshHealth])

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!text.trim() || loading) return
    const submitted = text
    setLoading(true)
    setError('')
    setResult(null)
    try {
      const comparison = await compare(submitted, model)
      const projections: Result['projections'] = {}
      let projectionError = false
      await Promise.all(comparison.results.map(async (item) => {
        if (item.status !== 'success' || item.prediction.slots.length === 0) return
        try {
          projections[item.model] = await projectOriginalSlots(submitted, comparison.normalized_text, item.prediction.slots)
        } catch {
          projectionError = true
        }
      }))
      setResult({ input: submitted, comparison, projections, projectionError })
      setConnection('ready')
    } catch (caught) {
      if (caught instanceof ApiError && caught.status === 0) setConnection('offline')
      else if (caught instanceof ApiError && caught.status !== 422) void refreshHealth()
      setError(caught instanceof ApiError ? caught.message : 'حدث خطأ غير متوقع. حاول مجددًا.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app-shell" id="workspace">
      <Sidebar />
      <main className="main">
        <header className="topbar">
          <div className="breadcrumb"><span>مساحة العمل</span><ChevronLeft size={14} /><strong>تحليل السؤال</strong></div>
          <Status connection={connection} onRetry={() => void refreshHealth()} />
        </header>

        <div className="page-content">
          <section className="intro" aria-labelledby="page-title">
            <div className="intro-text">
              <div className="eyebrow"><span /> مساحة لفهم الأسئلة</div>
              <h1 id="page-title">كل سؤال، <em>بداية طريق.</em></h1>
              <p>افهم ما يبحث عنه الطالب، من السؤال نفسه. مساحة تجريبية لتحليل النية واستخراج الكلمات المهمة من أسئلة الدراسة والعمل.</p>
            </div>
            <div className="intro-index" aria-hidden="true">
              <span>UNDERSTAND THE QUESTION</span>
              <strong>TEXT <span>/</span> INTENT</strong>
              <small>INTENT &amp; ENTITY EXTRACTION</small>
            </div>
          </section>

          <section className={`workspace-grid ${result?.comparison.results.length === 2 ? 'comparison-active' : ''}`} aria-label="مساحة تحليل السؤال">
            <div className="input-column">
              <div className="section-heading">
                <div><span className="section-kicker">01 / المدخلات</span><h2>ما السؤال؟</h2></div>
                <span className="section-icon"><MessageSquareText size={19} strokeWidth={1.6} /></span>
              </div>
              <form className="input-card" onSubmit={(event) => void handleSubmit(event)}>
                <fieldset id="model-selection" className="model-selector" disabled={loading}>
                  <legend>النموذج</legend>
                  <div className="model-options">
                    {([
                      ['arabert', 'AraBERT'],
                      ['qwen', 'Qwen'],
                      ['both', 'مقارنة النموذجين'],
                    ] as const).map(([value, label]) => (
                      <label key={value} className={model === value ? 'selected' : ''}>
                        <input type="radio" name="model" value={value} checked={model === value} onChange={() => { setModel(value); setResult(null) }} />
                        <span dir={value === 'both' ? 'rtl' : 'ltr'}>{label}</span>
                      </label>
                    ))}
                  </div>
                  {model !== 'arabert' && <p>يتطلب Qwen خدمة Ollama المحلية؛ حالة الاتصال أعلاه تخص واجهة التحليل.</p>}
                </fieldset>
                <div className="card-title-row">
                  <div><label htmlFor="question">نص السؤال</label><p>اكتب السؤال كما قد يطرحه الطالب.</p></div>
                  <span className="input-language">AR <span>/</span> EN</span>
                </div>
                <div className="textarea-wrap">
                  <textarea
                    id="question"
                    dir="auto"
                    value={text}
                    onChange={(event) => { setText(event.target.value); setResult(null) }}
                    placeholder="مثلاً: شو المواد اللي بدرسها بتخصص هندسة البرمجيات؟"
                    aria-describedby="input-help"
                    disabled={loading}
                  />
                  <div className="textarea-meta"><span id="input-help">اكتب بالعربية أو الإنجليزية</span><span>{Array.from(text).length} حرف</span></div>
                </div>
                <div className="example-row">
                  <span>تحتاج مثالًا؟</span>
                  <button type="button" onClick={() => { setText(example); setError(''); setResult(null) }} disabled={loading}>
                    جرّب سؤالًا جاهزًا <ArrowUpLeft size={14} />
                  </button>
                </div>
                <div className="form-footer">
                  <p><CornerDownLeft size={15} /> سيُحلّل السؤال دون توليد إجابة.</p>
                  <button className="submit-button" type="submit" disabled={!text.trim() || loading}>
                    {loading ? <><LoaderCircle className="spin" size={18} /> جارٍ التحليل</> : <>حلّل السؤال <ArrowLeft size={18} /></>}
                  </button>
                </div>
              </form>
              <div className="privacy-note"><Info size={16} /><p>لا تتضمن التجربة إجابات أو توصيات مهنية. يُرسل النص إلى خدمة التحليل المتصلة.</p></div>
            </div>

            <div className="result-column">
              <div className="section-heading">
                <div><span className="section-kicker">02 / المخرجات</span><h2>ما الذي فهمناه؟</h2></div>
                <span className="section-icon"><FileText size={19} strokeWidth={1.6} /></span>
              </div>
              <div className={`result-card ${result ? 'has-result' : ''}`} aria-live="polite" aria-busy={loading}>
                <div className="result-card-top">
                  <span>نتيجة التحليل</span>
                  <span className="result-badge">تجريبي</span>
                </div>
                {loading ? (
                  <div className="state-message"><LoaderCircle className="spin" size={26} /><h3>نحلّل السؤال الآن</h3><p>لحظات حتى تظهر تفاصيل التحليل.</p></div>
                ) : error ? (
                  <div className="state-message error-state" role="alert">
                    <span className="error-icon"><TriangleAlert size={22} /></span>
                    <h3>لم يكتمل التحليل</h3><p>{error}</p>
                    <button type="button" onClick={() => void refreshHealth()}><RefreshCw size={15} /> التحقق من الاتصال</button>
                  </div>
                ) : result ? <ResultContent result={result} /> : <EmptyResult />}
              </div>
            </div>
          </section>

          <section id="about" className="about" aria-labelledby="about-title">
            <div className="about-heading">
              <div><span className="section-kicker">من السؤال إلى المعنى</span><h2 id="about-title">كيف تعمل التجربة؟</h2></div>
              <span>ببساطة، في ثلاث خطوات <ArrowDownLeft size={16} /></span>
            </div>
            <div className="steps">
              <div className="step"><span>01</span><div><h3>اكتب السؤال</h3><p>شارك سؤالًا عن الدراسة أو المسار المهني.</p></div></div>
              <div className="step"><span>02</span><div><h3>نحلّل المعنى</h3><p>يحدّد النموذج النية والكيانات المذكورة.</p></div></div>
              <div className="step"><span>03</span><div><h3>راجع النتيجة</h3><p>اطّلع على التوقع بوصفه نتيجة تجريبية.</p></div></div>
            </div>
            <p className="overview-note">يساعد المشروع على فهم أسئلة الدراسة والعمل لا الإجابة عنها. يستخدم AraBERT نماذج محلية مدرّبة على تسميات ضعيفة، بينما يستخدم Qwen تعليمات لنموذج محلي عبر Ollama. النتائج قابلة للخطأ، والدعم الشامل للهجات وArabizi لم يُثبت باختبار بشري مستقل. واجهة V1 لا تتنبأ بـ<code>no_task</code>.</p>
          </section>
          <Evaluation />
          <footer className="page-footer"><span>صُمّم لفهم الأسئلة، خطوة بخطوة.</span><span dir="ltr">CAREER COMPASS <span className="footer-divider">/</span> 2026</span></footer>
        </div>
      </main>
    </div>
  )
}

export default App
