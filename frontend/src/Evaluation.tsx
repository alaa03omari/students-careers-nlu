import { useEffect, useState } from 'react'
import { getEvidence } from './api'
import type { Distribution, Evidence, EvidenceMetrics } from './api'

const metrics: { label: string; key: keyof EvidenceMetrics; time?: boolean }[] = [
  { label: 'Intent Accuracy', key: 'intent_accuracy' },
  { label: 'Slot Precision', key: 'slot_precision' },
  { label: 'Slot Recall', key: 'slot_recall' },
  { label: 'Slot F1', key: 'slot_f1' },
  { label: 'Full-message Accuracy', key: 'full_message_accuracy' },
  { label: 'OOS Recall', key: 'oos_recall' },
  { label: 'Latency p50', key: 'latency_p50_ms', time: true },
  { label: 'Latency p95', key: 'latency_p95_ms', time: true },
]

function metricValue(value: EvidenceMetrics[keyof EvidenceMetrics], time?: boolean) {
  if (typeof value !== 'number') return 'Not evaluated'
  return time ? `${value.toFixed(1)} ms` : `${(value * 100).toFixed(2)}%`
}

function DistributionList({ label, data }: { label: string; data: Record<string, number> }) {
  return (
    <div>
      <h4>{label}</h4>
      <ul className="distribution-list" dir="ltr">
        {Object.entries(data).map(([name, count]) => <li key={name}><span>{name}</span><strong>{count}</strong></li>)}
      </ul>
    </div>
  )
}

function SplitDetails({ distribution }: { distribution: Distribution }) {
  return <div className="distribution-grid">
    <DistributionList label="Intent" data={distribution.intent} />
    <DistributionList label="Language (V1)" data={distribution.language} />
  </div>
}

function Evaluation() {
  const [evidence, setEvidence] = useState<Evidence | null>(null)
  const [error, setError] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    getEvidence(controller.signal).then(setEvidence).catch((caught: unknown) => {
      if (!(caught instanceof Error && caught.name === 'AbortError')) setError(true)
    })
    return () => controller.abort()
  }, [])

  return (
    <>
      <section id="evaluation" className="information-section" aria-labelledby="evaluation-title">
        <div className="information-heading">
          <div><span className="section-kicker">EVALUATION DASHBOARD</span><h2 id="evaluation-title">التقييم وحدود الأدلة</h2></div>
        </div>
        <div className="evidence-warning">
          <strong>Held-out human test: Not evaluated</strong>
          <p>لم يثبت توفر اختبار بشري مستقل من 300 عينة أو أكثر، ولا يوجد تقييم محفوظ عليه للنموذجين. لا تُعرض نتائج التحقق الضعيف كاختبار ذهبي.</p>
        </div>
        <div className="table-scroll"><table className="evidence-table test-metrics">
          <caption>مقاييس الاختبار البشري المستقل</caption>
          <thead><tr><th>المقياس</th><th>AraBERT</th><th>Qwen</th></tr></thead>
          <tbody>{metrics.map(({ label }) => <tr key={label}>
            <th scope="row" dir="ltr">{label}</th><td dir="ltr">Not evaluated</td><td dir="ltr">Not evaluated</td>
          </tr>)}</tbody>
        </table></div>
        <h3>نتائج تاريخية على Weak Validation، وليست نتائج حية</h3>
        {error ? <p role="status">التقرير المسجل غير متاح أو فشل التحقق منه. Not evaluated.</p> : !evidence ? <p role="status">جارٍ تحميل التقرير المسجل…</p> : <>
          <p>التقرير <code dir="ltr">{evidence.report_id}</code>؛ {evidence.record_count} رسالة بنفس الترتيب للنموذجين، وجميع تسمياتها ضعيفة مولّدة آليًا وغير مراجعة. اختير checkpoint باستخدام مجموعة التحقق نفسها.</p>
          <div className="table-scroll"><table className="evidence-table">
            <thead><tr><th>المقياس</th><th>AraBERT</th><th>Qwen التاريخي</th></tr></thead>
            <tbody>{metrics.map(({ label, key, time }) => <tr key={key}>
              <th scope="row" dir="ltr">{label}</th>
              <td dir="ltr">{metricValue(evidence.systems.arabert[key], time)}</td>
              <td dir="ltr">{metricValue(evidence.systems.qwen_zero_shot[key], time)}</td>
            </tr>)}</tbody>
          </table></div>
          <p>الكيانات هنا تُطابق <strong>النوع والقيمة المطَبّعة</strong> مع احتساب التكرار، لا الحدود الدقيقة؛ وFull-message تجمع تطابق النية ومجموعة الكيانات بهذا التعريف. مقام OOS Recall هو {evidence.distributions.validation.intent.out_of_scope ?? 'غير متاح'} رسالة. فشلت {evidence.systems.qwen_zero_shot.failure_count} من {evidence.record_count} استجابة Qwen، وتُحتسب حالات الفشل في المقاييس والزمن.</p>
          <p>هذه تجربة Qwen قديمة تطلب offsets من النموذج؛ واجهة Qwen الحالية تستخدم محاذاة القيم، ولذلك لا تُنسب أرقامها تلقائيًا للإعداد الحالي. Qwen استُخدم أيضًا في توليد مسودات البيانات. نُفّذ AraBERT على <code>{evidence.arabert_device}</code> بحسب التقرير. p50 وp95 لطلبات منفردة بعد التهيئة، وتشمل خدمة Ollama والفشل؛ العتاد والخدمة يؤثران على المقارنة.</p>
          <details>
            <summary>مصدر التقرير والبصمة وأعداد Slot</summary>
            <p dir="ltr" className="evidence-source">{evidence.report_source}<br />validation SHA-256: {evidence.validation_sha256}</p>
            <p dir="ltr">AraBERT TP / FP / FN: {evidence.systems.arabert.slot_counts.true_positives} / {evidence.systems.arabert.slot_counts.false_positives} / {evidence.systems.arabert.slot_counts.false_negatives}<br />
              Qwen TP / FP / FN: {evidence.systems.qwen_zero_shot.slot_counts.true_positives} / {evidence.systems.qwen_zero_shot.slot_counts.false_positives} / {evidence.systems.qwen_zero_shot.slot_counts.false_negatives}</p>
          </details>
        </>}
      </section>
      <section id="methodology" className="information-section" aria-labelledby="methodology-title">
        <div className="information-heading">
          <div><span className="section-kicker">DATASET &amp; METHODOLOGY</span><h2 id="methodology-title">البيانات والمنهجية</h2></div>
        </div>
        <div className="method-grid">
          <article>
            <h3>المهمة والـTaxonomy</h3>
            <p>النظام الحالي يصنّف نية واحدة للرسالة ويستخرج كياناتها. نموذج V1 يستخدم 12 intent، منها <code>out_of_scope</code> للطلب خارج المجال، و8 أنواع slots. يعرّف V2 أيضًا <code>no_task</code> لغياب الطلب، لكن النموذج الجاري لا يتنبأ به؛ لا يُساوى الاثنان.</p>
            <details><summary>الأنواع المستخدمة</summary>
              <p dir="ltr" className="evidence-source">compare_paths, ask_admission_score, ask_salary, ask_university_info, ask_tuition_fees, ask_scholarship, ask_job_requirements, ask_career_path, ask_university_location, ask_major_courses, ask_job_opportunities, out_of_scope</p>
              <p dir="ltr" className="evidence-source">major, university, city, job_title, degree_level, admission_year, country, industry</p>
            </details>
          </article>
          <article>
            <h3>الإنشاء والتحقق والمراجعة</h3>
            <p>تضم الحزمة مسودات مولّدة آليًا وتسميات ضعيفة، إلى جانب سجلات ذات مصدر مراجعة متفاوت. فُحصت البنية والوسوم والتكرار وحدود النص؛ هذه الفحوص لا تثبت صحة المعنى أو اللهجة.</p>
            <p>Gold drafts واقتراحات AI منفصلة عن Gold معتمد؛ أمثلة التحكيم الحالية لم تُعتمد بشريًا ولا تُقدّم كبيانات اختبار نهائية.</p>
          </article>
          <article>
            <h3>اللغات وتجهيز النماذج</h3>
            <p>تتضمن البيانات فصحى ولهجة أردنية وArabizi وتبديلًا لغويًا وإنجليزية وفق وسوم V1؛ لا يثبت وجود أمثلة جودة التعميم على كل اللهجات. يُطبّع النص قبل النموذجين، ثم يستخدم AraBERT مصنّف intent ورأس BIO للـslots، ويستخدم Qwen prompt محليًا عبر Ollama.</p>
          </article>
          <article>
            <h3>الفصل ومنع التسرب</h3>
            <p>سجّل manifest تجميع القوالب المتطابقة والمتشابهة قبل التقسيم داخل الحزمة التجريبية؛ هذا فحص تقريبي وليس ضمانًا لعدم تسرب الصياغات. لم تُثبت المقارنة مع مجموعة الاختبار المحمية. لا تُستخدم أرقام التحقق لاختيار إصدار اعتماد نهائي.</p>
          </article>
        </div>
        {evidence ? <>
          <h3>تقسيم الحزمة التجريبية المسجّل</h3>
          <p>تدريب: {evidence.distributions.train.count}؛ تحقق ضعيف: {evidence.distributions.validation.count}؛ حجز اصطناعي ضعيف: {evidence.distributions.test.count}. الأخير غير مُقيَّم هنا وليس اختبارًا بشريًا مستقلًا؛ لا نعرف عدد المجموعة المحمية المعتمدة من هذا السجل.</p>
          <details><summary>توزيع الحجز الاصطناعي كما سجّله manifest، لا من تشغيل اختبار</summary>
            <SplitDetails distribution={evidence.distributions.test} />
            <p dir="ltr" className="evidence-source">{evidence.manifest_source}</p>
          </details>
        </> : <p>تفاصيل التقسيم والتوزيع: Not evaluated / غير متاحة دون التقرير المحلي.</p>}
      </section>
    </>
  )
}

export default Evaluation
