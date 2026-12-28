import { Fragment, useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { ArrowLeft, BookOpen, ChartColumn, ClipboardCheck, Clock3, Columns2, GraduationCap, LoaderCircle, ScanText } from 'lucide-react'
import { getEvidence } from './api'
import type { Evidence } from './api'
import snapshot from './results.json'
import Review from './Review'
import './workspace.css'

const base=(import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/,'')
const pages=[
  ['تحليل الرسالة','Message Analysis',ScanText],
  ['مقارنة النماذج','Model Comparison',Columns2],
  ['لوحة التقييم','Evaluation Results',ChartColumn],
  ['البيانات والمنهجية','Dataset & Methodology',BookOpen],
  ['مراجعة البيانات','Annotation Workspace',ClipboardCheck],
] as const
type Span={value:string;start:number;end:number}
type Prediction={
  segments:(Span & {segment_id:string;intent:string;dialogue_act:string|null})[]
  slots:(Span & {segment_id:string|null;name:string;slot_id?:string})[]
  comparisons?:{segment_id:string;participants:{entity_value:string;slot_id:string}[]}[]
  emotion:{label:string;evidence:Span|null}[]|null
  language:string|null;dialect:string|null;script_style:string;orthography?:string|null;unmapped:number
  reference?:'F'|'C';device?:string;filtered_count?:number;warnings?:string[]
  emotion_status?:'uncalibrated'|'unavailable';native_emotion_scores?:Record<string,number>
  language_reason?:string;language_candidates?:[string,number][]
}
type Result={model:keyof typeof models;latency_ms:number;error:string|null;prediction:Prediction|null}
type Summary={
  counts:Record<string,number>;distribution:Record<string,Record<string,number>>
  splits:Record<string,{messages:number;segments:number;slots:number}>
  groups:number;approved:number;human_reviewed:number;duplicates:number;shared_groups:number;near_duplicates:number
}
const mainModels={
  marbert:'MARBERT · Multi-task', arabert:'AraBERT · Baseline', qwen:'Qwen 3.5 · 4B',
}
const models={
  ...mainModels,
  marbert_control:'MARBERT · Unfiltered',
}
const pairs={marbert_arabert:'MARBERT + AraBERT',marbert_qwen:'MARBERT + Qwen',both:'AraBERT + Qwen'}
const samples=[
  ['طلبات متعددة','كم رسوم الطب؟ هل يوجد منح؟'],
  ['مقارنة','شو الفرق بين Data Science وSoftware Engineering؟'],
  ['English','What is the salary of a software engineer in Dubai?'],
  ['عربيزي','sho mo3adal el teb?'],
  ['مشاعر','أنا مبسوط بالقبول بس خايف من تكاليف الدراسة'],
  ['تحية','مرحبا يعطيك العافية'],
] as const
const errors:Record<string,string>={
  asset_unavailable:'ملفات النموذج المحلي غير متاحة أو لم تجتز فحص السلامة. اختر نموذجًا آخر.',
  input_too_long:'تجاوز النص حدّ النموذج. جرّب رسالة أقصر. لم يُقتطع النص.',
  timeout:'انتهت مهلة الاستجابة. جرّب رسالة أقصر أو نموذجًا آخر.',
  local_service_unavailable:'تعذّر الاتصال بنموذج Qwen. تحقق من تشغيل Ollama وتوفر qwen3.5:4b.',
  inference_failed:'تعذّر تشغيل النموذج. جرّب نموذجًا آخر.',
}
function owner(p:Prediction,id:string|null){
  const s=p.segments.find(s=>s.segment_id===id)
  return s ? s.start+'-'+s.end : null
}
const nameOf=(s:string)=>s.replaceAll('_',' ')
const bounds=(s:Span)=><code dir="ltr">[{s.start}, {s.end})</code>
const unavailable='غير متاح لهذا النموذج'

function validateResult(result:Result,text:string){
  if(!Object.hasOwn(models,result.model)||!Number.isFinite(result.latency_ms)||result.latency_ms<0)throw Error()
  const p=result.prediction
  if(!p){if(!result.error)throw Error();return}
  const chars=Array.from(text)
  function check(s:Span,from=0){
    if(!Number.isInteger(s.start)||!Number.isInteger(s.end)||s.start<from||s.end<=s.start||
      s.end>chars.length||chars.slice(s.start,s.end).join('')!==s.value)throw Error()
    return s.end
  }
  if(!Array.isArray(p.segments)||!p.segments.length||!Array.isArray(p.slots)||result.error)throw Error()
  let end=0
  for(const s of p.segments){
    end=check(s,end)
    if(typeof s.intent!=='string'||!s.segment_id)throw Error()
  }
  end=0
  for(const s of p.slots){
    end=check(s,end)
    if(typeof s.name!=='string'||(s.segment_id!==null&&!p.segments.some(seg=>
      seg.segment_id===s.segment_id&&seg.start<=s.start&&seg.end>=s.end)))throw Error()
  }
  for(const e of p.emotion??[])if(e.evidence)check(e.evidence)
  for(const c of p.comparisons??[]){
    if(!p.segments.some(s=>s.segment_id===c.segment_id&&s.intent==='compare_paths')||
      c.participants.length<2||!c.participants.every(m=>p.slots.some(s=>
        s.segment_id===c.segment_id&&s.slot_id===m.slot_id&&s.value===m.entity_value)))throw Error()
  }
}

function Highlight({text,slots}:{text:string;slots:Prediction['slots']}){
  const chars=Array.from(text)
  let end=0
  return <p dir="auto" className="nl-source">{slots.map(s=>{
    const before=chars.slice(end,s.start).join('')
    end=s.end
    return <Fragment key={s.start}>{before}<mark title={nameOf(s.name)}>{s.value}</mark></Fragment>
  })}{chars.slice(end).join('')}</p>
}

function Output({text,result,other}:{text:string;result:Result;other:Prediction|null}){
  const p=result.prediction
  const tasks=p?.segments.filter(s=>!['no_task','out_of_scope'].includes(s.intent))??[]
  return <article className="nl-panel nl-result">
    <header><strong dir="ltr">{models[result.model]}</strong><span dir="ltr"><Clock3 size={14}/> {result.latency_ms.toLocaleString('en')} ms</span></header>
    {!p ? <p role="alert">{errors[result.error??'']??'تعذّر التحقق من التنبؤ أو مطابقة حدوده على النص الأصلي (لم تُقبل المخرجات لعدم ثبوت الاقتباس أو الصلاحية البنيوية).'}</p> : <>
      <div className="nl-metrics"><b>الطلبات · {tasks.length}</b><span>المقاطع · {p.segments.length}</span><span>الكيانات · {p.slots.length}</span></div>
      <Highlight text={text} slots={p.slots}/>
      {p.reference ? <p className="nl-hint">تجريبي بإشراف ضعيف وغير معتمد · <bdi>{p.device}</bdi> · {p.reference==='F'?'عدد الكيانات المستبعدة حسب النية المتوقعة '+p.filtered_count:'عرض جميع الكيانات دون ترشيح'}</p> :
      <p className="nl-hint">{result.model==='arabert'?'تقسيم بعلامات الترقيم وتصنيف لكل مقطع بنموذج ضعيف الإشراف. لا يدعم no_task أو الفعل الحواري أو المشاعر أو اللغة أو اللهجة أو تعدد النوايا داخل الجملة.':'تحليل تجريبي بتعليمات محلية. يتحقق الخادم من تطابق العبارات مع الأصل.'}</p>}
      {p.warnings?.map(w=><p role="status" key={w}>{w==='language_model_unavailable'?'تعذّر تشغيل كاشف اللغة المحلي.':w==='emotion_token_limit'?'تجاوز النص حد نموذج المشاعر.':'تعذّر تشغيل نموذج المشاعر المحلي.'}</p>)}
      <h3>المقاطع والنوايا</h3>
      {p.segments.map((s,i)=><div className="nl-segment" key={s.segment_id}>
        <small>المقطع {i+1} · {bounds(s)} {other && !other.segments.some(x=>x.intent===s.intent&&x.start===s.start&&x.end===s.end) && ' · مختلف'}</small>
        <p dir="auto">{s.value}</p>
        <div className="nl-tags"><b dir="ltr">{s.intent}</b><span dir="ltr">{s.dialogue_act??'الفعل الحواري غير متاح'}</span></div>
      </div>)}
      <h3>الكيانات · {p.slots.length}</h3>
      {!p.slots.length && <p>لا توجد كيانات أمكن تحديد مواضعها.</p>}
      {p.slots.map((s,i)=><div key={i} className="nl-entity">
        <strong dir="auto">{s.value}</strong><span>{s.name}</span>{bounds(s)}
        <small>{s.segment_id?'المقطع '+(p.segments.findIndex(x=>x.segment_id===s.segment_id)+1):'مشترك أو غير محسوم'} {other&&!other.slots.some(x=>x.name===s.name&&x.start===s.start&&x.end===s.end&&owner(other,x.segment_id)===owner(p,s.segment_id))&&'· مختلف'}</small>
      </div>)}
      {p.unmapped>0&&<p>عُزل {p.unmapped} لعدم إثبات الحدود على النص الأصلي.</p>}
      {p.segments.some(s=>s.intent==='compare_paths')&&<>
        <h3>أطراف المقارنة · تجميع آلي حسب المقطع</h3>
        {p.comparisons?.length?p.comparisons.map(c=><div className="nl-tags" key={c.segment_id}>
          <small>المقطع {p.segments.findIndex(s=>s.segment_id===c.segment_id)+1}</small>
          {c.participants.map(m=><bdi key={m.slot_id}>{m.entity_value}</bdi>)}</div>):
          <p>لم تُحدّد أطراف كافية داخل المقطع نفسه.</p>}
      </>}
      <h3>المشاعر · تجريبية</h3>
      {p.emotion_status==='uncalibrated'&&<p className="nl-hint">تقديرات غير معايرة للرسالة كاملة. لا يحدّد النموذج مواضع الأدلة. تظهر «unknown» عند غياب تصنيف مطابق.</p>}
      {p.emotion?.map(e=><div key={e.label} className="nl-entity"><strong>{e.label}</strong>{e.evidence&&<><q dir="auto">{e.evidence.value}</q>{bounds(e.evidence)}</>}</div>)??<p>{unavailable}</p>}
      <dl>{([['اللغة'+(p.reference?' · fastText وقواعد':''),p.language],['اللهجة',p.dialect],['الخط · من الحروف',p.script_style],['الكتابة · قواعد',p.orthography??null]] as const).map(([k,v])=><div key={k}><dt>{k}</dt><dd dir="auto">{v??unavailable}</dd></div>)}</dl>
      {p.reference&&<details><summary>تفاصيل التشخيص المحلي</summary>
        <p className="nl-hint">ترتيب اللغات لدى fastText مستقل عن اللهجة. قد تختلف النتيجة النهائية عند رصد العربيزي أو تبديل اللغة.</p>
        <p dir="ltr">{p.language_reason} · {p.language_candidates?.map(([k,v])=>k+' '+v.toFixed(3)).join(' / ')}</p>
        {p.native_emotion_scores&&<><p>تصنيفات المشاعر الأصلية قبل المطابقة · عتبة تجريبية 0.5</p>
          <dl dir="ltr">{Object.entries(p.native_emotion_scores).sort((a,b)=>b[1]-a[1]).map(([label,v])=><div key={label}><dt>{label}</dt><dd>{v.toFixed(4)}</dd></div>)}</dl></>}
      </details>}
    </>}
  </article>
}

function Playground({both,research=false}:{both:boolean;research?:boolean}){
  const [text,setText]=useState('')
  const [model,setModel]=useState(both?'marbert_arabert':'marbert')
  const choices=both?pairs:research?{marbert:models.marbert,marbert_control:models.marbert_control}:mainModels
  const [results,setResults]=useState<Result[]>([])
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const controller=useRef<AbortController|null>(null)
  useEffect(()=>()=>controller.current?.abort(),[])
  const length=Array.from(text).length
  const tooLong=length>1500
  function change(next:string){setResults([]);setText(next);setError('')}
  async function analyze(e:FormEvent){
    e.preventDefault()
    if(!text.trim()||busy||tooLong)return
    setBusy(true);setError('');setResults([])
    const ac=new AbortController()
    controller.current=ac
    const timer=setTimeout(()=>ac.abort(),model.includes('qwen')||model==='both'?260000:90000)
    try{
      const r=await fetch(base+'/analyze',{method:'POST',headers:{'Content-Type':'application/json'},
        signal:ac.signal,body:JSON.stringify({text,model})})
      if(!r.ok)throw Error()
      const data=await r.json()
      const expected=model==='both'?['arabert','qwen']:both?model.split('_'):[model]
      if(data.text!==text||!Array.isArray(data.results)||data.results.length!==expected.length)throw Error()
      data.results.forEach((row:Result,i:number)=>{
        if(row.model!==expected[i])throw Error()
        validateResult(row,text)
      })
      setResults(data.results)
    }catch{setError(ac.signal.aborted?errors['timeout']!:'تعذّر التحقق من استجابة الخادم. تأكد من تشغيل الخدمة وأعد المحاولة.')}
    finally{clearTimeout(timer);setBusy(false)}
  }
  return <>
    <form className="nl-panel nl-input" onSubmit={analyze}>
      <header><label htmlFor="message">نص الرسالة</label>
        <div className="nl-switch">{Object.entries(choices).map(([key,label])=>
          <button type="button" key={key} disabled={busy} aria-pressed={model===key} onClick={()=>{setModel(key);change(text)}}>{label}</button>)}</div>
      </header>
      <textarea id="message" dir="auto" rows={3} value={text} disabled={busy} aria-invalid={tooLong}
        onChange={e=>change(e.target.value)} placeholder="اكتب سؤالك عن الدراسة أو العمل بالعربية أو الإنجليزية أو العربيزي…" />
      <footer><small dir="ltr">{length} / 1500</small>
        {tooLong&&<span role="alert">اختصر الرسالة إلى ١٥٠٠ حرف أو أقل.</span>}
        {busy&&<button type="button" onClick={()=>controller.current?.abort()}>إيقاف الانتظار</button>}
        <button className="nl-submit" disabled={busy||!text.trim()||tooLong}>{busy?<><LoaderCircle className="spin" size={18}/> جارٍ التحليل</>:<>{both?'قارن النتائج':'حلّل الرسالة'}<ArrowLeft size={18}/></>}</button></footer>
    </form>
    <div className="nl-examples"><strong>جرّب مثالًا</strong>{samples.map(([label,value])=>
      <button disabled={busy} key={label} onClick={()=>change(value)}>{label}</button>)}</div>
    {error&&<p role="alert">{error}</p>}
    <div className="nl-grid" aria-live="polite">{results.map((r,i)=><Output key={r.model} text={text} result={r} other={results[1-i]?.prediction??null}/>)}</div>
    {results.length>0?<p className="nl-hint">المواضع على النص الأصلي، تبدأ من الصفر ولا تشمل النهاية. الزمن يشمل تحميل النموذج. {both&&'يشير «مختلف» إلى اختلاف النوع أو الحدود أو المقطع المالك.'}</p>:
    <section className="nl-note"><h3>كيف يعمل التحليل؟</h3><p>نحدّد الطلبات في رسالتك ونربط كل كيان بالمقطع الذي ورد فيه. تبقى التحيات والطلبات الخارجة عن النطاق ظاهرة دون احتسابها ضمن طلبات الدراسة والعمل. هذه أداة تحليل لغوي ولا تقدّم نصائح دراسية.</p></section>}
  </>
}
function Dashboard(){
  const [e,set]=useState<Evidence|null>(null)
  const [missing,setMissing]=useState(false)
  useEffect(()=>{getEvidence().then(set).catch(()=>setMissing(true))},[])
  const m=snapshot.marbert
  const percentage=(v:number|null)=>v===null?'N/A':(100*v).toFixed(2)+'%'
  return <section className="nl-panel">
    <h2>نتائج التطوير · MARBERT</h2>
    <p>متوسط خمسة تدريبات على مجموعة Careers Candidates نفسها للتطوير (302 رسالة، 543 مقطعًا). الوسوم أولية ولم تُعتمد بشريًا. يتطلب التطابق الكامل صحة المقاطع والنوايا والكيانات وإسنادها. لا يشمل المشاعر أو اللهجة.</p>
    <table><thead><tr><th>Measure</th><th>Weak agreement</th></tr></thead><tbody>
      {Object.entries({'Segment intent':m.intent,'Macro F1':m.macro,'Exact typed slot F1':m.slot,
        'Full message':m.overall,'Multi-intent · 113 messages':m.multi,'Dialogue act':m.act,
        'Dialect · 78 eligible':m.dialect}).map(([k,v])=><tr key={k}><th>{k}</th><td>{percentage(v)}</td></tr>)}
    </tbody></table>
    <details>
      <summary dir="rtl">تجربة ترشيح الكيانات في MARBERT</summary>
      <p>حلّل الرسالة نفسها مع الترشيح وبدونه لمعرفة أثر استبعاد الكيانات غير المتوقعة للنية. يستخدم الخياران الأوزان نفسها.</p>
      <Playground both={false} research/>
    </details>
    <h2>المقارنة التاريخية · Legacy weak validation</h2>
    <p>251 رسالة بنية واحدة ووسوم آلية. تُطابق الكيانات بالنوع والقيمة بعد التطبيع. تشمل النتائج الطلبات الفاشلة. استخدم النموذج اللغوي إعدادًا مختلفًا عن واجهة التحليل الحالية. لا تجوز المقارنة المباشرة بالجدول السابق.</p>
    <table><thead><tr><th>Metric</th><th>AraBERT</th><th>Qwen zero-shot</th><th>Qwen few-shot</th></tr></thead><tbody>
      {(['accuracy','macro','precision','recall','slot','full','oos','p50','p95','failures'] as const).map((k,i)=>
        <tr key={k}><th>{['Intent accuracy','Macro F1','Slot precision','Slot recall','Slot F1','Full message','OOS recall','p50 ms','p95 ms','Failed'][i]}</th>
        {snapshot.legacy.map(x=><td key={x.model}>{k==='failures'?x[k]:k==='p50'||k==='p95'?x[k].toFixed(2):percentage(x[k])}</td>)}</tr>)}
    </tbody></table>
    <p>تجربة الأمثلة الثمانية تقيس النية فقط. حُذفت رسالتان متداخلتان مع التدريب في فحص منفصل. التقييم البشري المستقل غير متاح لجميع النماذج.</p>
    <p className="nl-hint">{e?'تم تحميل سجل التحقق المحلي · '+e.record_count:missing?'التقرير التاريخي غير متاح محليًا. تُعرض النتائج المحفوظة مع الإصدار.':'جارٍ التحقق من السجل المحلي…'}</p>
  </section>
}
function Dataset(){
  const [d,set]=useState<Summary|null>(null)
  const [missing,fail]=useState(false)
  useEffect(()=>{fetch(base+'/dataset-summary').then(r=>{if(!r.ok)throw Error();return r.json()}).then(set).catch(()=>fail(true))},[])
  if(!d)return <p>{missing?'لم يتوفر ملخص البيانات المحلي.':'جارٍ قراءة الملخص…'}</p>
  return <section className="nl-panel">
    <h2>لقطة البناء · {d.counts['messages']} رسالة مرشحة</h2>
    <p>مراجعة بشرية {d.human_reviewed} · اعتماد Gold {d.approved}. اجتياز الفحص البنيوي لا يثبت صحة المعنى.</p>
    <table><thead><tr><th>التقسيم</th><th>الرسائل</th><th>المقاطع</th><th>الكيانات</th></tr></thead>
      <tbody>{Object.entries(d.splits).map(([key,v])=><tr key={key}><th>{key}</th><td>{v.messages}</td><td>{v.segments}</td><td>{v.slots}</td></tr>)}</tbody></table>
    <h3>المصادر والحدود</h3>
    <p>{d.counts['generated_candidate']} رسالة مؤلفة محليًا من عائلات صياغة و{d.counts['imported_candidate']} رسائل من تدريب AmazonScience/MASSIVE العربي، بإسناد إلى Amazon.com Inc. or its affiliates وفق <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. النصوص المستوردة محفوظة كما هي مع وسوم مقترحة جديدة. لا تدل المنطقة على لهجة مؤكدة.</p>
    <p>وزّعت {d.groups} عائلة كاملة قبل اختيار الرسائل. العائلات المشتركة {d.shared_groups}، والتكرار {d.duplicates}، والتشابه العالي المرصود {d.near_duplicates}. حد جاكارد لثلاثيات المحارف 0.70، وبعد إخفاء الكيانات 0.74. يبقى التشابه الدلالي وتنوع اللهجات بحاجة إلى مراجعة. الاختبار معزول للمراجعين.</p>
    <h3>توزيع الوسوم المقترحة</h3><p>تُعدّ النوايا والأفعال لكل مقطع، وقد تحمل الرسالة أكثر من شعور. التوزيع يبيّن القيم الموجودة فقط.</p>
    {Object.entries(d.distribution).map(([k,entries])=><details key={k}><summary>{nameOf(k)}</summary>
      <div className="nl-tags">{Object.entries(entries).map(([name,n])=><span key={name} dir="ltr">{name} · {n}</span>)}</div></details>)}
  </section>
}
export default function Workspace(){
  const [tab,setTab]=useState(0)
  const [reviewActive,setReviewActive]=useState(false)
  const current=pages[tab]!
  return <div className="nl"><div className="nl-brand"><GraduationCap size={36}/><div dir="ltr"><strong>Students &amp; Careers NLU</strong><small>Career Compass  /  Arabic language understanding</small></div></div>
    <nav>{pages.map(([title,,Icon],i)=><button key={title} disabled={reviewActive && i !== tab} aria-current={tab===i?'page':undefined} onClick={()=>setTab(i)}><Icon size={19}/>{title}</button>)}</nav>
    <main><div className="nl-title"><div><small>{current[1]}</small><h1>{current[0]}</h1></div><b>تشغيل محلي · تجريبي</b></div>
      {tab<2?<Playground key={tab} both={tab===1}/>:tab===2?<Dashboard/>:tab===3?<Dataset/>:<Review onWorkChange={setReviewActive}/>}
    </main></div>
}
