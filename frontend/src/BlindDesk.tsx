import {useEffect, useRef, useState} from 'react'
import {sliceCodePoints, utf16ToCodePoint} from './Review'
import type {SegmentDraft, SlotDraft, EmotionEvidenceDraft, ComparisonDraft} from './Review'

const axes = ['language','dialect','script_style','orthography'] as const
type Axis = typeof axes[number]
type Assignment = {
  actor:string; action:'first'|'second'|'adjudicate'; pool:string; ids:string[]
  taxonomy:Record<Axis|'emotion'|'intent'|'slot'|'dialogue_act',string[]>
}
type Span={start:number;end:number}
type Labels=Record<Axis,string|null> & {
  emotion:string[]
  segments:(SegmentDraft & {text:string})[]
  slots:(SlotDraft & {ownership:string})[]
  comparisons:ComparisonDraft[]
}
type Draft={annotation:Labels;version:number;reason:string;concern:string;evidence:EmotionEvidenceDraft[]}
type Packet={id:string;text:string;revision:number;draft:Draft;reviews?:unknown[];disagreements?:string[]}
type Mode='save'|'flag'|'prepare'
const stage={first:'المراجعة الأولى',second:'المراجعة الثانية',adjudicate:'التحكيم المستقل'}

async function call<T>(path:string,body?:Draft):Promise<T>{
  const res=await fetch('/desk/'+path,{
    method:body?'POST':'GET',cache:'no-store',credentials:'omit',redirect:'error',
    headers:{'x-assignment':location.hash.slice(1),'Content-Type':'application/json'},
    ...(body?{body:JSON.stringify(body)}:{})
  })
  if(!res.ok){
    const detail=await res.json().catch(()=>null)
    throw Error(typeof detail?.detail==='string'?detail.detail:'تعذّر الوصول. تحقّق من رابط التكليف ومن تشغيل الخدمة.')
  }
  return res.json()
}

function Pick({name,options,value,change}:{name:string;options:string[];value:string|null;change:(v:string)=>void}){
  return <label>{name}<select dir="ltr" value={value??''} onChange={e=>change(e.target.value)}>
    <option value="">— اختر —</option>
    {options.map(x=><option key={x}>{x}</option>)}
  </select></label>
}

export function selectedSpan(node:HTMLElement,text:string){
  const sel=window.getSelection()
  if(!sel?.rangeCount||sel.isCollapsed)return null
  const range=sel.getRangeAt(0)
  if(!node.contains(range.commonAncestorContainer))return null
  const prefix=document.createRange()
  prefix.selectNodeContents(node)
  prefix.setEnd(range.startContainer,range.startOffset)
  const i=prefix.toString().length
  const start=utf16ToCodePoint(text,i),end=utf16ToCodePoint(text,i+range.toString().length)
  return sliceCodePoints(text,start,end)===range.toString()?{start,end}:null
}

function nextId(prefix:string,used:string[]){
  let i=1
  while(used.includes(prefix+i))i++
  return prefix+i
}

export default function BlindDesk(){
  const [seat,setSeat]=useState<Assignment>()
  const [record,setRecord]=useState<Packet>()
  const [span,setSpan]=useState<Span>({start:0,end:0})
  const [error,setError]=useState('')
  const [notice,setNotice]=useState('')
  const [busy,setBusy]=useState(false)
  const [dirty,setDirty]=useState(false)
  const source=useRef<HTMLDivElement>(null)
  const current=useRef<Packet|undefined>(undefined)
  const pending=useRef(false)
  const saving=useRef<Promise<boolean>|undefined>(undefined)
  const switching=useRef(false)
  const show=(p:Packet)=>{
    current.current=p
    setRecord(p)
  }
  function edit(fn:(a:Labels,d:Draft)=>void){
    if(!current.current||switching.current)return
    const p=structuredClone(current.current)
    fn(p.draft.annotation,p.draft)
    show(p)
    pending.current=true
    setDirty(true);setNotice('');setError('')
  }

  async function save(mode:Mode):Promise<boolean>{
    if(saving.current && !(await saving.current))return false
    if(saving.current)return save(mode)
    const before=current.current
    if(!before||(!pending.current&&mode==='save'))return true
    const job=call<{version:number;folder:string|null}>('record/'+before.id+'/'+mode,before.draft)
      .then(res=>{
        const latest=current.current!
        pending.current=latest!==before
        show({...latest,draft:{...latest.draft,version:res.version}})
        setDirty(pending.current)
        setError('')
        setNotice(res.folder?'حُفظ الملف للمسؤول دون إرسال قرار · '+res.folder:'حُفظت المسودة محليًا')
        return true
      }).catch((e:Error)=>{setError(e.message);return false})
      .finally(()=>{saving.current=undefined})
    saving.current=job
    return job
  }
  async function act(mode:Mode,next?:string){
    if(switching.current)return
    switching.current=true;setBusy(true)
    try{
      if(!await save(mode))return
      if(next){
        const packet=await call<Packet>('record/'+next)
        show(packet);setSpan({start:0,end:0});setError('');setNotice('')
      }
    }catch(e){setError((e as Error).message)}
    finally{switching.current=false;setBusy(false)}
  }
  useEffect(()=>{
    call<Assignment>('assignment').then(s=>{setSeat(s);void act('save',s.ids[0])})
      .catch((e:Error)=>setError(e.message))
    const warn=(e:BeforeUnloadEvent)=>{if(pending.current){e.preventDefault();e.returnValue=true}}
    window.addEventListener('beforeunload',warn)
    return ()=>window.removeEventListener('beforeunload',warn)
  },[])
  useEffect(()=>{
    if(!dirty||error||busy)return
    const timer=setTimeout(()=>void save('save'),750)
    return ()=>clearTimeout(timer)
  },[dirty,record,error,busy])

  const index=seat?.ids.indexOf(record?.id??'')??-1
  useEffect(()=>{
    function key(e:KeyboardEvent){
      if(e.repeat||busy)return
      if((e.ctrlKey||e.metaKey)&&e.code==='KeyS'){
        e.preventDefault();void act('save')
      }
      if(e.altKey&&e.shiftKey&&['ArrowRight','ArrowLeft'].includes(e.code)){
        const id=seat?.ids[index+(e.code==='ArrowLeft'?1:-1)]
        if(id){e.preventDefault();void act('save',id)}
      }
    }
    window.addEventListener('keydown',key)
    return ()=>window.removeEventListener('keydown',key)
  },[seat,index,busy])

  if(!record||!seat)return <main className="nl p7"><p role="status">{error||'فتح التكليف…'}</p></main>
  const {text,draft}=record
  const t=seat.taxonomy,a=draft.annotation
  const quote=sliceCodePoints(text,span.start,span.end)
  const valid=Boolean(quote.trim())&&quote.trim()===quote
  const select=()=>{
    const p=source.current&&selectedSpan(source.current,text)
    if(p)setSpan(p)
  }
  function addSegment(){
    if(!valid)return
    edit(x=>{
      const segment_id=nextId('s',x.segments.map(z=>z.segment_id))
      x.segments.push({...span,text:quote,segment_id,intent:'',dialogue_act:''})
      x.segments.sort((l,r)=>l.start-r.start)
    })
  }
  function addSlot(){
    if(!valid)return
    edit(x=>{
      const slot_id=nextId('v',x.slots.map(z=>z.slot_id))
      x.slots.push({...span,value:quote,slot_id,name:'',ownership:'',segment_id:null})
      x.slots.sort((l,r)=>l.start-r.start)
    })
  }
  const emotions=a.emotion.filter(e=>!['neutral','unknown'].includes(e))
  function toggle(label:string){
    edit((x,d)=>{
      x.emotion=x.emotion.includes(label)?x.emotion.filter(e=>e!==label):
        ['neutral','unknown'].includes(label)?[label]:[...emotions,label]
      d.evidence=d.evidence.filter(e=>x.emotion.includes(e.label))
    })
  }
  const bounds=(s:Span)=><code dir="ltr">[{s.start}, {s.end})</code>
  return <div className="nl p7" dir="rtl"><main className="rv">
    <section className="nl-panel">
      <header><h1>المراجعة المستقلة · {stage[seat.action]}</h1>
        <small dir="ltr">{seat.pool} · {seat.actor} · {record.id} · r{record.revision}</small></header>
      <div className="rv-bar">
        <button disabled={busy||index<=0} onClick={()=>void act('save',seat.ids[index-1])}>السابق</button>
        <select aria-label="السجل المكلّف" disabled={busy} value={record.id} onChange={e=>void act('save',e.target.value)}>
          {seat.ids.map((id,i)=><option key={id} value={id}>{i+1} / {seat.ids.length} · {id.slice(-6)}</option>)}
        </select>
        <button disabled={busy||index>=seat.ids.length-1} onClick={()=>void act('save',seat.ids[index+1])}>التالي</button>
        <button className="nl-submit" disabled={busy} onClick={()=>void act('save')}>حفظ المسودة</button>
        <span className="rv-badge" role="status">{busy?'جارٍ التحقق…':dirty?'تغييرات غير محفوظة':notice||
          (draft.version?'مسودة محفوظة · '+draft.version:'لم تبدأ المراجعة')}</span>
      </div>
      {error&&<p className="rv-alert" role="alert">{error}</p>}
    </section>
    <div className="rv-layout">
      <aside className="nl-panel">
        <h2>النص الأصلي · {Array.from(text).length} حرفًا</h2>
        <div ref={source} className="rv-source" dir="auto" onMouseUp={select} onKeyUp={select} onTouchEnd={select}>{text}</div>
        <p className="nl-hint">ظلّل نصًا أو أدخل موضعي البداية والنهاية. النهاية غير مشمولة.</p>
        <div className="rv-item">
          {(['start','end'] as const).map(k=><label key={k}>{k}<input type="number" min="0" max={Array.from(text).length}
            value={span[k]} onChange={e=>setSpan({...span,[k]:Number(e.target.value)})}/></label>)}
          <div className="rv-quote" dir="auto">{quote||'لا يوجد تحديد'}</div>
        </div>
        <div className="rv-row-actions">
          <button disabled={!valid||busy} onClick={addSegment}>إضافة مقطع</button>
          <button disabled={!valid||busy} onClick={addSlot}>إضافة كيان</button>
          {emotions.map(label=><button key={label} disabled={!valid||busy} onClick={()=>edit((_,d)=>d.evidence.push({...span,quote,label}))}>دليل {label}</button>)}
        </div>
        <h3>دليل سريع</h3>
        <ul>
          <li>غطِّ النص كله. افصل الطلبات المستقلة ولو تكرّرت النية. أبقِ التفاصيل في طلبها.</li>
          <li>اختر no_task للحديث دون طلب، وout_of_scope للطلبات خارج المجال.</li>
          <li>لا تُصحّح النص. حدّد كل ذكر صريح مرة. للكيان المشترك اختر ambiguous ولغير المرتبط unowned.</li>
          <li>اختر المشاعر على مستوى الرسالة، ثم حدّد دليلًا لكل شعور. neutral وunknown منفردان.</li>
          <li>العربيزي طريقة كتابة. ميّز اللغة واللهجة والخط والإملاء. عند الشك اكتب سؤالًا للمسؤول.</li>
        </ul>
        <small>حفظ تلقائي بعد التعديل · Ctrl+S للحفظ · Alt+Shift مع السهمين للتنقل. لا ترسل الاختصارات قرارات.</small>
      </aside>
      <section className="nl-panel rv-editor" key={record.id}>
        {seat.action==='adjudicate'&&<div className="rv-box rv-diff">
          <h2>مواضع الاختلاف</h2>
          <p>{record.disagreements?.join(' · ')||'لا اختلاف بنيوي. افحص الأدلة واكتب قرارك المستقل.'}</p>
          <div className="p7-pair">{record.reviews?.map((v,i)=><details key={i} open><summary>المراجعة {i+1}</summary>
            <pre dir="ltr">{JSON.stringify(v,null,2)}</pre></details>)}</div>
        </div>}
        <fieldset className="rv-fieldset rv-axes" disabled={busy}><legend>خصائص الرسالة</legend>
          {axes.map(k=><Pick key={k} name={k} options={t[k]} value={a[k]} change={v=>edit(x=>{x[k]=v||null})}/>)}
        </fieldset>
        <fieldset className="rv-fieldset" disabled={busy}><legend>المشاعر والأدلة</legend>
          <div className="rv-pills">{t.emotion.map(e=><button key={e} aria-pressed={a.emotion.includes(e)} onClick={()=>toggle(e)}>{e}</button>)}</div>
          {draft.evidence.map((e,i)=><div key={i} className="rv-row-actions">{e.label} {bounds(e)} <bdi>{e.quote}</bdi>
            <button onClick={()=>edit((_,d)=>d.evidence.splice(i,1))}>حذف الدليل</button></div>)}
        </fieldset>
        <fieldset className="rv-fieldset" disabled={busy}><legend>المقاطع · {a.segments.length}</legend>
          {!a.segments.length&&<small>حدّد المقطع الأول من النص الأصلي.</small>}
          {a.segments.map((s,i)=><div key={s.segment_id} className="rv-item">
            <div className="rv-quote">{s.segment_id} {bounds(s)} <bdi>{s.text}</bdi></div>
            <Pick name="intent" options={t.intent} value={s.intent} change={v=>edit(x=>{x.segments[i]!.intent=v})}/>
            <Pick name="dialogue_act" options={t.dialogue_act} value={s.dialogue_act} change={v=>edit(x=>{x.segments[i]!.dialogue_act=v})}/>
            <button disabled={a.slots.some(z=>z.segment_id===s.segment_id)||a.comparisons.some(z=>z.segment_id===s.segment_id)}
              onClick={()=>edit(x=>x.segments.splice(i,1))}>حذف المقطع</button>
          </div>)}
        </fieldset>
        <fieldset className="rv-fieldset" disabled={busy}><legend>الكيانات والملكية · {a.slots.length}</legend>
          {a.slots.map((s,i)=><div key={s.slot_id} className="rv-item">
            <div className="rv-quote">{s.slot_id} {bounds(s)} <bdi>{s.value}</bdi></div>
            <Pick name="slot" options={t.slot} value={s.name} change={v=>edit(x=>{x.slots[i]!.name=v})}/>
            <Pick name="ownership" options={['assigned','ambiguous','unowned']} value={s.ownership}
              change={v=>edit(x=>{x.slots[i]!.ownership=v;x.slots[i]!.segment_id=null})}/>
            {s.ownership==='assigned'&&<Pick name="segment_id" options={a.segments.filter(z=>z.start<=s.start&&s.end<=z.end).map(z=>z.segment_id)}
              value={s.segment_id} change={v=>edit(x=>{x.slots[i]!.segment_id=v||null})}/>}
            <button disabled={a.comparisons.some(c=>c.participants.some(z=>z.slot_id===s.slot_id))}
              onClick={()=>edit(x=>x.slots.splice(i,1))}>حذف الكيان</button>
          </div>)}
        </fieldset>
        <fieldset className="rv-fieldset" disabled={busy}><legend>المقارنات</legend>
          <div className="rv-row-actions">{a.segments.filter(z=>z.intent==='compare_paths').map(s=>
            <button key={s.segment_id} onClick={()=>edit(x=>x.comparisons.push({
              comparison_id:nextId('c',x.comparisons.map(z=>z.comparison_id)),segment_id:s.segment_id,operation:'compare',participants:[]
            }))}>إضافة مقارنة · {s.segment_id}</button>)}</div>
          {a.comparisons.map((c,i)=><div key={c.comparison_id} className="rv-box">
            <b>{c.comparison_id} · {c.segment_id}</b> · حدّد المشاركين بترتيب ورودهم
            <div className="rv-row-actions">{a.slots.filter(s=>s.segment_id===c.segment_id&&['major','job_title','industry'].includes(s.name)).map(s=>
              <button key={s.slot_id} disabled={c.participants.some(p=>p.slot_id===s.slot_id)} onClick={()=>edit(x=>{
                const ps=x.comparisons[i]!.participants
                ps.push({participant_id:nextId('p',ps.map(z=>z.participant_id)),slot_id:s.slot_id,entity_value:s.value,
                  entity_type:s.name==='job_title'?'job':s.name})
              })}>{s.slot_id} · {s.value}</button>)}</div>
            {c.participants.map((p,j)=><div key={p.slot_id} className="rv-row-actions">{p.slot_id} · {p.entity_value}
              <button onClick={()=>edit(x=>x.comparisons[i]!.participants.splice(j,1))}>إزالة المشارك</button></div>)}
            <button onClick={()=>edit(x=>x.comparisons.splice(i,1))}>حذف المقارنة</button>
          </div>)}
        </fieldset>
        <label>سبب القرار<textarea disabled={busy} dir="auto" value={draft.reason} onChange={e=>edit((_,d)=>{d.reason=e.target.value})}/></label>
        <label>عدم يقين أو طلب تحكيم<textarea disabled={busy} dir="auto" value={draft.concern} onChange={e=>edit((_,d)=>{d.concern=e.target.value})}/></label>
        <p className="nl-hint">الطلب يحفظ ملاحظة للمسؤول محليًا. لا تجهّز القرار قبل حلّ المشكلة. لا يحدث إرسال أو اعتماد تلقائي.</p>
        <div className="rv-row-actions">
          <button disabled={busy||!draft.concern.trim()} onClick={()=>void act('flag')}>حفظ طلب تحكيم</button>
          <button disabled={busy||!!draft.concern.trim()} onClick={()=>void act('prepare')}>تحقّق وجهّز ملف المراجعة</button>
        </div>
        {error&&<p className="rv-alert">{error}</p>}
        {notice&&<p className="rv-ok">{notice}</p>}
      </section>
    </div>
  </main></div>
}
