import {cleanup, render, screen} from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import {afterEach, describe, expect, it, vi} from 'vitest'
import Workspace from './Workspace'

afterEach(()=>{cleanup();vi.unstubAllGlobals()})
describe('local multilingual workspace',()=>{
  it('offers the unfiltered control and compares MARBERT with Qwen without losing the original text',async()=>{
    const user=userEvent.setup()
    const text='  شكراً!'
    const fetcher=vi.fn().mockResolvedValue({ok:true,json:async()=>({text,results:[
      {model:'marbert',latency_ms:10,prediction:{reference:'F',device:'cpu',filtered_count:1,
        segments:[{segment_id:'s1',value:'شكراً!',intent:'no_task',dialogue_act:'thanks',start:2,end:8}],slots:[],emotion:[{label:'gratitude',evidence:null}],emotion_status:'uncalibrated',
        native_emotion_scores:{gratitude:.83},language_candidates:[['ar',.9]],warnings:[]}},
      {model:'qwen',latency_ms:5,prediction:null,error:'local_service_unavailable'}]})})
    vi.stubGlobal('fetch',fetcher)
    render(<Workspace/>)
    expect(screen.queryByText('MARBERT · Unfiltered')).toBeNull()
    expect(screen.getAllByRole('button',{pressed:false})).toHaveLength(2)
    expect(screen.getByRole('button',{pressed:true}).textContent).toBe('MARBERT · Multi-task')
    await user.click(screen.getByText('لوحة التقييم'))
    await user.click(screen.getByText('تجربة ترشيح الكيانات في MARBERT'))
    await user.click(screen.getByRole('button',{name:'MARBERT · Unfiltered'}))
    await user.type(screen.getByRole('textbox'),text)
    await user.click(screen.getByText('حلّل الرسالة'))
    expect(JSON.parse(fetcher.mock.calls[1]![1].body)).toEqual({text,model:'marbert_control'})
    await user.click(screen.getByText('مقارنة النماذج'))
    await user.click(screen.getByRole('button',{name:'MARBERT + Qwen'}))
    await user.type(screen.getByRole('textbox'),text)
    await user.click(screen.getByText('قارن النتائج'))
    expect(JSON.parse(fetcher.mock.calls[2]![1].body)).toEqual({text,model:'marbert_qwen'})
    expect(await screen.findByText(/تقديرات غير معايرة/)).toBeTruthy()
    expect(screen.getByText('0.8300')).toBeTruthy()
    expect(screen.getByRole('alert')).toBeTruthy()
  })
  it('compares multiple segments, surfaces failures and evidence independently',async()=>{
    const user=userEvent.setup()
    const fetcher=vi.fn().mockResolvedValue({ok:true,json:async()=>({text:'Hi! Thanks!', results:[
      {model:'arabert',latency_ms:18.23,prediction:null,error:'invalid_or_unmappable'},
      {model:'qwen',latency_ms:100,prediction:{
        segments:[{segment_id:'s1',value:'Hi!',intent:'no_task',dialogue_act:'greeting',start:0,end:3},
          {segment_id:'s2',value:'Thanks!',intent:'no_task',dialogue_act:'thanks',start:4,end:11}],
        emotion:[{label:'gratitude',evidence:{start:4,end:10,value:'Thanks'}}],language:'english',
        script_style:'latin_script',dialect:'not_applicable',slots:[],unmapped:0}}]})})
    vi.stubGlobal('fetch',fetcher)
    render(<Workspace/>)
    await user.click(screen.getByText('مقارنة النماذج'))
    await user.click(screen.getByText('AraBERT + Qwen'))
    await user.type(screen.getByRole('textbox'),'Hi! Thanks!')
    await user.click(screen.getByText('قارن النتائج'))
    expect(await screen.findAllByText('no_task')).toHaveLength(2)
    expect(screen.getByText('الطلبات · 0')).toBeTruthy()
    expect(screen.getByText('gratitude')).toBeTruthy()
    expect(screen.getByText('[4, 10)')).toBeTruthy()
    expect(screen.getByRole('alert')).toBeTruthy()
    expect(JSON.parse(fetcher.mock.calls[0]![1].body).model).toBe('both')
  })
  it('keeps unavailable evaluation distinct from weak results',async()=>{
    vi.stubGlobal('fetch',vi.fn().mockRejectedValue(Error()))
    render(<Workspace/>)
    await userEvent.click(screen.getByText('لوحة التقييم'))
    expect(await screen.findByText(/التقرير التاريخي غير متاح/)).toBeTruthy()
    expect(screen.getByText(/التقييم البشري المستقل غير متاح/)).toBeTruthy()
    expect(screen.getByText('75.98%')).toBeTruthy()
    expect(screen.getAllByText('N/A')).toHaveLength(4)
  })
  it('checks code points, escapes markup and refuses a mismatched entity',async()=>{
    const user=userEvent.setup()
    const text='🎓 <b>طب</b>'
    const slot={name:'major',value:'طب',start:5,end:7,segment_id:'s1'}
    const fetcher=vi.fn().mockImplementation(async()=>({ok:true,json:async()=>({text,results:[{
      model:'marbert',latency_ms:9,error:null,prediction:{
        segments:[{segment_id:'s1',start:0,end:11,value:text,intent:'ask_tuition_fees',dialogue_act:'question'}],
        slots:[slot],emotion:null,script_style:'mixed_arabic_latin'}}]})}))
    vi.stubGlobal('fetch',fetcher)
    const {container}=render(<Workspace/>)
    await user.type(screen.getByRole('textbox'),text)
    await user.click(screen.getByText('حلّل الرسالة'))
    expect(JSON.parse(fetcher.mock.calls[0]![1].body).model).toBe('marbert')
    expect(container.querySelector('mark')?.textContent).toBe('طب')
    expect(container.querySelector('.nl-source')?.textContent).toBe(text)
    expect(container.querySelector('.nl-source b')).toBeNull()
    slot.start++
    await user.click(screen.getByText('حلّل الرسالة'))
    expect(await screen.findByRole('alert')).toBeTruthy()
    expect(container.querySelector('mark')).toBeNull()
  })
  it('displays only the aggregate snapshot',async()=>{
    const mock=vi.fn().mockResolvedValue({ok:true,json:async()=>({
      counts:{messages:2016},splits:{train:{messages:1411,segments:20,slots:7}},distribution:{},approved:0,human_reviewed:0,
    })})
    vi.stubGlobal('fetch',mock)
    render(<Workspace/>)
    await userEvent.click(screen.getByText('البيانات والمنهجية'))
    expect(await screen.findByText(/2016/)).toBeTruthy()
    expect(mock.mock.calls[0]![0]).toBe('/api/dataset-summary')
  })
})
