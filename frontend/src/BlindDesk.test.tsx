import {cleanup,render,screen,waitFor} from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import {afterEach,expect,it,vi} from 'vitest'
import BlindDesk,{selectedSpan} from './BlindDesk'

afterEach(()=>{cleanup();vi.unstubAllGlobals()})

function fixture(action='first',conflict=false){
  const saved:Record<string,string>={}
  const request=vi.fn(async(path:string,opts:RequestInit)=>{
    if(!path.startsWith('/desk/'))throw Error('Outside review desk')
    const id=path.split('/')[3]!
    const result=(data:unknown,ok=true)=>({ok,json:async()=>data})
    if(path==='/desk/assignment')return result({actor:'fixture',action,pool:'development',ids:['one','two'],
      taxonomy:{intent:['no_task'],dialogue_act:['statement'],slot:['major'],language:['arabic'],
        dialect:['unknown'],orthography:['mixed'],script_style:['arabic_script'],emotion:['neutral','gratitude']}})
    if(opts.method==='POST'){
      if(conflict)return result({detail:'Stale assignment'},false)
      const body=JSON.parse(String(opts.body))
      body.version+=1
      saved[id]=JSON.stringify(body)
      return result({version:body.version,folder:null})
    }
    return result({text:id==='one'?'📚  شكراً':'السجل الثاني',id,revision:2,
      reviews:[{reason:'fixture disagreement'}],disagreements:['intent'],
      draft:saved[id]?JSON.parse(saved[id]):{version:0,reason:'',concern:'',evidence:[],
        annotation:{language:null,dialect:null,orthography:null,script_style:null,emotion:[],segments:[],slots:[],comparisons:[]}}})
  })
  vi.stubGlobal('fetch',request)
  render(<BlindDesk/>)
  return {request,saved}
}

it('preserves code points, keeps a blank blind form and saves before switching',async()=>{
  const user=userEvent.setup()
  const {saved}=fixture('second')
  await screen.findByText('📚 شكراً')
  expect(screen.queryByText(/fixture disagreement/)).toBeNull()
  expect((screen.getByLabelText('language') as HTMLSelectElement).value).toBe('')
  expect(screen.getByText('neutral').getAttribute('aria-pressed')).toBe('false')
  await user.type(screen.getByLabelText('start'), '3')
  await user.type(screen.getByLabelText('end'), '8')
  await user.click(screen.getByText('إضافة كيان'))
  await user.selectOptions(screen.getByLabelText('ownership'),'ambiguous')
  await user.click(screen.getByText('gratitude'))
  await user.click(screen.getByText('دليل gratitude'))
  await user.click(screen.getByText('التالي'))
  await screen.findByText('السجل الثاني')
  const body=JSON.parse(saved['one']!)
  expect(body.evidence[0]).toEqual({label:'gratitude',start:3,end:8,quote:'شكراً'})
  expect(body.annotation.slots[0]).toMatchObject({name:'',ownership:'ambiguous',segment_id:null})
  await user.click(screen.getByText('السابق'))
  await screen.findByText('دليل gratitude')
})

it('blocks navigation on a write conflict, retains uncertainty and blocks handoff',async()=>{
  const user=userEvent.setup()
  fixture('first',true)
  await user.type(await screen.findByLabelText(/عدم يقين/),'uncertain')
  expect((screen.getByText(/تحقّق وجهّز/) as HTMLButtonElement).disabled).toBe(true)
  await user.click(screen.getByText('التالي'))
  await waitFor(()=>expect(screen.getByRole('alert').textContent).toBe('Stale assignment'))
  expect((screen.getByLabelText(/عدم يقين/) as HTMLTextAreaElement).value).toBe('uncertain')
})

it('shows the pair only during adjudication and does not choose an answer',async()=>{
  fixture('adjudicate')
  await screen.findByText(/fixture disagreement/)
  expect((screen.getByLabelText('language') as HTMLSelectElement).value).toBe('')
  expect(screen.queryByText('اعتماد')).toBeNull()
})

it('converts a DOM selection after emoji into original Python offsets',()=>{
  const el=document.createElement('div')
  el.textContent='🎓  نص'
  document.body.append(el)
  const range=document.createRange()
  range.setStart(el.firstChild!,4);range.setEnd(el.firstChild!,6)
  const sel=window.getSelection()!
  sel.removeAllRanges();sel.addRange(range)
  expect(selectedSpan(el,el.textContent)).toEqual({start:3,end:5})
  sel.removeAllRanges();el.remove()
})
