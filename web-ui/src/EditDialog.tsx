import {useEffect,useRef,useState} from 'react'
import {editRow,initialCells,type Cells,type Hint,type ResultRow} from './labEdit'

export type Selection={row?:ResultRow;field:keyof Cells;hint?:Hint}
export type Apply=(value:string,fields:Cells,previous?:ResultRow)=>Promise<void>

export function EditDialog({target,text,apply,cancel}:{target:Selection;text:string;apply:Apply;cancel:()=>void}){
  const dialog=useRef<HTMLDialogElement>(null)
  const [fields,setFields]=useState(()=>initialCells(target.row,target.hint))
  const [error,setError]=useState('')
  const [saving,setSaving]=useState(false)
  const row=target.row
  useEffect(()=>{
    dialog.current?.showModal()
    const field=dialog.current?.querySelector<HTMLInputElement>('input[name="'+target.field+'"]')
    field?.focus()
    field?.select()
  },[target])
  async function submit(){
    setSaving(true)
    try{await apply(editRow(text,row,fields),fields,row);cancel()}
    catch(e){setError((e as Error).message);setSaving(false)}
  }
  return <dialog ref={dialog} aria-labelledby="hv-edit-title" className="hv-cell-dialog" onCancel={e=>{e.preventDefault();if(!saving)cancel()}}>
    <form onSubmit={e=>{e.preventDefault();void submit()}}>
      <h3 id="hv-edit-title">{row?'修改 · '+row.display_name:'补录检验项目'}</h3>
      {row&&<p>当前文字　{row.editor?.raw||row.evidence?.quote}</p>}
      {target.hint&&<p className="hx-warning">已按你的同版式核对记录预填缩写和单位，请核实本次原件。数值来自本次识别。</p>}
      {row?.editor?.observed_abbr&&<p className="hx-warning">{row.reason}。请对照原件确认后再应用。</p>}
      {row?.unit_suggestion&&<button type="button" className="subtle-button"
        onClick={()=>setFields({...fields,unit:row.unit_suggestion||''})}>预填放大识别的 {row.unit_suggestion}，请核对</button>}
      <div>{([['name',row?.editor?'项目缩写':'检查项目',row?.editor?'例如 WBC':'按报告填写中文名称'],
        ['value','检查结果','只填数字'],['unit','单位',row?.editor?.expected_unit?'核对是否为 '+row.editor.expected_unit:'例如 mmol/L'],
        ['range','参考范围（可留空）','例如 4-10']] as const).map(([key,label,hint])=>
        <label key={key}>{label}<input name={key} placeholder={hint} required={key!=='range'} autoComplete="off"
          inputMode={key==='value'?'decimal':'text'} value={fields[key]} maxLength={60}
          onChange={e=>setFields({...fields,[key]:e.target.value})}/></label>)}</div>
      <p>范围没拍全请留空。修改只更新核对稿，原件不变。</p>
      {error&&<p role="alert">{error}</p>}
      <footer className="hv-actions"><button className="subtle-button" disabled={saving} type="button" onClick={cancel}>取消</button>
        <button className="primary-button" disabled={saving}>{saving?'正在核对…':'应用修改'}</button></footer>
    </form>
  </dialog>
}

export function LabLearning({request}:{request:<T>(url:string,init?:RequestInit)=>Promise<T>}){
  const [rules,setRules]=useState<Hint[]>([])
  const [error,setError]=useState('')
  const load=async(rule?:Hint)=>{
    try{
      const res=await request<{rules:Hint[]}>('/api/lab-rules'+(rule?'/'+rule.layout+'/'+encodeURIComponent(rule.source):''),{method:rule?'DELETE':'GET'})
      setRules(res.rules);setError('')
    }catch{setError('读取或移除核对经验失败。')}
  }
  useEffect(()=>{void load()},[request])
  return <section className="hx-paper hv-learn"><h3>血常规核对经验</h3>
    <p>入档前勾选记住修正，同版式再遇到相同漏项时可以预填。不会记住读数和参考范围。</p>
    {rules.map(r=><div className="hv-between" key={r.layout+r.source}>
      <span>{r.source==='RDW-SC'?'RDW-SC → ':''}{r.abbr}　{r.unit} · 已核对 {r.confirmations} 次</span>
      <button type="button" className="text-button" onClick={()=>void load(r)}>移除</button></div>)}
    {error&&<p role="alert">{error}</p>}
  </section>
}
