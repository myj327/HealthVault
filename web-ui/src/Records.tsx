import { useEffect, useRef, useState } from 'react'
import { proposeRoutine, describe, filterRows, kinds, specialties, type Row, type Label, type Entry, type Finding, type Step, type Routine, stepNames } from './archive'

export function DepartmentField({label,update}:{label:Label;update:(value:Label)=>void}) {
  return <div className="hx-fields">
    <label>科室<input list="hv-departments" required maxLength={60} placeholder="选择或输入科室" value={label.department}
      onChange={e=>update({...label,department:e.target.value})}/></label>
    <label>资料类型<select value={label.kind} onChange={e=>update({...label,kind:e.target.value})}>
      {kinds.map(k=><option key={k}>{k}</option>)}</select></label>
  </div>
}
export function Classify({row,save}:{row:Row;save:(v:Label)=>Promise<void>}){
  const [label,setLabel]=useState<Label>({department:row.department,kind:row.kind})
  const [edit,setEdit]=useState(false)
  const [pending,setPending]=useState(false)
  const [error,setError]=useState('')
  if(!edit)return <button type="button" className="text-button" onClick={()=>setEdit(true)}>{row.department||'指定科室'} · {row.kind}　编辑</button>
  return <form className="hx-form" onSubmit={async e=>{
    e.preventDefault();setPending(true);setError('')
    try{await save(label);setEdit(false)}catch(e){setError((e as Error).message)}finally{setPending(false)}
  }}>
    <DepartmentField label={label} update={setLabel}/>
    {error&&<p role="alert">{error}</p>}
    <div className="hv-actions"><button className="primary-button" disabled={pending||!label.department.trim()}>保存分类</button>
      <button type="button" className="text-button" onClick={()=>setEdit(false)}>取消</button></div>
  </form>
}
function RecordEditor({initial,save,close}:{initial:Entry;save:(entry:Entry)=>Promise<void>;close:()=>void}){
  const dialog=useRef<HTMLDialogElement>(null)
  const [entry,set]=useState(initial)
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  useEffect(()=>{dialog.current?.showModal()},[])
  function change(i:number,patch:Partial<Finding>) {
    set({...entry,findings:entry.findings.map((f,index)=>i===index?{...f,...patch}:f)})
  }
  return <dialog className="hx-dialog" ref={dialog} onCancel={e=>{e.preventDefault();if(!busy)close()}} aria-labelledby="hx-entry-title">
    <form className="hx-form" onSubmit={async e=>{
      e.preventDefault()
      if(!entry.notes.trim()&&!entry.advice.trim()&&!entry.findings.length){setError('请填一项就诊内容、医嘱或检查所见。');return}
      setBusy(true);setError('')
      try{await save(entry);close()}catch(e){setError((e as Error).message)}finally{setBusy(false)}
    }}>
      <div className="hv-between"><h2 id="hx-entry-title">{entry.version?'编辑':'手动添加'}记录</h2><button type="button" className="text-button" disabled={busy} onClick={close}>取消</button></div>
      <DepartmentField label={{department:entry.department,kind:entry.kind}} update={v=>set({...entry,...v})}/>
      <div className="hx-fields"><label>就诊日期<input type="date" required value={entry.date_of_visit} onChange={e=>set({...entry,date_of_visit:e.target.value})}/></label>
        <label>医院或诊所<input placeholder="选填" maxLength={120} value={entry.facility} onChange={e=>set({...entry,facility:e.target.value})}/></label></div>
      <label>就诊记录<textarea rows={3} maxLength={8000} value={entry.notes} placeholder="症状、检查或处理经过" onChange={e=>set({...entry,notes:e.target.value})}/></label>
      <label>医嘱或批注<textarea rows={2} maxLength={4000} value={entry.advice} placeholder="按原话记录，可留空" onChange={e=>set({...entry,advice:e.target.value})}/></label>
      {entry.findings.map((f,i)=><fieldset key={i}><legend>所见 {i+1}</legend>
        <div className="hx-fields">
          <label>名称<input required maxLength={50} placeholder="结节、斑块等" value={f.label} onChange={e=>change(i,{label:e.target.value})}/></label>
          <label>部位或牙位<input required maxLength={100} value={f.site} onChange={e=>change(i,{site:e.target.value})}/></label>
          <label>侧别<select value={f.side} onChange={e=>change(i,{side:e.target.value})}>{['未注明','左','右','双侧'].map(v=><option key={v}>{v}</option>)}</select></label>
          <label>原文描述<select value={f.state} onChange={e=>change(i,{state:e.target.value})}>{['待核对','有','未见'].map(v=><option key={v}>{v}</option>)}</select></label>
          {f.state!=='未见'&&<><label>大小与单位<input maxLength={80} value={f.size} onChange={e=>change(i,{size:e.target.value})}/></label>
            <label>形态、边界等<input maxLength={240} value={f.shape} onChange={e=>change(i,{shape:e.target.value})}/></label></>}
        </div>
        <button type="button" className="text-button" onClick={()=>set({...entry,findings:entry.findings.filter((_,j)=>i!==j)})}>移除此项</button>
      </fieldset>)}
      {entry.findings.length<30&&<button type="button" className="subtle-button" onClick={()=>set({...entry,findings:[...entry.findings,{site:'',side:'未注明',label:'',state:'待核对',size:'',shape:''}]})}>＋ 添加检查所见</button>}
      {error&&<p role="alert">{error}</p>}
      <div className="hv-between"><small>保存为本人记录，不会自动设提醒</small><button className="primary-button" disabled={busy||!entry.department.trim()}>保存记录</button></div>
    </form>
  </dialog>
}
type Props={rows:Row[];add:()=>void;pending:{token:string;image_filename:string|null;source_id:string}[];resume:(s:string)=>void;save:(v:Entry)=>Promise<void>;open:(id:string)=>void}
export function Records({rows,add,pending,resume,save,open}:Props){
  const [draft,setDraft]=useState<Entry>()
  const [dept,department]=useState('')
  const [kind,type]=useState('')
  const [query,search]=useState('')
  const clear=()=>{department('');type('');search('')}
  const filtered=filterRows(rows,dept,kind,query)
  const options=new Set([...rows.flatMap(r=>r.departments),...specialties,'未分类'])
  return <section className="hx-archive">
    <div className="hx-bar"><div className="hv-actions">
      <button className="primary-button" onClick={add}>＋ 上传报告</button>
      <button className="subtle-button" onClick={()=>setDraft({id:crypto.randomUUID(),department:dept==='未分类'?'':dept,kind:kind||'门诊病历',date_of_visit:'',facility:'',notes:'',advice:'',findings:[],version:0})}>手动记录</button></div>
      {pending.length>0&&<button className="hx-pending" onClick={()=>resume(pending[0].token)}>{pending.length} 份待核对　继续核对 →</button>}
    </div>
    <div className="hx-paper">
      <div className="hx-filters">
        <select aria-label="按科室筛选" value={dept} onChange={e=>department(e.target.value)}><option value="">全部科室</option>{[...options].map(d=><option key={d}>{d}</option>)}</select>
        <select aria-label="按资料类型筛选" value={kind} onChange={e=>type(e.target.value)}><option value="">全部类型</option>{kinds.map(k=><option key={k}>{k}</option>)}</select>
        <input type="search" placeholder="搜索项目、医院、医嘱" aria-label="搜索档案" value={query} onChange={e=>search(e.target.value)}/>
        {Boolean(query||kind||dept)&&<button className="text-button" onClick={clear}>清除</button>}
      </div>
      {filtered.map(r=>{
        const section=r.department||(r.departments.length?'相关 · '+(dept||r.departments.slice(0,2).join('、')):'未分类')
        const label=<><time>{r.date}</time><span className="hx-brief"><strong>{section}　{r.kind}</strong>
          <small>{r.facility&&r.facility!=='未注明机构'?r.facility+' · ':''}{r.title}</small></span><span>{r.entry?'本人记录':'查看原件'}　›</span></>
        return r.entry?<details className="hx-entry" key={r.key}><summary className="hx-row">{label}</summary>
          {r.notes&&<p>{r.notes}</p>}{r.advice&&<p><b>医嘱记录　</b>{r.advice}</p>}
          {r.findings.map((f,i)=><p key={i}>{describe(f)}</p>)}
          <button type="button" className="text-button" onClick={()=>setDraft(r.entry)}>编辑记录</button>
        </details>:<button key={r.key} className="hx-row" onClick={()=>open(r.report!.report_id)}>{label}</button>
      })}
      {!filtered.length&&<p className="hx-empty">{rows.length?'没有符合条件的记录。':'上传报告，或手动记录一次就诊。'}</p>}
    </div>
    {draft&&<RecordEditor initial={draft} close={()=>setDraft(undefined)} save={async v=>{
      await save({...v,findings:v.findings.map(f=>f.state==='未见'?{...f,size:'',shape:''}:f)});clear()
    }}/>}
  </section>
}
export function FollowRoutine({routine,update,rows}:{rows:Row[];routine:Routine;update:(steps:Step[])=>Promise<void>}){
  const [note,setNote]=useState('')
  const proposal=proposeRoutine(note,rows,routine.steps)
  const [err,setErr]=useState('')
  const [saving,pending]=useState(false)
  async function revise(steps:Step[]){
    pending(true);setErr('')
    try{await update(steps);setNote("")}catch(e){setErr((e as Error).message)}finally{pending(false)}
  }
  return <details className="hx-skill vr-interactive"><summary>调整整理方式{routine.steps.length?' · 已记住 '+routine.steps.length+' 项':''}</summary>
    <p>只记住整理步骤。下次打开会根据新资料重新整理。</p>
    <label>用一句话纠正步骤
      <input type="text" maxLength={180} placeholder={rows.filter(r=>r.findings.some(f=>f.label==='斑块'&&f.size)).length>=2?'我看不出两次斑块量的是不是同一处':'先找反复异常的指标，再列医嘱和同科后续材料'}
        value={note} onChange={e=>setNote(e.target.value)}/>
    </label>
    {note.trim()&&(proposal?<div className="hx-proposal">
      <b>试排结果　{proposal.steps.map(s=>stepNames[s]).join(' → ')}</b>
      <p>核对分组从 {proposal.before} 组变为 {proposal.preview.length} 组。只保存步骤，不保存这句话。</p>
      {proposal.preview.map((c,i)=><div key={i}><strong>{c.title}</strong>{c.lines.map((l,j)=><p key={j}>{l}</p>)}</div>)}
      {proposal.steps.includes('review_plaque_scope')&&proposal.questions.map(q=><p key={q}>{q}</p>)}
      <button className="primary-button" disabled={saving} onClick={()=>void revise(proposal.steps)}>采用并记住</button>
    </div>:<p>未得到可试排的新步骤。请确认当前有对应材料，或直接选择下列操作。</p>)}
    {(Object.keys(stepNames) as Step[]).map(step=><label key={step}><input type="checkbox" disabled={saving} checked={routine.steps.includes(step)}
      onChange={e=>void revise(e.target.checked?[...routine.steps,step]:routine.steps.filter(s=>s!==step))}/> {stepNames[step]}</label>)}
    {!!routine.version&&<button type="button" className="text-button" disabled={saving} onClick={()=>void revise(routine.previous)}>恢复上一版</button>}
    {err&&<p role="alert">{err}</p>}
  </details>
}
