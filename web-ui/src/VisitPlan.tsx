import { useEffect, useState } from 'react'
import type { Evidence } from './EvidenceLocation'
import { departments, flagText, flagged, followupStatus, rangeText, review, summary } from './visitReview'
import type { Followup, Plan, Source } from './visitReview'
import { FollowRoutine } from './Records'
import {visitRows,describe,filterRows,material,organize,specialties,stepNames,type Row,type Routine,type Step} from './archive'
export type { Plan } from './visitReview'

type Open = (id:string,evidence?:Evidence)=>void
type Choose = (key:string,id:string|null)=>Promise<void> | void
type VisitProps = {
  plan:Plan; open:Open; choose:Choose; synthetic?:boolean; followupsOnly?:boolean
  ask?:(text:string)=>void; calendar?:()=>void
  rows?:Row[];routine?:Routine;updateRoutine?:(s:Step[])=>Promise<void>
}

export function VisitSheet({plan,open,choose,followupsOnly=false,synthetic=false,ask,calendar,rows=[],routine,updateRoutine}:VisitProps) {
  const [year,setYear]=useState('')
  const [dept,setDept]=useState('')
  const [attention,setAttention]=useState(false)
  const [copy,setCopy]=useState('')
  const [saving,setSaving]=useState(false)
  const [error,setError]=useState('')
  const years=[...new Set([...plan.observations.map(p=>p.report_date.slice(0,4)),...rows.map(r=>r.date.slice(0,4))])].sort().reverse()
  const options=[...new Set([...rows.flatMap(r=>r.departments),...specialties])]
  const tags=new Map(rows.filter(r=>r.report&&r.department).map(r=>[r.report!.report_id,r.department]))
  const view=review(plan,year,dept,attention,followupsOnly,tags)
  const {series,alerts,all,followups,questions,scope}=view
  const scoped=visitRows(filterRows(rows,dept,'','').filter(r=>!year||r.date.startsWith(year+'-')),all,attention)
  const materials=attention?[]:scoped.filter(r=>r.entry||r.notes||r.advice||r.findings.length||!r.report?.indicators.length)
  const organized=organize(scoped,routine?.steps||[])
  if(materials.length){
    if(dept==='口腔科') questions.push('这次和上次涉及同一牙位吗？上次的处置和医嘱还需要确认什么，是否要带原片？')
    else if(!series.length)questions.push('这些记录里，哪些与本次就诊有关？是否还需要补带上次的处置记录或原片？')
  }
  questions.push(...organized.questions)
  const reports=new Set([...all.map(p=>p.report_id),...materials.map(r=>r.report?.report_id).filter(Boolean)]).size
  const output=[(synthetic?'合成示例\n':'')+summary(view),...organized.cards.flatMap(c=>[c.title,...c.lines]),
    ...materials.map(material),...(organized.cards.length?['同科不代表完成复查，同一部位也可能有多个病灶。']:[])].join('\n')
  const selected=Boolean(year||dept||attention)
  useEffect(()=>setCopy(''),[output])
  async function copyText(){
    try { await navigator.clipboard.writeText(output); setCopy('已复制清单') }
    catch { setCopy('manual') }
  }
  async function link(f:Followup,id:string|null) {
    setSaving(true);setError('')
    try { await choose(f.key,id) }
    catch { setError('关联未保存，请重新打开清单核对后再试。') }
    finally { setSaving(false) }
  }
  function askForVisit(){
    const items=series.map(s=>s.name).join('、')
    const request='我准备去'+(dept||'医院')+'复诊。请按日期整理'+(year?year+' 年':'历年')+'的'+(items||'就诊材料')+
      '，逐次比较可比的同项结果，区分上次和首次，标明原报告日期和出处。无法比较的请说明原因。'+
      '单独列出原报告中的复查要求和可能对应的后续记录，不能据此断定已复查。'+
      '最后帮我选三个值得问医生的问题。若解释术语，请把一般资料和本人的检查结果分开引用。'
    const extra=materials.length?'\n以下是本次所选资料。本人记录是个人转述，不能当作医生确认的事实。不要推断是同一病灶。\n'+materials.map(material).join('\n'):''
    const prompt=[request,...(routine?.steps||[]).map(s=>stepNames[s])].join('\n')
    if((prompt+extra).length>2000){setError('材料超过对话长度，请缩小科室或年份范围，或复制清单自行选取。');return}
    ask?.(prompt+extra)
  }
  const source=(p:Source,label:string)=><button type="button" className="hv-ref" onClick={()=>open(p.report_id,p.evidence)} aria-label={label+'，查看 '+p.report_id+' 原文'}>{label} ↗</button>
  return <section className="hv-sheet hv-review" aria-label={followupsOnly?'复查核对':'复诊准备清单'}>
    <header className="hv-between">
      <h2>{followupsOnly?'复查安排与后续检查':synthetic?'合成示例 · 复诊准备清单':'复诊清单'}</h2>
      {!followupsOnly && <div className="hv-actions">
        <button className="subtle-button" type="button" onClick={()=>window.print()}>打印</button>
        <button className="primary-button" type="button" onClick={()=>void copyText()}>{copy==='已复制清单'?copy:'复制清单'}</button>
      </div>}
    </header>
    {copy==='manual'&&<label className="field-label">浏览器无法自动复制，请选中复制<textarea readOnly rows={6} value={output} onFocus={e=>e.currentTarget.select()}/></label>}
    {!followupsOnly && <>
      <div className="vr-options vr-interactive">
        <label>复盘年份<select value={year} onChange={e=>setYear(e.target.value)}><option value="">全部年份</option>{years.map(y=><option key={y}>{y}</option>)}</select></label>
        <label>已预约的科室<select value={dept} onChange={e=>setDept(e.target.value)}><option value="">全部科室</option>{options.map(d=><option key={d}>{d}</option>)}</select></label>
        <label className="vr-check"><input type="checkbox" checked={attention} onChange={e=>setAttention(e.target.checked)}/>有超出范围的项目</label>
        {selected && <button className="hv-ref" onClick={()=>{setDept('');setYear('');setAttention(false)}}>查看全部</button>}
      </div>
      <div className="vr-scope"><strong>{scope}</strong><span>{reports} 份报告 · {materials.filter(r=>r.entry).length} 条本人记录 · {all.length} 次测量</span></div>
      {alerts.length>0 && <div className="vr-alert">
        <strong>复诊时值得核对</strong>
        {alerts.map(p=><div key={p.report_id+'-'+p.code}>{source(p,p.report_date)} {p.display_name} {p.value} {p.unit} · {flagText(p.flag)}</div>)}
        <p>标记依据各自报告的参考范围，不能单凭这一项判断原因。可准备采样条件、近期变化和用药记录，向医生确认是否需要复查。</p>
      </div>}
      {!synthetic&&routine&&updateRoutine&&<FollowRoutine rows={scoped} routine={routine} update={updateRoutine}/>}
      {organized.cards.length>0&&<section className="hx-steps"><h3>本次核对</h3>
        {organized.cards.map((card,i)=><article key={i}><strong>{card.title}</strong>{card.lines.map((l,j)=><p key={j}>{l}</p>)}</article>)}
        <small>同科不代表完成复查，同一部位也可能有多个病灶。</small>
      </section>}
      {materials.length>0&&<section className="hx-material"><h3>就诊与检查记录</h3>
        {materials.map(r=><article key={r.key}>
          <div className="hv-between"><strong>{r.date}　{r.department||r.departments.join('、')}　{r.kind}</strong>
            {r.report?<button className="hv-ref" type="button" onClick={()=>open(r.report!.report_id)}>原件 ↗</button>:<small>本人记录</small>}</div>
          {r.facility&&r.facility!=='未注明机构'&&<small>{r.facility}</small>}
          {r.notes&&<p>{r.notes}</p>}{r.advice&&<p><b>医嘱记录　</b>{r.advice}</p>}
          {r.findings.map((f,i)=><p key={i}>{describe(f)}</p>)}
        </article>)}
      </section>}
      {series.length>0&&<h3>历次检查</h3>}
      {!series.length&&!materials.length&&!followups.length&&<p role="status">这个范围内没有记录。</p>}
      {series.map(s=><article className="vr-series" key={s.code}>
        <div className="hv-between"><strong>{s.name}</strong><span>{s.rows.length>1?'首末变化　':''}{s.total}</span></div>
        {s.rows.map(({p,step},i)=><div className={'vr-row'+(flagged(p)?' vr-out':'')} key={p.report_id}>
          <div>{source(p,p.report_date)}<small>{p.facility} · {p.report_id}</small></div>
          <div><b>{p.value} {p.unit}</b><small>参考 {rangeText(p.reference_range)}</small></div>
          <div><span>{flagText(p.flag)}</span><small>{i?'较上次　'+step:'本组起点'}</small></div>
        </div>)}
      </article>)}
      {!!followups.length&&<h3>复查安排与后续检查</h3>}
    </>}
    {!!followups.length&&<p className="hv-caption">核对原计划与同项后续检查。关联可以撤销，不会改动日历。</p>}
    {followups.map(f=><article key={f.key} className="hv-follow">
      <div className="hv-between"><strong>原计划 · {f.text}</strong><span role="status" className={'hv-status '+f.status}>{followupStatus(f)}</span></div>
      <div>来自 {source(f, f.report_date+' 的报告')}{!f.due_date && ' · 日期待核对'}</div>
      {f.status==='candidate' && <p className="hv-caption">{f.due_date?'计划日当天或之后':'原报告之后'}有 {f.matches.length} 条同项结果。核对原文和检查目的后，再选择对应的一次。</p>}
      {f.status==='no_record' && <p className="hv-caption">请核对计划日期和后续报告是否已上传。没有找到记录不能说明漏检。</p>}
      {f.status==='needs_review' && <p className="hv-caption">无法确定匹配条件，请点来源报告核对检查项目和日期。</p>}
      {f.matches.map((m,j)=>{
        const picked=f.confirmed_report_id===m.report_id
        return <div className={'hv-match'+(picked?' vr-picked':'')} key={m.report_id}>
          <span>{picked?'本人关联':'候选检查 '+(j+1)}</span>{source(m,m.report_date)}
          <span>{m.display_name}　{m.value} {m.unit}</span>
          <button className="vr-interactive subtle-button" disabled={saving}
            aria-label={(picked?'撤销关联':f.confirmed_report_id?'改为关联':'关联这次检查')+' '+m.report_date+' '+m.report_id+' '+f.text}
            onClick={()=>void link(f,picked?null:m.report_id)}>{picked?'撤销关联':f.confirmed_report_id?'改为这次':'关联这次'}</button>
        </div>
      })}
    </article>)}
    {error && <p role="alert">{error}</p>}
    {!!followups.length&&<div className="vr-calendar vr-interactive">{calendar?<><span>需要提醒？请在日历核对安排日期和提前天数。</span><button type="button" className="subtle-button" onClick={calendar}>打开健康日历</button></>:<span>登录完整版后，可在「健康日历」确认个人安排并查看提醒。</span>}</div>}
    {!followupsOnly && questions.length>0 && <div className="hv-prompts"><h3>带去问医生</h3><ol>{questions.map(q=><li key={q}>{q}</li>)}</ol>
      {ask && (series.length>0||materials.length>0) && <div className="vr-interactive vr-ask"><button className="primary-button" onClick={askForVisit}>用健康助手继续整理</button>
        <p>先预览问题和所选记录，确认后才发送。助手还可查询其他已确认报告。</p></div>}
    </div>}
  </section>
}

export function PersonalVisit({request,profile,open,add,ask,calendar,rows,routine,updateRoutine}:{
  request:<T>(url:string,init?:RequestInit)=>Promise<T>; profile:string;open:Open;add:()=>void
  ask:(text:string)=>void; calendar:()=>void
  rows:Row[];routine:Routine;updateRoutine:(s:Step[])=>Promise<void>
}) {
  const [plan,setPlan] = useState<Plan>()
  const [retry,setRetry] = useState(0)
  const [failed,setFailed] = useState(false)
  const url='/api/profiles/'+encodeURIComponent(profile)+'/visit-plan'
  useEffect(()=>{
    let active=true
    setFailed(false)
    request<Plan>(url).then(data=>{if(active) setPlan(data)}).catch(()=>{if(active) setFailed(true)})
    return ()=>{active=false}
  },[url,request,retry])
  async function choose(key:string,report_id:string|null) {
    setPlan(await request<Plan>(url+'/confirmation',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({key,report_id})}))
  }
  if (failed) return <p role="alert">暂时无法读取档案。<button className="text-button" onClick={()=>setRetry(v=>v+1)}>重试</button></p>
  if (!plan) return <p role="status">正在核对报告中的日期与检查项目…</p>
  if (!plan.report_count&&!rows.length) return <div className="hv-sheet"><h2>先添加一份报告</h2><p>确认后，复查安排、可比较的指标和就诊问题会出现在这里。</p><button className="primary-button" onClick={add}>添加报告</button></div>
  return <VisitSheet plan={plan} rows={rows} routine={routine} updateRoutine={updateRoutine} open={open} choose={choose} ask={ask} calendar={calendar}/>
}
