import { useEffect, useState } from 'react'
import type { Evidence } from './EvidenceLocation'

export type Source = { report_id: string; report_date: string; evidence: Evidence }
type Point = Source & { value: number; unit: string; display_name: string }
export type Plan = {
  report_count: number
  changes: Array<{code:string;display_name:string;unit:string;earliest:Point;latest:Point;absolute_change:number}>
  followups: Array<Source & {text:string;due_date:string|null;status:string;matches:Point[]}>
  questions: string[]
  gaps: string[]
}

const statusText: Record<string, string> = {
  candidate: '找到可能对应的记录', no_record: '暂无符合日期的记录', needs_review: '需人工核对'
}
function followupStatus(f:Plan['followups'][number]) {
  if (f.status==='no_record' && !f.due_date) return '暂无后续同项记录'
  return statusText[f.status] || '待核对'
}
function delta(n:number, unit:string) {
  return (n > 0 ? '+' : '') + n + ' ' + (unit === '%' ? '个百分点' : unit)
}
function summary(p:Plan) {
  return [
    '复诊准备清单（' + p.report_count + ' 份报告）',
    ...p.changes.map(c => [c.display_name, ...[c.earliest,c.latest].map(t=>t.report_date+' '+t.value+' '+c.unit+'（'+t.report_id+'）'), '变化 '+delta(c.absolute_change,c.unit)].join('  ')),
    ...p.gaps,
    ...p.followups.flatMap(f=>['原计划（'+f.report_date+'，'+f.report_id+'）'+f.text+' · '+followupStatus(f),
      ...f.matches.map(t=>'  待核对 '+t.report_date+' '+t.display_name+' '+t.value+' '+t.unit+'（'+t.report_id+'）')]),
    ...p.questions.map(q=>'想问医生　'+q),
    '仅整理档案，匹配结果需与原件核对，不能证明已按计划复查。',
  ].join('\n')
}

type Open = (id:string,evidence?:Evidence)=>void

export function VisitSheet({plan,open,followupsOnly=false,synthetic=false}:{plan:Plan;open:Open;followupsOnly?:boolean;synthetic?:boolean}) {
  const [copy, setCopy] = useState('')
  async function copyText(){
    try { await navigator.clipboard.writeText((synthetic ? '合成示例\n' : '')+summary(plan)); setCopy('已复制清单') }
    catch { setCopy('manual') }
  }
  const source = (p:Source, label:string) =>
    <button type="button" className="hv-ref" onClick={()=>open(p.report_id,p.evidence)} aria-label={label+'，查看 '+p.report_id+' 原文'}>{label} ↗</button>
  return <section className="hv-sheet" aria-label={followupsOnly?'复查核对':'复诊准备清单'}>
    <header className="hv-between">
      <div><span className="hv-kicker">{synthetic?'合成示例':'已确认档案'}　/　{plan.report_count} 份报告</span>
        <h2>{followupsOnly?'复查安排与后续检查':'复诊准备清单'}</h2></div>
      {!followupsOnly && <div className="hv-actions">
        <button className="subtle-button" type="button" onClick={()=>window.print()}>打印</button>
        <button className="primary-button" type="button" onClick={()=>void copyText()}>{copy==='已复制清单'?copy:'复制清单'}</button>
      </div>}
    </header>
    {copy==='manual'&&<label className="field-label">浏览器无法自动复制，请选中复制<textarea readOnly rows={6} value={(synthetic?'合成示例\n':'')+summary(plan)} onFocus={e=>e.currentTarget.select()}/></label>}
    {!followupsOnly && <>
      <h3>指标变化</h3>
      <p className="hv-caption">各项比较最早与最近一次同单位结果，点日期核对报告。</p>
      {plan.changes.map(c=><div className="hv-change" key={c.code}>
        <strong>{c.display_name}<small>{c.unit}</small></strong>
        {[c.earliest,c.latest].map(p=><div key={p.report_id}>{source(p,p.report_date)}<b>{p.value}</b></div>)}
        <strong><small>首末变化</small>{delta(c.absolute_change,c.unit)}</strong>
      </div>)}
      {!plan.changes.length && <p>暂时没有可以直接比较的两次结果。</p>}
      {plan.gaps.length>0 && <div className="hv-gaps"><strong>还需核对</strong>{plan.gaps.map((g,i)=><p key={i}>{g}</p>)}</div>}
    </>}
    {!followupsOnly && <h3>复查安排与后续检查</h3>}
    <p className="hv-caption">复查安排取自原报告。这里帮你找后来的同项检查，不会自动判定已完成。{synthetic?'登录后可在「健康日历」为自己的安排设置提醒。':'如需提醒，请到「健康日历」确认安排。'}</p>
    {!plan.followups.length && <p>已确认的报告中暂未提取到明确复查计划。</p>}
    {plan.followups.map((f,i)=><article key={f.report_id+i} className="hv-follow">
      <div className="hv-between"><strong>原计划 · {f.text}</strong><span className={'hv-status '+f.status}>{followupStatus(f)}</span></div>
      <div>来自 {source(f, f.report_date+' 的报告')}{!f.due_date && ' · 未提取到明确复查日期'}</div>
      {f.status==='candidate' && <p className="hv-caption">{f.due_date?'计划日当天或之后':'原报告之后'}有 {f.matches.length} 条同项结果。点日期看原文，核对检查目的。</p>}
      {f.status==='no_record' && <p className="hv-caption">{f.due_date?'可能还没到计划日，或后续报告尚未上传。':'请核对是否还有未上传的报告。'}仅凭档案无法判断是否漏检。</p>}
      {f.status==='needs_review' && <p className="hv-caption">无法确定匹配条件，请点来源报告核对检查项目和日期。</p>}
      {f.matches.map((m,j)=><div className="hv-match" key={j}><span>候选检查 {j+1}</span>{source(m,m.report_date)} <span>{m.display_name}　{m.value} {m.unit}</span></div>)}
    </article>)}
    {!followupsOnly && plan.questions.length>0 && <div className="hv-prompts"><h3>带去问医生</h3><ol>{plan.questions.map(q=><li key={q}>{q}</li>)}</ol></div>}
    <p className="hv-caption hv-foot">仅供整理档案和沟通使用，请以原始报告与医生意见为准。</p>
  </section>
}

export function PersonalVisit({request,profile,open,add}:{request:<T>(url:string)=>Promise<T>;profile:string;open:Open;add:()=>void}) {
  const [plan,setPlan] = useState<Plan>()
  const [retry,setRetry] = useState(0)
  const [failed,setFailed] = useState(false)
  useEffect(()=>{
    let active=true
    setFailed(false)
    request<Plan>('/api/profiles/'+encodeURIComponent(profile)+'/visit-plan')
      .then(data=>{if(active) setPlan(data)}).catch(()=>{if(active) setFailed(true)})
    return ()=>{active=false}
  },[profile,request,retry])
  if (failed) return <p role="alert">暂时无法读取档案。<button className="text-button" onClick={()=>setRetry(v=>v+1)}>重试</button></p>
  if (!plan) return <p role="status">正在核对报告中的日期与检查项目…</p>
  if (!plan.report_count) return <div className="hv-sheet"><h2>先添加一份报告</h2><p>确认后，复查安排、可比较的指标和就诊问题会出现在这里。</p><button className="primary-button" onClick={add}>添加报告</button></div>
  return <VisitSheet plan={plan} open={open}/>
}
