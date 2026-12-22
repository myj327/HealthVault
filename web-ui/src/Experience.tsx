import { useEffect, useRef, useState } from 'react'
import type { Evidence } from './EvidenceLocation'
import { VisitSheet, type Plan } from './VisitPlan'
import EfficiencyTrial from './EfficiencyTrial'
import sample from './demoRecords.json'

export function Wordmark(){
  return <span className="hv-logo"><svg viewBox="0 0 40 40" aria-hidden="true">
    <rect width="40" height="40" rx="13" fill="currentColor"/>
    <path fill="none" stroke="white" strokeWidth="3.4" strokeLinecap="round" strokeLinejoin="round" d="M11 10v20M11 20h7l4 10 7-20"/>
    <circle cx="19" cy="11.5" r="2.6" fill="#cafa99"/>
  </svg><strong>Health<span>Vault</span></strong></span>
}

const plan = sample.plan as Plan
function readings(code:string) {
  return sample.records.map(record=>{
    const quote=record.text.split('\n').find(line=>line.startsWith('result|'+code+'|'))!
    return {...record, quote, value:Number(quote.split('|')[2])}
  })
}

// A fixed three-point line for the three synthetic annual reports.
function Spark({values}:{values:number[]}){
  const min=Math.min(...values), range=Math.max(...values)-min || 1
  const ys=values.map(v=>78-(v-min)*55)
  const line=ys.map((y,i)=>(i?'L':'M')+(5+145*i)+' '+y).join(' ')
  return <svg className="hv-spark" viewBox="0 0 300 98" aria-hidden="true">
    <defs><linearGradient id="hv-ink" x1="0" y1="0" x2="0" y2="1">
      <stop stopColor="currentColor" stopOpacity=".23"/><stop offset="1" stopColor="currentColor" stopOpacity="0"/>
    </linearGradient></defs>
    {[23,50,78].map(y=><path key={y} d={'M5 '+y+'H295'} stroke="currentColor" strokeOpacity=".2" strokeDasharray="2 4"/>)}
    <path d={line+'V98H5Z'} fill="url(#hv-ink)"/>
    <path d={line} stroke="currentColor" fill="none" strokeWidth="2.5" strokeLinejoin="round"/>
    {ys.map((y,i)=><circle key={i} cx={5+145*i} cy={y} r="4" stroke="currentColor" strokeWidth="2.5" fill="white"/>)}
  </svg>
}

export function Welcome({children}:{children: React.ReactNode}){
  const rows=readings('fasting_glucose')
  const latest=rows[rows.length-1].value
  const change=latest-rows[rows.length-2].value
  return <main className="hv-welcome">
    <div className="hv-landing">
      <Wordmark/>
      <div className="hv-pitch">
        <h1>带着清楚的记录，<br/>去下一次复诊。</h1>
        <p>把分散的报告放在一条时间线上。比较历年指标，核对复查安排，整理一份能查回原文的就诊清单。</p>
        <a href="?demo" className="hv-demo-btn">一键体验三年档案 <span aria-hidden="true">↗</span></a>
        <small>免登录，使用合成数据</small>
      </div>
      <div className="hv-preview" aria-label="空腹血糖三年合成示例">
        <div><span>空腹血糖　/　合成示例</span><strong>{latest} <small>mmol/L</small></strong><span>较上次{change<0?'减少':'增加'} {Math.abs(change).toFixed(1)}</span></div>
        <div><Spark values={rows.map(r=>r.value)}/><div className="hv-between">{rows.map(r=><span key={r.date}>{r.date.slice(0,4)}</span>)}</div></div>
      </div>
    </div>
    <div className="hv-login-area">{children}</div>
  </main>
}

function SourceDialog({id,evidence,onClose}:{id:string;evidence?:Evidence;onClose:()=>void}) {
  const ref=useRef<HTMLDialogElement>(null)
  const record=sample.records.find(r=>r.id===id)!
  const [,code,value,unit,low,high]=(evidence?.quote || '').split('|')
  const indicator=plan.changes.find(c=>c.code===code)
  useEffect(()=>{ref.current?.showModal()},[])
  return <dialog className="hv-modal" aria-labelledby="hv-original" ref={ref} onClose={onClose}>
    <div className="hv-between"><div><span className="hv-kicker">合成原件　/　{id}</span><h2 id="hv-original">{record.date} 检查报告</h2></div>
      <button type="button" className="subtle-button" onClick={()=>ref.current?.close()}>关闭</button></div>
    {indicator && <p className="hv-match"><strong>{indicator.display_name}　{value} {unit}</strong><span>原单参考范围 {low}–{high} {unit}</span></p>}
    <div className="hv-raw">{record.text.split('\n').map((line,i)=><div className={line===evidence?.quote?'hv-highlight':''} key={i}><span>{i+1}</span><code>{line}</code></div>)}</div>
    <p className="hv-caption">各指标依次显示代码、实测值、单位和参考范围上下限。</p>
  </dialog>
}

const tasks=[
  ['比较三年指标','选定检查，查看历次记录'],
  ['核对复查计划','对照原文与后续报告'],
  ['准备复诊清单','按年份与科室整理材料'],
]
export default function Experience({offline=false}:{offline?:boolean}){
  const [task,setTask]=useState(()=>new URLSearchParams(location.search).has('trial')?3:0)
  const [code,setCode]=useState('fasting_glucose')
  const [localPlan,setLocalPlan]=useState(plan)
  const choose=(key:string,report:string|null)=>setLocalPlan(current=>({
    ...current,followups:current.followups.map(f=>f.key===key?{...f,confirmed_report_id:report}:f),
  }))
  const [source,setSource]=useState<{id:string;evidence?:Evidence}>()
  const rows=readings(code)
  const change=plan.changes.find(c=>c.code===code)!
  const open=(id:string,evidence?:Evidence)=>setSource({id,evidence})
  return <div className="hv-demo">
    <header className="hv-demo-top"><Wordmark/><div className="hv-actions"><span className="hv-status">示例档案</span>
      {offline ? <button type="button" onClick={()=>window.location.reload()} className="subtle-button">重新体验</button>
        : <a href="?" className="subtle-button">退出体验</a>}</div></header>
    <main className="hv-demo-main">
      <aside>
        <span className="hv-kicker">2024 — 2026　/　3 份合成报告</span>
        <h1>复诊前的三件事</h1>
        <nav aria-label="体验任务">{tasks.map(([title,caption],i)=>
          <button type="button" key={title} aria-pressed={task===i} onClick={()=>setTask(i)}>
            <span>0{i+1}</span><div><strong>{title}</strong><small>{caption}</small></div>
          </button>)}</nav>
        <p>仅用合成档案，不读个人资料，不调用模型。</p>
        <button className="text-button" aria-pressed={task===3} onClick={()=>setTask(3)}>试试计时对照实验 →</button>
      </aside>
      <div className="hv-stage">
        {task===0&&<section className="hv-sheet">
          <div className="hv-between"><div><span className="hv-kicker">历年记录</span><h2>三年里，指标怎么变了？</h2></div>
            <select aria-label="切换比较指标" value={code} onChange={e=>setCode(e.target.value)}>{plan.changes.map(c=><option key={c.code} value={c.code}>{c.display_name}</option>)}</select>
          </div>
          <div className="hv-plot"><div>
            <span>最近一次 · {change.latest.report_date}</span>
            <strong>{change.latest.value} <small>{change.unit}</small></strong>
            <span>较首次 {change.absolute_change>0?'+':''}{change.absolute_change} {change.unit==='%'?'个百分点':change.unit}</span>
          </div><div><Spark values={rows.map(r=>r.value)}/><div className="hv-between">{rows.map(r=><span key={r.date}>{r.date.slice(0,4)}</span>)}</div></div></div>
          {rows.map(r=><div key={r.id} className="hv-between hv-reading"><time>{r.date}</time><strong>{r.value} {change.unit}</strong>
            <button className="hv-ref" onClick={()=>open(r.id,{quote:r.quote})} aria-label={'查看 '+r.date+' 原文'}>看原文 ↗</button></div>)}
          <div className="hv-next"><button className="primary-button" onClick={()=>setTask(1)}>核对复查计划 →</button></div>
        </section>}
        {(task===1||task===2)&&<VisitSheet key={task} plan={localPlan} choose={choose} open={open} synthetic followupsOnly={task===1}/>}
        {task===1&&<div className="hv-next"><button className="primary-button" onClick={()=>setTask(2)}>准备复诊清单 →</button></div>}
        {task===3&&<EfficiencyTrial/>}
      </div>
    </main>
    {source&&<SourceDialog {...source} onClose={()=>setSource(undefined)}/>}
  </div>
}
