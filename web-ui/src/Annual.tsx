import {useState} from 'react'
import {auditLabs,describe,readingLine,type Row} from './archive'

export default function Annual({rows,open,add,ask}:{rows:Row[];open:(id:string)=>void;add:()=>void;ask:(q:string)=>void}){
  const now=String(new Date().getFullYear())
  const years=[...new Set([now,...rows.map(r=>r.date.slice(0,4))])].sort().reverse()
  const [chosen,setYear]=useState('')
  const [copy,setCopy]=useState('')
  const year=chosen||rows[0]?.date.slice(0,4)||now
  const current=rows.filter(r=>r.date.startsWith(year+'-'))
  const labs=auditLabs(current)
  const abnormal=labs.filter(g=>g.days)
  const repeated=abnormal.filter(g=>g.days>1)
  const gaps=labs.reduce((n,g)=>n+g.gaps,0)
  const scans=current.filter(r=>r.findings.length)
  const advice=current.filter(r=>r.advice)
  const reports=current.filter(r=>r.report).length
  const total=labs.reduce((n,g)=>n+g.points.length,0)
  const overview=[
    year+' 年有 '+reports+' 份报告、'+(current.length-reports)+' 条手记，涉及 '+labs.length+' 个检验项目。' ,
    total>gaps?(abnormal.length?abnormal.length+' 项至少一次超出当次报告范围。':'有完整参考信息的读数未见超范围标记。'):'',
    repeated.length?'其中 '+repeated.map(g=>g.name).join('、')+' 在多个日期超出当次范围。':'',
    gaps?gaps+' 条读数的范围或标记待核对。':'',
    scans.length?scans.length+' 份记录含影像所见。':'',
    advice.length?advice.length+' 份记录有医嘱或计划。':'',
  ].join('')
  const summary=[overview,...labs.flatMap(g=>[g.name+' '+g.label,...g.points.map(p=>readingLine(p)+' · 报告 '+p.row.report?.report_id)]),
    ...current.filter(r=>r.notes||r.advice||r.findings.length).map(r=>[r.date,r.report?'报告 '+r.report.report_id:'本人记录',r.notes,r.advice,...r.findings.map(describe)].filter(Boolean).join(' · '))].join('\n')
  const source=(r:Row)=>r.report?<button className="text-button" type="button" onClick={()=>open(r.report!.report_id)}>看原件</button>:<small>本人记录</small>
  async function copyReview(){
    try{await navigator.clipboard.writeText(summary);setCopy('已复制')}catch{setCopy('手动复制')}
  }
  return <section className="hx-paper hv-year">
    <header className="hv-between"><h2>年度体检复盘</h2>
      <select aria-label="复盘年份" value={year} onChange={e=>{setYear(e.target.value);setCopy('')}}>{years.map(y=><option key={y} value={y}>{y} 年</option>)}</select>
    </header>
    {!current.length?<div><p>这一年还没有入档材料。</p><button className="primary-button" onClick={add}>添加报告</button></div>:<>
      <section className="hv-year-lead"><p>{overview}</p>
        <div className="hv-actions">
          <button className="primary-button" type="button" onClick={copyReview}>{copy||'复制年度总结'}</button>
          <button className="subtle-button" type="button" onClick={()=>ask('请复盘 '+year+' 年已确认的报告。先找不同日期反复超出当次参考范围的项目，再按时间列出全部读数、单位、原始范围与来源。分开列出不能比较的记录，最后结合明确医嘱列出复诊时值得询问的问题。')}>带着问题去问助手</button>
        </div>
        {copy==='手动复制'&&<textarea readOnly aria-label="年度总结" rows={6} value={summary} onFocus={e=>e.currentTarget.select()}/>}
      </section>
      {!!labs.length&&<section><h3>检验回顾 · {total} 条读数</h3>
        {labs.map((g,i)=><details key={year+g.code} open={i===0||undefined}>
          <summary>{g.name}　<small>{g.points.length} 次</small> {g.label&&<span className="hv-tag">{g.label}</span>}</summary>
          {g.delta!=null&&<p>年内末次减首次　{g.delta>0?'+':''}{g.delta} {g.points[0].unit}（仅数值差）</p>}
          {g.points.map((p,j)=><div className="hv-between" key={j}><span>{readingLine(p)}</span>{source(p.row)}</div>)}
        </details>)}
      </section>}
      {!!scans.length&&<section><h3>影像所见</h3>{scans.map(r=><div key={r.key} className="hv-between"><span>{r.date}　{r.findings.map(describe).join('、')}</span>{source(r)}</div>)}</section>}
      {!!advice.length&&<section><h3>医嘱与复查原文</h3>{advice.map(r=><div key={r.key} className="hv-between"><span>{r.date}　{r.advice}</span>{source(r)}</div>)}</section>}
      <details><summary>全年档案 · {current.length} 份</summary>
        {current.map(r=><div key={r.key} className="hv-between"><span>{r.date}　{r.departments.join('、')||r.kind}　{r.title}</span>{source(r)}</div>)}
      </details>
    </>}
  </section>
}
