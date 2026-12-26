import { useRef, useState } from 'react'
import EvidenceLocation, {type Evidence} from './EvidenceLocation'
import {flagText, rangeText} from './visitReview'
import {describe,imageFinding,type ImageItem} from './archive'
import type {Draft} from './App'

import {EditDialog,type Apply,type Selection} from './EditDialog'
import type {Hint,ResultRow} from './labEdit'

export function OriginalImage({url,alt}:{url:string;alt:string}) {
  const dialog=useRef<HTMLDialogElement>(null)
  const [zoom,setZoom]=useState(1)
  return <div className="rv-photo">
    <button type="button" onClick={()=>{setZoom(1);dialog.current?.showModal()}}>
      <img src={url} alt={alt}/><span>点击放大原图</span>
    </button>
    <dialog className="rv-dialog" ref={dialog} aria-label="原始报告大图">
      <div className="hv-between"><div className="hv-actions">
        <button type="button" className="subtle-button" disabled={zoom<=1} onClick={()=>setZoom(z=>z-0.5)}>缩小</button>
        <span>{zoom*100}%</span>
        <button type="button" className="subtle-button" disabled={zoom>=3} onClick={()=>setZoom(z=>z+0.5)}>放大</button>
      </div><button type="button" className="primary-button" onClick={()=>dialog.current?.close()}>关闭</button></div>
      <div className="rv-pan" tabIndex={0} aria-label="滚动查看报告细节"><img style={{width:zoom*100+'%'}} src={url} alt={alt}/></div>
    </dialog>
  </div>
}

export function ResultTable({items,url,pdf,edit,hints=[]}:{items:ResultRow[];url?:string|null;pdf?:boolean;edit?:(selection:Selection)=>void;hints?:Hint[]}) {
  const [dismissed,dismiss]=useState<string[]>([])
  return <table className="rv-results hv-labs" aria-label="检查结果与报告参考范围">
    <thead><tr>{['检查项目','结果','单位','参考范围','对照结果'].map(h=><th key={h} scope="col">{h}</th>)}</tr></thead>
    <tbody>{items.map((item,i)=>{
      const hint=hints.find(h=>!dismissed.includes(h.source)&&h.source===item.code)
      const unknown=item.flag==='unknown'
      const hasLimits=item.reference_range?.lower!=null&&item.reference_range.upper!=null
      const cell=(field:Selection['field'],label:string,value:string)=>edit?
        <button type="button" className="hv-cell" aria-label={'修改'+item.display_name+'的'+label+'，'+value}
          onClick={()=>edit({row:item,field})}>{value}</button>:value
      return <tr key={item.code+i}>
        <th scope="row">{item.source_label||item.display_name} {item.editor&&<small>{item.editor.observed_abbr||item.editor.abbr}</small>}
          {edit&&<button type="button" className="text-button hx-correct" onClick={()=>edit({row:item,field:'name'})}>修改</button>}
          {item.evidence?.quote && <EvidenceLocation evidence={item.evidence} imageUrl={url} pdf={pdf}/>}
          {hint&&edit&&<><button className="hv-cell" type="button" onClick={()=>edit({row:item,field:'unit',hint})}>按上次核对预填 {hint.abbr} · {hint.unit}</button><button className="text-button" type="button" onClick={()=>dismiss([...dismissed,hint.source])}>本次忽略</button></>}</th>
        <td data-label="结果">{cell('value','结果',item.editor?.value||String(item.value))}</td>
        <td data-label="单位" className={!item.unit?'hv-missing':''}>
          {cell('unit','单位',item.unit||(item.unit_suggestion?'放大后疑似 '+item.unit_suggestion+'，请核对':'! 缺单位'))}</td>
        <td data-label="参考范围" className={unknown&&!hasLimits?'hv-missing':''}>
          {cell('range','参考范围',unknown&&!hasLimits?'! '+(item.range_note||'范围未读全'):rangeText(item.reference_range))}</td>
        <td data-label="对照结果" className={item.reason?'hv-missing':item.flag==='high'||item.flag==='low'?'rv-mark':''}>
          {item.reason|| (unknown?'不判高低':flagText(item.flag))}</td>
      </tr>
    })}</tbody>
  </table>
}

export function ReportNotes({text,items=[]}:{text:string;items?:{original_text:string}[]}) {
  // Preserve labelled lines as transcribed. No clinical inference and no automatic scheduling.
  const lines=text.split(/\r?\n/)
  const notes=lines.filter(line=>/^\s*(?:超声所见|超声提示|检查所见|影像所见|检查结论|主诉|现病史|体格检查|门诊诊断|初步诊断|诊断|批注|医生批注|医师批注|医嘱|医生建议|建议|检查建议|处理意见|医生意见|医师意见|复诊计划|复查计划|随访计划|诊断意见|备注)\s*[:：]\s*\S/.test(line))
  for(const item of items) if(item.original_text&&!notes.some(n=>n.includes(item.original_text)))notes.push(item.original_text)
  const split=lines.flatMap((line,i)=>{
    const next=lines[i+1]?.trim()
    if(next&&/^(?:超声提示|影像提示|检查结论)\s*[:：]\s*\S/.test(line)
      &&/^[左右双][\u4e00-\u9fff]{2,20}[。.]?$/.test(next))return ['相邻一行　'+next]
    if(!next||!/^\s*(?:超声提示|检查结论|门诊诊断|临床诊断|医嘱|处理|主诉|现病史)\s*[:：]\s*$/.test(line)||/[:：]/.test(next))return []
    return [line+' '+next]
  })
  if (!notes.length&&!split.length) return null
  return <section className="rv-notes"><h3>病历、检查所见与医嘱原文</h3>
    {notes.map((line,i)=><p key={i}>{line}</p>)}
    {split.map((line,i)=><p key={'split'+i} className="hv-missing">! 原文分行，请对照原件核实　{line}</p>)}
  </section>
}

export function SourceFile({url,pdf,text}:{url?:string|null;pdf?:boolean;text?:string|null}) {
  if(!url)return text?<section className="hx-raw"><h3>上传的原始文字</h3><p>{text}</p></section>:null
  const page=pdf?url.replace(/\/(image|original)(?=\?|$)/,'/pages/1'):url
  return <div className="hx-source">
    <div className="hv-between"><h3>{pdf?'PDF 首页':'报告原图'}</h3>
      <a href={url} target="_blank" rel="noreferrer">{pdf?'查看完整 PDF':'打开原图'} ↗</a></div>
    <OriginalImage url={page} alt={pdf?'PDF 第一页':'上传的照片或截图'}/>
  </div>
}

export function ImageResults({items,url,pdf}:{items?:ImageItem[];url?:string|null;pdf?:boolean}){
  if(!items?.length)return null
  return <section className="hx-images"><h3>影像所见</h3>
    {items.map((f,i)=><article key={i}>
      <strong>{describe(imageFinding(f))}</strong>
      <p>{f.evidence?.quote}</p>
      {url&&f.evidence&&<EvidenceLocation evidence={f.evidence} imageUrl={url} pdf={pdf}/>}
    </article>)}
  </section>
}

export function CheckReport({draft,text,apply,edit,reviewed,mark,model,consent,save,recheck,confirm,ready,busy,leave}:{
  draft:Draft|null;text:string;edit:(value:string)=>void;reviewed:boolean;mark:(v:boolean)=>void
  model:boolean;consent:(v:boolean)=>void;save:()=>void;recheck:()=>void;confirm:(remember:boolean)=>void;apply:Apply;ready:boolean;busy:boolean;leave:()=>void
}){
  const raw=useRef<HTMLTextAreaElement>(null)
  const panel=useRef<HTMLDetailsElement>(null)
  const p=draft?.preview
  const [selection,select]=useState<Selection>()
  const [remember,setRemember]=useState(false)
  const url=draft?.image_url
  const pdf=draft?.input_kind==='pdf'
  const complete=p?.indicators||[]
  const partial=p?.review_rows||[]
  const unknown=complete.filter(r=>r.flag==='unknown').length
  const missing=p?.issues?.some(issue=>issue.code==='missing_report_date')
  const dateLine=/\n检查日期：(\d{4}-\d{2}-\d{2})$/
  const changed=!!draft&&draft.report_text!==text
  const locked=busy||!!draft?.archived_at
  function fix(row?:Pick<ResultRow,"evidence">){
    if(!panel.current||!raw.current)return
    panel.current.open=true
    const quote=row?.evidence?.quote
    raw.current.focus()
    if(quote){
      const offset=row?.evidence?.span_start
      const start=offset==null?text.indexOf(quote):Array.from(text).slice(0,offset).join('').length
      if(start!==-1&&text.startsWith(quote,start)){
        raw.current.setSelectionRange(start,start+quote.length)
        raw.current.scrollTop=Math.max(0,(text.slice(0,start).split('\n').length-4)*25)
      }
    }
    raw.current.scrollIntoView({block:'center'})
  }
  const review=<details ref={panel} className="hx-original" open={!p||undefined}>
    <summary>{url?'修改识别文字':'粘贴或编辑报告原文'}</summary>
    <textarea ref={raw} aria-label="核对报告文字" disabled={locked} value={text} rows={9} placeholder="粘贴报告全文，包括日期、结果、单位和参考范围" onChange={e=>edit(e.target.value)}/>
    {draft?.original_text && draft.original_text!==text&&<details><summary>{url?'最初识别的文字':'上传时的原文'}</summary><pre>{draft.original_text}</pre></details>}
  </details>
  return <div className="hx-review source-fields">
    {selection&&<EditDialog target={selection} text={text} apply={apply} cancel={()=>select(undefined)}/>}
    <header className="hv-between"><h2>{draft?'核对报告':'文字报告'}</h2>
      <button className="text-button" type="button" disabled={busy} onClick={leave}>返回上传</button></header>
    {draft?.duplicate_of&&<p className="hx-warning">这份资料曾上传过，请确认是否需要重复保存。</p>}
    {draft?.archived_at&&<p className="hx-warning">草稿已归档，请先恢复。</p>}
    {draft?.processing_error&&<p className="hx-warning">识别未完成。可对照原件手动补充文字。</p>}
    {p&&<div className="hx-meta">
      {missing?<label>缺少检查日期<input id="review-date" type="date" disabled={locked} value={text.match(dateLine)?.[1]||''}
        onChange={e=>edit(text.replace(dateLine,'')+(e.target.value?'\n检查日期：'+e.target.value:''))}/></label>
        :<strong>{p.report?.report_date}</strong>}
      <span>{missing?'请按原件补填，日期不确定可先保存草稿。':p.report?.facility!=='未注明机构'?p.report?.facility:''}</span>
    </div>}
    {p?.issues?.filter(i=>i.code!=='missing_report_date').map((i,j)=><p role="alert" key={j}>{i.message}</p>)}
    {changed&&<p role="status" className="hx-warning">核对稿已修改。入档前请更新预览。</p>}
    <div className={url?'hx-split':''}>
      {url&&<aside><SourceFile url={url} pdf={pdf}/>{review}</aside>}
      <div className="hx-results">
        {!url&&review}
        {p&&<>
          <ReportNotes text={text} items={p.clinical_items}/>
          <ImageResults items={p.imaging_findings} url={url} pdf={pdf}/>
          {!!(complete.length+partial.length)&&<header><h3>检验结果 · {complete.length+partial.length} 项</h3>
            <p>{complete.length} 项读到数值和单位{partial.length?'，另有 '+partial.length+' 项需核对':''}。</p>
            {!!unknown&&<p className="hv-missing">{unknown} 项未读到完整参考范围，可能被裁切或原件未列出。保留数值，不判高低。</p>}
          </header>}
          {!!partial.length&&<p className="hv-missing">! 请优先核对前 {partial.length} 项。未修正的项目只保留原文，不加入趋势。</p>}
          {!!draft&&!locked&&<div className="hv-between"><span>点结果、单位或参考范围可直接修改</span>
            <button type="button" className="subtle-button" onClick={()=>select({field:'name'})}>＋ 补录一项</button></div>}
          {!!(complete.length+partial.length)&&<ResultTable items={[...partial,...complete]} url={url} pdf={pdf}
            edit={!locked?select:undefined} hints={draft?.lab_suggestions}/>}
          {!!p.warnings?.length&&<details className="hx-warning"><summary>另有 {p.warnings.length} 条提取提示</summary>
            {p.warnings.map((w,i)=><p key={i}>{w.message} {w.quote}</p>)}</details>}
          {!!p.other_findings?.length&&<details className="hx-other hv-missing"><summary>! {p.other_findings.length} 行未归类，请核对是否漏项</summary>
            {p.other_findings.map((r,i)=><p key={i}>{r.evidence.quote} <button className="text-button" type="button" onClick={()=>fix(r)}>定位原文</button></p>)}</details>}
        </>}
      </div>
    </div>
    <details className="hv-options"><summary>模型辅助提取{model?' · 已开启可选项':''}</summary>
      <label><input type="checkbox" disabled={locked} checked={model} onChange={e=>consent(e.target.checked)}/> 更新预览时把本次文字发给模型辅助提取</label>
    </details>
    <div className="hx-save">
      <div>
        {url&&<label><input type="checkbox" disabled={locked} checked={reviewed} onChange={e=>mark(e.target.checked)}/> 我已对照原件核对日期、文字和数值</label>}
        {url&&complete.some(row=>row.editor)&&<label><input type="checkbox" checked={remember} disabled={locked} onChange={e=>setRemember(e.target.checked)}/> 记住本次单位或缩写修正，下次同版式提示我</label>}
        <strong role="status">{ready?(partial.length?'待核对项目仅保存原文':'已核对，可以保存'):missing&&!dateLine.test(text)?'缺少日期，请在顶部补填，或先保存草稿':url&&!reviewed?'核对后勾选，再更新预览':!changed&&p?.issues?.length?'请先处理顶部提示':'请先更新预览，再保存到档案'}</strong>
        {missing&&!dateLine.test(text)&&<button className="text-button" type="button" onClick={()=>document.getElementById('review-date')?.focus()}>补填日期</button>}
      </div>
      <div className="hv-actions">
        <button type="button" className="subtle-button" disabled={locked||!text.trim()} onClick={save}>保存草稿</button>
        <button type="button" className={ready?'subtle-button':'primary-button'} disabled={locked||!text.trim()||!!url&&!reviewed} onClick={recheck}>{p?'更新预览':'整理并预览'}</button>
        <button type="button" className="primary-button" disabled={locked||!ready} onClick={()=>confirm(remember)}>确认保存到档案</button>
      </div>
    </div>
  </div>
}
