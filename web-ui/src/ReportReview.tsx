import { useRef, useState } from 'react'
import EvidenceLocation, {type Evidence} from './EvidenceLocation'
import {flagText, rangeText, type Observation} from './visitReview'
import {describe,imageFinding,type ImageItem} from './archive'
import type {Draft} from './App'

type ResultRow=Pick<Observation,'display_name'|'value'|'unit'|'code'|'reference_range'> & {flag?:string;range_note?:string;evidence?:Evidence}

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

export function ResultTable({items,url,pdf,fix}:{items:ResultRow[];url?:string|null;pdf?:boolean;fix?:(row:ResultRow)=>void}) {
  return <table className="rv-results" aria-label="检查结果与报告参考范围">
    <thead><tr><th scope="col">检查项目</th><th scope="col">检查结果</th><th scope="col">参考范围</th><th scope="col">对照结果</th></tr></thead>
    <tbody>{items.map((item,i)=><tr key={item.code+i}>
      <th scope="row">{item.display_name}
        {item.evidence?.quote && <EvidenceLocation evidence={item.evidence} imageUrl={url} pdf={pdf}/>}{fix&&<button type="button" className="text-button hx-correct" onClick={()=>fix(item)}>修改</button>}</th>
      <td data-label="检查结果"><b>{item.value}</b> {item.unit}</td>
      <td data-label="参考范围">{item.flag==='unknown'?item.range_note||'未读到完整范围':rangeText(item.reference_range)}</td>
      <td data-label="对照结果" className={item.flag==='high'||item.flag==='low'?'rv-mark':''}>{item.flag==='unknown'?'不判高低':flagText(item.flag)}</td>
    </tr>)}</tbody>
  </table>
}

export function ReportNotes({text,items=[]}:{text:string;items?:{original_text:string}[]}) {
  // Preserve labelled lines as transcribed. No clinical inference and no automatic scheduling.
  const notes=text.split(/\r?\n/).filter(line=>/^\s*(?:批注|医生批注|医师批注|医嘱|医生建议|建议|检查建议|处理意见|医生意见|医师意见|复诊计划|复查计划|随访计划|诊断意见|备注)\s*[:：]\s*\S/.test(line))
  for(const item of items) if(item.original_text&&!notes.some(n=>n.includes(item.original_text)))notes.push(item.original_text)
  if (!notes.length) return null
  return <section className="rv-notes"><h3>医嘱、批注与诊断原文</h3>
    {notes.map((line,i)=><p key={i}>{line}</p>)}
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

export function CheckReport({draft,text,edit,reviewed,mark,model,consent,save,recheck,confirm,ready,busy,leave}:{
  draft:Draft|null;text:string;edit:(value:string)=>void;reviewed:boolean;mark:(v:boolean)=>void
  model:boolean;consent:(v:boolean)=>void;save:()=>void;recheck:()=>void;confirm:()=>void;ready:boolean;busy:boolean;leave:()=>void
}){
  const raw=useRef<HTMLTextAreaElement>(null)
  const panel=useRef<HTMLDetailsElement>(null)
  const p=draft?.preview
  const url=draft?.image_url
  const pdf=draft?.input_kind==='pdf'
  const complete=p?.indicators||[]
  const partial=p?.review_rows||[]
  const unknown=complete.filter(r=>r.flag==='unknown').length
  const missing=p?.issues?.some(issue=>issue.code==='missing_report_date')
  const dateLine=/\n检查日期：(\d{4}-\d{2}-\d{2})$/
  const changed=!!draft&&draft.report_text!==text
  const locked=busy||!!draft?.archived_at
  function fix(row?:ResultRow){
    if(!panel.current||!raw.current)return
    panel.current.open=true
    const quote=row?.evidence?.quote
    raw.current.focus()
    if(quote){
      const start=text.indexOf(quote)
      if(start!==-1){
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
    <header className="hv-between"><h2>{draft?'核对报告':'文字报告'}</h2>
      <button className="text-button" type="button" disabled={busy} onClick={leave}>返回上传</button></header>
    {draft?.duplicate_of&&<p className="hx-warning">这份资料曾上传过，请确认是否需要重复保存。</p>}
    {draft?.archived_at&&<p className="hx-warning">草稿已归档，请先恢复。</p>}
    {draft?.processing_error&&<p className="hx-warning">识别未完成。可对照原件手动补充文字。</p>}
    {p&&<div className="hx-meta">
      {missing?<label>缺少检查日期<input type="date" disabled={locked} value={text.match(dateLine)?.[1]||''}
        onChange={e=>edit(text.replace(dateLine,'')+(e.target.value?'\n检查日期：'+e.target.value:''))}/></label>
        :<strong>{p.report?.report_date}</strong>}
      <span>{missing?'请按原件补填，日期不确定可先保存草稿。':p.report?.facility!=='未注明机构'?p.report?.facility:''}</span>
    </div>}
    {p?.issues?.filter(i=>i.code!=='missing_report_date').map((i,j)=><p role="alert" key={j}>{i.message}</p>)}
    {changed&&<p role="status" className="hx-warning">已修改，下面仍是上一次的结果。核对后请重新整理。</p>}
    <div className={url?'hx-split':''}>
      {url&&<aside><SourceFile url={url} pdf={pdf}/>{review}</aside>}
      <div className="hx-results">
        {!url&&review}
        {p&&<>
          <ReportNotes text={text} items={p.clinical_items}/>
          <ImageResults items={p.imaging_findings} url={url} pdf={pdf}/>
          {!!(complete.length+partial.length)&&<header><h3>检验结果 · {complete.length+partial.length} 项</h3>
            <p>{complete.length} 项读到数值和单位{partial.length?'，另有 '+partial.length+' 项需核对':''}。</p>
            {!!unknown&&<p>{unknown} 项未读到完整参考范围，可能被裁切或原件未列出。保留数值，不判高低。</p>}
          </header>}
          {!!partial.length&&<section className="hx-check">
            <strong>请对照原件核对</strong>　未修正的项目只保留原文，不加入趋势
            {partial.map((row,i)=><div key={i}><span>{row.display_name}　<b>{row.value}</b> · {row.reason}</span>
              <button type="button" className="text-button" onClick={()=>fix(row)}>修改这行</button>
              {row.evidence&&<EvidenceLocation evidence={row.evidence} imageUrl={url} pdf={pdf}/>}</div>)}
          </section>}
          {!!complete.length&&<ResultTable items={complete} url={url} pdf={pdf} fix={fix}/>}
          {!!p.warnings?.length&&<details className="hx-warning"><summary>另有 {p.warnings.length} 条提取提示</summary>
            {p.warnings.map((w,i)=><p key={i}>{w.message} {w.quote}</p>)}</details>}
          {!!p.other_findings?.length&&<details className="hx-other"><summary>未整理的原文（含表头和备注）</summary>
            {p.other_findings.map((r,i)=><p key={i}>{r.evidence.quote}</p>)}</details>}
        </>}
      </div>
    </div>
    <div className="hx-save">
      {url&&<label><input type="checkbox" disabled={locked} checked={reviewed} onChange={e=>mark(e.target.checked)}/> 我已对照原件核对日期、文字和数值</label>}
      <label><input type="checkbox" disabled={locked} checked={model} onChange={e=>consent(e.target.checked)}/> 允许将本次报告文字发给模型辅助提取（可选）</label>
      <div className="hv-actions">
        <button type="button" className="subtle-button" disabled={locked||!text.trim()} onClick={save}>保存草稿</button>
        <button type="button" className={ready?'subtle-button':'primary-button'} disabled={locked||!text.trim()||!!url&&!reviewed} onClick={recheck}>{p?'重新整理':'整理并预览'}</button>
        {ready&&<button type="button" className="primary-button" disabled={locked} onClick={confirm}>确认入档{partial.length?'（不含待核对项）':''}</button>}
      </div>
    </div>
  </div>
}
