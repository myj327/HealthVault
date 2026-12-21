import { useEffect, useRef, useState } from 'react'

type Job = { id:string; filename:string; status:'queued'|'processing'|'ready'|'failed'; token:string|null; error:string|null; attempts:number }
type List = {items:Job[]; accepted?:number; reused?:number; rejected?:Array<{filename:string;error:string}>}
type Props = {profile:string; request:<T>(url:string, init?:RequestInit)=>Promise<T>; onOpen:(token:string)=>void;
  onChanged:()=>Promise<void>; uploads:unknown[]; busy:boolean; editing?:string}

export default function ImportQueue({profile, request, onOpen, onChanged, uploads, busy, editing}: Props) {
  const [jobs,setJobs]=useState<Job[]>([])
  const [posting,setPosting]=useState(false)
  const [notice,setNotice]=useState('')
  const [error,setError]=useState('')
  const [version,setVersion]=useState(0)
  const [drag,setDrag]=useState(false)
  const picker=useRef<HTMLInputElement>(null)
  const endpoint='/api/profiles/'+encodeURIComponent(profile)+'/imports'
  const handleChange=useRef(onChanged)
  handleChange.current=onChanged
  const pending=jobs.filter(j=>j.status==='queued'||j.status==='processing').length
  const ready=jobs.filter(j=>j.status==='ready').length
  const failed=jobs.length-ready-pending
  const previous=useRef<string|null>(null)
  useEffect(()=>{
    if(posting) return
    let active=true
    let timer:number|undefined
    async function read(){
      try{
        const {items}=await request<List>(endpoint)
        if(!active) return
        setJobs(items)
        const tokens=items.filter(x=>x.token).map(x=>x.token).sort().join(',')
        const changed=previous.current!==null && previous.current!==tokens
        previous.current=tokens
        if(items.some(x=>x.status==='queued'||x.status==='processing')) timer=window.setTimeout(read,1600)
        if(changed) await handleChange.current()
      }catch(e){
        if(active) setError((e as Error).message || '读取任务失败')
      }
    }
    void read()
    return ()=>{active=false;window.clearTimeout(timer)}
  },[endpoint,request,posting,uploads,version])

  async function send(files?:FileList, id?:string) {
    if(posting||busy||(!id&&!files?.length)) return
    const init:RequestInit={method:'POST'}
    if(files){
      if(files.length>50){setError('每批最多 50 份，请分批上传。');return}
      const body=new FormData()
      Array.from(files).forEach(file=>body.append('files',file))
      init.body=body
    }
    setPosting(true);setError('');setNotice('')
    try {
      const result=await request<List>(id?endpoint+'/'+encodeURIComponent(id)+'/retry':endpoint,init)
      setJobs(result.items)
      setNotice(id?'已提交该文件重试。':'已受理 '+result.accepted+' 份。'+(result.reused?'跳过 '+result.reused+' 份相同原件。列表中找不到时，可在「草稿与归档」恢复，或到「报告原件」查看已确认的报告。':''))
      if(result.rejected?.length) setError(result.rejected.map(r=>r.filename+' · '+r.error).join('；'))
    } catch(e) {setError((e as Error).message)}
    finally {setPosting(false)}
  }
  return <div className="hv-intake">
    <input type="file" ref={picker} hidden multiple accept="image/png,image/jpeg,application/pdf"
      onChange={e=>{if(e.currentTarget.files)void send(e.currentTarget.files);e.currentTarget.value=''}}/>
    <button type="button" className={'upload-zone'+(drag?' hv-drag':'')} disabled={busy||posting}
      onClick={()=>picker.current?.click()} onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)}
      onDrop={e=>{e.preventDefault();setDrag(false);void send(e.dataTransfer.files)}}>
      <svg width="30" height="30" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" fill="none"><path d="M3 16v4h18v-4M12 16V3m-6 6 6-6 6 6"/></svg>
      <strong>{posting?'正在接收原件，请保留此页面…':'选择或拖入报告，可多选'}</strong>
      <span>PDF、PNG、JPG　每批 50 份以内</span>
      <span>每份最多 8 MiB，每批共 128 MiB</span>
    </button>
    {notice&&<p role="status" className="hv-caption">{notice}</p>}
    {error&&<div className="hv-gaps" role="alert">{error} <button type="button" className="text-button" onClick={()=>{setError('');setVersion(v=>v+1)}}>刷新任务</button></div>}
    {jobs.length>0&&<div className="hv-jobs">
      <strong role="status">处理中 {pending}　待核对 {ready}　失败 {failed}</strong>
      <progress max={jobs.length} value={jobs.length-pending} aria-label="已结束的识别任务"/>
      <p className="hv-caption">受理后可离开此页。确认保存前，报告不会进入正式档案。</p>
      <div className="hv-job-list">{jobs.map(job=><div className="hv-job" key={job.id}>
        <div><strong>{job.filename}</strong><small>{({queued:'排队中',processing:'本地识别中',ready:'待核对',failed:'识别失败'})[job.status]}
          {job.error?' · '+job.error:''}</small></div>
        <div className="hv-actions">
          {job.status==='failed'&&<button type="button" className="text-button" disabled={busy||posting||job.token===editing} onClick={()=>void send(undefined,job.id)}>重试</button>}
          {job.token&&<button type="button" className="subtle-button" disabled={busy||posting||editing===job.token} onClick={()=>onOpen(job.token!)}>{editing===job.token?'核对中':job.status==='failed'?'补录':'核对'}</button>}
        </div>
      </div>)}</div>
    </div>}
  </div>
}
