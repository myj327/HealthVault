import type { Evidence } from './EvidenceLocation'

export type Step = 'match_advice'|'group_sites'
export type Routine = {version:number;steps:Step[];previous:Step[]}
export type Finding = {label:string;site:string;side:string;state:string;size:string;shape:string;quote?:string}
export type ImageItem = {
  finding_type:string; body_site:string; laterality:string; location:string
  original_dimensions:string; original_unit:string; shape?:string; state?:string; evidence?:Evidence
}
export type Label = {department:string;kind:string}
export type Entry = Label & {id:string;date_of_visit:string;facility:string;notes:string;advice:string;findings:Finding[];version:number}
export type Archive = {entries:Entry[];labels:Record<string,Label>;routine:Routine}
export const emptyArchive:Archive={entries:[],labels:{},routine:{version:0,steps:[],previous:[]}}
export type Report = {report_id:string;report_date:string;facility:string;indicators:{code:string;display_name:string}[];
  imaging_findings?:ImageItem[];clinical_items?:{kind:string;original_text:string}[]}
export const kinds=['检验报告','影像报告','检查报告','门诊病历','住院记录','医嘱','处方','其他']
export const specialties=['口腔科','全科医学科','内分泌科','心血管内科','消化内科','肾内科','血液科','呼吸内科','神经内科','风湿免疫科','感染科','肿瘤科','普通外科','甲状腺外科','乳腺外科','胸外科','血管外科','神经外科','泌尿外科','骨科','妇科','产科','儿科','眼科','耳鼻咽喉科','皮肤科','康复医学科','中医科','精神心理科','急诊科','体检科','放射科','超声科']
export function imageFinding(i:ImageItem):Finding {
  return {label:i.finding_type==='fibroid'?'肌瘤':i.finding_type==='plaque'?'斑块':'结节',site:i.body_site+(i.location||''),
    side:i.laterality==='left'?'左':i.laterality==='right'?'右':'未注明',size:(i.original_dimensions+' '+i.original_unit).trim(),
    shape:i.shape||'',state:i.state||'待核对',quote:i.evidence?.quote}
}
export function describe(f:Finding) {
  const side=f.side==='未注明'||f.site.includes(f.side)?'':f.side
  return [side+f.site+' '+f.label,f.state,f.size,f.shape].filter(Boolean).join(' · ')
}
export type Row = Label & {key:string;date:string;facility:string;notes:string;advice:string;findings:Finding[];
  departments:string[];entry?:Entry;report?:Report;title:string}
export function rowsFor(archive:Archive,reports:Report[],rules:Record<string,{codes:string[]}>) {
  const rows:Row[]=archive.entries.map(entry=>({...entry,key:'entry:'+entry.id,date:entry.date_of_visit,
    entry,departments:[entry.department],title:entry.notes||entry.advice||entry.findings.map(describe).join('、')}))
  for(const report of reports){
    const {report_id:id,report_date:date,facility,indicators}=report
    const findings=(report.imaging_findings||[]).map(imageFinding)
    const override=Object.hasOwn(archive.labels,id)?archive.labels[id]:undefined
    const suggested=Object.keys(rules).filter(d=>indicators.some(p=>rules[d].codes.includes(p.code)))
    for(const f of findings){
      for(const [site,dept] of [['甲状腺','甲状腺外科'],['甲状腺','内分泌科'],['肺','呼吸内科'],['乳腺','乳腺外科'],['动脉','血管外科'],['子宫','妇科'],['卵巢','妇科']]){
        if(f.site.includes(site)) suggested.push(dept)
      }
    }
    const departments=override?[override.department]:[...new Set(suggested)]
    const clinical=report.clinical_items||[]
    const advice=clinical.filter(x=>/plan|advice|instruction|follow|recommend/.test(x.kind)).map(x=>x.original_text).join('\n')
    const notes=clinical.filter(x=>!/plan|advice|instruction|follow|recommend/.test(x.kind)).map(x=>x.original_text).join('\n')
    const kind=override?.kind||(findings.length?'影像报告':indicators.length?'检验报告':'检查报告')
    const title=[...findings.map(describe),...indicators.map(p=>p.display_name),notes,advice].filter(Boolean).join('、')
    rows.push({key:'report:'+id,date,facility,report,departments,department:override?.department||'',kind,findings,notes,advice,title:title||id})
  }
  return rows.sort((a,b)=>b.date.localeCompare(a.date)||a.key.localeCompare(b.key))
}
export function filterRows(rows:Row[],dept:string,kind:string,q:string) {
  const needle=q.trim().toLowerCase()
  return rows.filter(r=>(!dept || (dept==='未分类'?!r.departments.length:r.departments.includes(dept))) &&
    (!kind || kind===r.kind || (kind==='医嘱'&&r.advice)) &&
    [r.date,r.facility,r.notes,r.advice,r.title,r.kind,r.report?.report_id,...r.departments,
      ...r.findings.flatMap(f=>[describe(f),f.quote])].join(' ').toLowerCase().includes(needle))
}
export function material(r:Row) {
  return [r.date,r.department||r.departments.join('、'),r.facility,r.kind,r.entry?'本人记录':'报告 '+r.report?.report_id,
    r.notes,r.advice&&'医嘱记录 '+r.advice,...r.findings.map(describe)].filter(Boolean).join(' · ')
}
export const stepNames:Record<Step,string>={
  match_advice:'每条医嘱下面列出同科后续材料',
  group_sites:'影像按部位、左右侧和类型分组',
}
export function organize(rows:Row[],steps:Step[]) {
  const groups=new Map<string,string[]>()
  const cards:{title:string;lines:string[]}[]=[]
  const questions:string[]=[]
  for(const step of steps){
    if(step==='match_advice'){
      for(const r of rows.filter(r=>r.advice)){
        // Only deliberate department labels can support this lookup. Never confirm a match.
        const after=r.department?rows.filter(n=>n.department===r.department && n.date>r.date):[]
        const lines=after.length?after.map(n=>'待核对用途 · '+material(n)):
          [r.department?'所选范围内未找到同科后续材料，不能判断是否已复查。':'请先给原报告指定科室。']
        cards.push({title:r.date+' '+r.department+' '+(r.entry?'本人转述':'报告 '+r.report?.report_id)+' · '+r.advice,lines})
      }
      if(rows.some(r=>r.advice)) questions.push('后来的材料能否对应上次的医嘱？还缺哪一次检查或处置记录？')
    }
    if(step==='group_sites'){
      for(const r of [...rows].reverse()) for(const f of r.findings){
        const uncertain=f.side==='未注明'||f.state!=='有'||f.site==='部位未注明'
        const key=uncertain?'需逐条确认 · '+r.date+' '+f.site+' '+f.side+' '+f.label+' · '+f.state+' #'+(groups.size+1):f.site+' · '+f.side+' · '+f.label
        const line=[r.date,r.entry?'本人记录':'报告 '+r.report?.report_id,describe(f)].join(' · ')
        groups.set(key,[...(groups.get(key)||[]),line])
      }
      for(const [title,lines] of groups) cards.push({title,lines})
      if(groups.size) questions.push('这些描述是否指向同一处所见？需要带原片确认位置、测量方向和形态吗？')
    }
  }
  return {cards,questions}
}

// The user's own correction selects validated operations, never executable text or stored patient facts.
export function proposeRoutine(correction:string,rows:Row[],active:Step[]){
  const parts=correction.trim().split(/[，。,；;\n]|然后|再|最后/).filter(Boolean)
  if(!parts.length||/诊断|用药|剂量|治疗|建议复查|确认完成|删除|自动关联|转发|上传|发送|不要|取消|停用|无需|不用|不想|不用|忽略|[0-9]/.test(correction))return null
  const requested:Step[]=[]
  for(const part of parts){
    const advice=/医嘱|嘱咐/.test(part)&&/同科|科室/.test(part)&&/后续|后来|之后/.test(part)
    const imaging=/影像|结节|斑块/.test(part)&&/左右|侧别|部位/.test(part)&&/分开|分组|拆开|分别/.test(part)
    if(advice===imaging)return null
    if(advice&&!rows.some(r=>r.department&&r.advice))return null
    if(imaging&&!rows.some(r=>r.findings.length))return null
    requested.push(advice?'match_advice':'group_sites')
  }
  const steps=[...new Set([...requested,...active])]
  if(steps.join()===active.join())return null
  const before=organize(rows,active)
  const next=organize(rows,steps)
  if(!next.cards.length||JSON.stringify(before.cards)===JSON.stringify(next.cards))return null
  return {steps,preview:next.cards,before:before.cards.length}
}
