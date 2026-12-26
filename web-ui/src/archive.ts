import type { Evidence } from './EvidenceLocation'

export type Step = 'match_advice'|'group_sites'|'reconcile_labs'|'review_plaque_scope'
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
export type Report = {report_id:string;report_date:string;facility:string;indicators:Measure[];
  imaging_findings?:ImageItem[];clinical_items?:{kind:string;original_text:string}[]}
export const kinds=['检验报告','影像报告','检查报告','门诊病历','住院记录','医嘱','处方','其他']
export const specialties=['口腔科','全科医学科','内分泌科','心血管内科','消化内科','肾内科','血液科','呼吸内科','神经内科','风湿免疫科','感染科','肿瘤科','普通外科','甲状腺外科','乳腺外科','胸外科','血管外科','神经外科','泌尿外科','骨科','妇科','产科','儿科','眼科','耳鼻咽喉科','皮肤科','康复医学科','中医科','精神心理科','急诊科','体检科','放射科','超声科']
export function imageFinding(i:ImageItem):Finding {
  const quote=i.evidence?.quote||''
  const bilateral=i.finding_type==='plaque'&&quote.includes('双侧')
  return {label:i.finding_type==='fibroid'?'肌瘤':i.finding_type==='plaque'?'斑块':'结节',site:i.body_site+(i.location||''),
    side:bilateral?'双侧':i.laterality==='left'?'左':i.laterality==='right'?'右':'未注明',size:(i.original_dimensions+' '+i.original_unit).trim(),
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
      for(const [site,dept] of [['甲状腺','甲状腺外科'],['甲状腺','内分泌科'],['肺','呼吸内科'],['乳腺','乳腺外科'],['动脉','血管外科'],['头臂干','血管外科'],['子宫','妇科'],['卵巢','妇科']]){
        if(f.site.includes(site)) suggested.push(dept)
      }
    }
    const departments=override?[override.department]:[...new Set(suggested)]
    const clinical=report.clinical_items||[]
    const advice=[...new Set(clinical.filter(x=>/plan|advice|instruction|follow|recommend/.test(x.kind)).map(x=>x.original_text))].join('\n')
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
type Measure={code:string;display_name:string;unit?:string;value?:number;flag?:string;reference_range?:{lower:number|null;upper:number|null;text?:string}}
type Reading={row:Row;value:number;unit:string;flag:string;range:string}
// Align the reusable steps with exactly the observations left in the visit table.
export function visitRows(rows:Row[],allowed:{report_id:string;code:string}[],attention:boolean){
  const filters=new Map<string,Set<string>>()
  for(const {report_id,code} of allowed){
    if(!filters.has(report_id))filters.set(report_id,new Set())
    filters.get(report_id)!.add(code)
  }
  return rows.flatMap((r):Row[]=>{
    if(!r.report)return attention?[]:[r]
    const codes=filters.get(r.report.report_id)
    const indicators=r.report.indicators.filter(m=>codes?.has(m.code))
    if(attention&&!indicators.length)return []
    const selected={...r,report:{...r.report,indicators}}
    return [attention?{...selected,notes:'',advice:'',findings:[]}:selected]
  })
}

export function auditLabs(rows:Row[]){
  const series=new Map<string,{name:string;points:Reading[]}>()
  for(const r of [...rows].sort((a,b)=>a.date.localeCompare(b.date))){
    for(const m of r.report?.indicators||[]){
      if(typeof m.value!=='number'||!Number.isFinite(m.value))continue
      const ref=m.reference_range
      const range=ref?.text||(ref?.lower!=null&&ref?.upper!=null?ref.lower+'–'+ref.upper:'')
      const point={row:r,value:m.value,unit:m.unit||'',flag:m.flag||'unknown',range}
      if(!series.has(m.code))series.set(m.code,{name:m.display_name,points:[]})
      series.get(m.code)!.points.push(point)
    }
  }
  return [...series].map(([code,{name,points}])=>{
    const abnormal=points.filter(p=>p.flag==='high'||p.flag==='low')
    const days=new Set(abnormal.map(p=>p.row.date)).size
    const gaps=points.filter(p=>!p.range||p.flag==='unknown').length
    const units=new Set(points.map(p=>p.unit))
    const different=new Set(points.filter(p=>p.range).map(p=>p.range)).size>1
    const sameDate=new Set(points.map(p=>p.row.date)).size!==points.length
    const reasons=[units.size>1?'单位不同，分开核对':'',units.has('')?'单位缺失':'',
      sameDate?'同日多条，顺序不明':'',different?'报告参考范围有变化':'',gaps?gaps+' 次范围或标志待核对':''].filter(Boolean)
    const label=[days>1?days+' 个日期超出本次范围':days?'单日有超范围记录':'',...reasons].filter(Boolean).join(' · ')
    const delta=points.length>1&&!sameDate&&units.size===1&&!units.has('')?
      Number((points[points.length-1].value-points[0].value).toFixed(6)):null
    return {code,name,points,abnormal,days,gaps,label,delta}
  }).sort((a,b)=>b.days-a.days||b.gaps-a.gaps||b.points.length-a.points.length)
}
export function readingLine(p:Reading){
  const mark=p.flag==='high'?' ↑':p.flag==='low'?' ↓':''
  return p.row.date+'　'+p.value+' '+p.unit+mark+' · '+(p.range?'参考 '+p.range:'范围待核对')+(p.row.facility?' · '+p.row.facility:'')
}

export const stepNames:Record<Step,string>={
  reconcile_labs:'先找反复超范围的指标，列出所有读数和比较限制',
  match_advice:'每条医嘱下面列出同科后续材料',
  group_sites:'影像按部位、左右侧和类型分组',
  review_plaque_scope:'区分斑块的多部位、双侧和局部描述，附原句和复诊问题',
}
// A site stored on the finding can be just the first term of a longer phrase.
function plaqueScope(f:Finding) {
  if(f.label!=='斑块'||f.state!=='有'||!f.size||!f.quote)return null
  const compact=f.quote.replace(/\s/g,'')
  // Whole measurement tokens only. A trailing pair in a three-axis size is not a match.
  const sizes=compact.match(/(?<![\d.×x*])\d+(?:\.\d+)?(?:[×x*]\d+(?:\.\d+)?){0,2}(?:mm|cm|毫米|厘米)(?![A-Za-z\d/])/gi)
  if(sizes?.length!==1||sizes[0]!==f.size.replace(/\s/g,'')||!compact.includes('斑块'))return null
  const prefix=compact.split(/可见|探及|斑块/)[0]
  const vessels=prefix.match(/(?:颈[总内外]?|锁骨下|椎|股|下肢|冠状|主)动脉|头臂干/g)||[]
  const multiple=new Set(vessels).size>1||/多部位|多段|多处|(?:动脉|头臂干)(?:及|和|、)(?:其)?(?:分叉|起始|近段|远段)/.test(prefix)
  if(multiple)return '多部位合述'
  if(/双侧|双颈|左右|左.*右|右.*左/.test(prefix)||f.side==='双侧')return '双侧合述'
  if(!vessels.length||!f.site||f.site==='部位未注明'||/多发|数个|多枚|较大|最大/.test(compact))return '测量点待核对'
  if(!prefix.includes(f.site)||!['左','右'].includes(f.side)&&!f.site.startsWith('头臂干'))return '测量点待核对'
  return '局部记录 · '+(f.side==='未注明'?'':f.side)+f.site
}

function scopeReview(rows:Row[]) {
  const sources=new Set<string>()
  const used=new Set<Finding>()
  const byScope=new Map<string,string[]>()
  const measured:{source:string;scope:string;echo:string;size:string}[]=[]
  for(const r of [...rows].reverse()){
    if(!r.report)continue
    for(const f of r.findings){
      const scope=plaqueScope(f)
      if(!scope)continue
      sources.add(r.key)
      used.add(f)
      const echo=f.quote?.match(/混合回声|低回声|强回声/)?.[0]||''
      measured.push({source:r.key,scope,echo,size:f.size.replace(/\s/g,'')})
      const line=r.date+' · 报告 '+r.report.report_id+' · '+f.quote
      byScope.set(scope,[...(byScope.get(scope)||[]),line])
    }
  }
  if(sources.size<2)return null
  const questions:string[]=[]
  const repeated=measured.some((m,i)=>measured.slice(i+1).some(n=>m.source!==n.source&&m.size===n.size))
  if(repeated)questions.push('不同报告出现相同尺寸。是分别测量、沿用旧值，还是重复材料？请核对原片和日期。')
  for(const echo of new Set(measured.map(m=>m.echo).filter(Boolean))){
    const group=measured.filter(m=>m.echo===echo)
    if(new Set(group.map(m=>m.source)).size>1&&new Set(group.map(m=>m.scope)).size>1)
      questions.push(echo+'的描述涉及的部位范围不同，测量点能否对应？')
  }
  const cards=Array.from(byScope,([title,lines])=>{
    if(title.startsWith('局部记录')){
      questions.push(title.split(' · ')[1]+'的测量位置和切面能否与另一次对应？请带原片核对。')
    }else if(title==='多部位合述'){
      const echoes=[...new Set(measured.filter(m=>m.scope===title).map(m=>m.echo).filter(Boolean))]
      questions.push('多部位描述'+(echoes.length?'中'+echoes.join('、'):'')+'的尺寸各对应哪一段血管？')
    }else if(title==='双侧合述'){
      questions.push('双侧合述里的尺寸具体在哪一侧？两次测量的是同一处吗？')
    }else questions.push('原句能定位到具体的测量点吗？请核对两次原片。')
    return {title:title+' · 不据此判断增减',lines}
  })
  return {cards,questions,used}
}

export function organize(rows:Row[],steps:Step[]) {
  const groups=new Map<string,string[]>()
  const cards:{title:string;lines:string[]}[]=[]
  const questions:string[]=[]
  const scope=steps.includes('review_plaque_scope')?scopeReview(rows):null
  // A standalone scope preference keeps unrelated, negative and unmeasured findings visible.
  const order:Step[]=steps.includes('review_plaque_scope')&&!steps.includes('group_sites')?[...steps,'group_sites']:steps
  for(const step of order){
    if(step==='review_plaque_scope'&&scope){
      cards.push(...scope.cards)
      questions.push(...scope.questions)
    }
    if(step==='reconcile_labs'){
      const labs=auditLabs(rows).filter(g=>g.label)
      for(const g of labs){
        cards.push({title:g.name+' · '+g.label,
          lines:g.points.map(p=>readingLine(p)+' · 报告 '+p.row.report?.report_id)})
      }
      if(labs.some(g=>g.days>1))questions.push('哪些项目在不同日期超出当次范围？当时的检测条件是否一致？')
      if(labs.some(g=>g.gaps||g.delta===null&&g.points.length>1))questions.push('哪些结果要补齐原件、核实单位或检测时间后才能比较？')
    }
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
        if(scope?.used.has(f))continue
        const uncertain=f.side==='未注明'||f.side==='双侧'||f.site.includes('、')||f.state!=='有'||f.site==='部位未注明'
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
  if(!parts.length||/增大|缩小|变小|变大|好转|恶化|同一病灶|诊断|用药|剂量|治疗|建议复查|确认完成|删除|自动关联|转发|上传|发送|不要|取消|停用|无需|不用|不想|不用|忽略|[0-9]/.test(correction))return null
  const requested:Step[]=[]
  for(const part of parts){
    const advice=/医嘱|嘱咐/.test(part)&&/同科|科室/.test(part)&&/后续|后来|之后/.test(part)
    const concern=/看不出|不清楚|分不清|没法判断|无法判断/.test(part)&&/哪一侧|哪一段|同一处|同一个位置|测量点/.test(part)
    const scope=/双侧|多部位|测量范围|测量点/.test(part)&&/区分|分开|分组|拆开|分别/.test(part)
    if(/斑块/.test(part)&&(scope||concern)){
      if(advice||/指标|检验/.test(part)||!scopeReview(rows))return null
      requested.push('review_plaque_scope','group_sites')
      continue
    }
    const imaging=/影像|结节|斑块/.test(part)&&/左右|侧别|部位/.test(part)&&/分开|分组|拆开|分别/.test(part)
    const labs=/指标|检验/.test(part)&&/反复|多次|重复/.test(part)&&/异常|超范围|超出/.test(part)
    if([advice,imaging,labs].filter(Boolean).length!==1)return null
    if(labs&&!auditLabs(rows).some(g=>g.label))return null
    if(advice&&!rows.some(r=>r.department&&r.advice))return null
    if(imaging&&!rows.some(r=>r.findings.length))return null
    requested.push(labs?'reconcile_labs':advice?'match_advice':'group_sites')
  }
  const steps=[...new Set([...requested,...active])]
  if(steps.join()===active.join())return null
  const before=organize(rows,active)
  const next=organize(rows,steps)
  if(!next.cards.length||JSON.stringify(before.cards)===JSON.stringify(next.cards))return null
  return {steps,preview:next.cards,before:before.cards.length,questions:next.questions}
}
