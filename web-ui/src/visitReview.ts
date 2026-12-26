import type { Evidence } from './EvidenceLocation'

export type Source = { report_id:string; report_date:string; evidence:Evidence }
export type Point = Source & { code:string; display_name:string; value:number; unit:string }
export type Observation = Point & {
  facility:string
  flag:string
  reference_range?: {lower:number|null; upper:number|null; text?:string}
}
export type Followup = Source & {
  key:string; code:string|null; text:string; due_date:string|null; status:string
  matches:Point[]; confirmed_report_id:string|null
}
export type Plan = {
  report_count:number; observations:Observation[]; followups:Followup[]
  changes:{code:string;display_name:string;unit:string;earliest:Point;latest:Point;absolute_change:number}[]
  questions:string[]; gaps:string[]
}

// User-chosen filing shortcuts, never used to recommend a specialty or exclude other records permanently.
export const departments:Record<string, {codes:string[];question:string}> = {
  '内分泌科': {
    codes:['fasting_glucose','hba1c','postprandial_glucose_2h','random_glucose','tsh','ft3','ft4','bmi','weight'],
    question:'这几次检查的采样时间、空腹状态或用药记录里，哪些信息需要补充？',
  },
  '心血管内科': {
    codes:['systolic_bp','diastolic_bp','heart_rate','ldl_cholesterol','hdl_cholesterol','total_cholesterol','triglycerides'],
    question:'除了这几份报告，还需要带家庭测量记录或用药清单吗？',
  },
  '肾内科': {
    codes:['creatinine','egfr','urea','uric_acid','sodium','potassium','calcium','phosphorus','albumin'],
    question:'不同机构的检测方法和单位会影响这几次结果的比较吗？',
  },
  '消化内科': {
    codes:['alt','ast','ggt','alkaline_phosphatase','total_bilirubin','direct_bilirubin','albumin','total_protein','globulin'],
    question:'是否需要结合以往影像报告或近期用药记录一起看？',
  },
  '血液科': {
    codes:['white_blood_cells','hemoglobin','platelets','red_blood_cells','ferritin','hematocrit','mcv','mch','mchc','rdw_cv','rdw_sd','mpv','pdw','plateletcrit','large_platelet_ratio',
      'neutrophil_count','lymphocyte_count','monocyte_count','eosinophil_count','basophil_count',
      'neutrophil_percentage','lymphocyte_percentage','monocyte_percentage','eosinophil_percentage','basophil_percentage'],
    question:'这几次血液检查有哪些需要放在同一天的其他项目里一起看？',
  },
}

export function rangeText(range?:Observation['reference_range']) {
  if (range?.text) return range.text
  if (range?.lower!=null && range.upper!=null) return range.lower+'–'+range.upper
  return '范围缺失'
}
export function flagged(p:Observation) { return p.flag==='high' || p.flag==='low' }
export function flagText(flag?:string) {
  return flag==='high'?'高于参考范围':flag==='low'?'低于参考范围':flag==='normal'?'参考范围内':'不判高低'
}
export function followupStatus(f:Followup) {
  if (f.confirmed_report_id) return '已由本人关联'
  if (f.status==='candidate') return '找到可能对应的记录'
  if (f.status==='no_record') return f.due_date?'暂无符合日期的记录':'暂无后续同项记录'
  return '需人工核对'
}

export function compareRows(points: Observation[]) {
  const days=new Map<string,number>()
  for(const p of points) days.set(p.report_date, (days.get(p.report_date) || 0)+1)
  function diff(a:Observation,b:Observation) {
    if (days.get(a.report_date)! > 1 || days.get(b.report_date)! > 1) return '同日多条，待核对'
    if (a.unit!==b.unit || !a.unit) return '单位不一致，暂不比较'
    const n=Math.round((b.value-a.value)*1e6)/1e6
    return (n>0?'+':'')+n+' '+(b.unit==='%'?'个百分点':b.unit)
  }
  const rows=points.map((p,i)=>({p,step:i?diff(points[i-1],p):'起点'}))
  const total=points.length>1 ? diff(points[0],points[points.length-1]) : '仅一次记录'
  const units=new Set(points.map(p=>p.unit))
  const gap=points.length<2 || units.size>1 || days.size!==points.length
  return {rows,total:units.size>1?'单位不一致，暂不比较':total,gap}
}

export function review(plan:Plan,year:string,dept:string,attention:boolean,onlyPlans=false,tags=new Map<string,string>()) {
  const preset=Object.hasOwn(departments,dept)?departments[dept]:undefined
  const matches=(id:string,code?:string|null)=>!dept||(tags.has(id)?tags.get(id)===dept:!!code&&!!preset?.codes.includes(code))
  const groups=new Map<string,Observation[]>()
  for (const p of plan.observations) {
    if ((year && !p.report_date.startsWith(year+'-')) || !matches(p.report_id,p.code)) continue
    if (!groups.has(p.code)) groups.set(p.code,[])
    groups.get(p.code)!.push(p)
  }
  const series=[...groups.entries()].filter(([,points])=>!attention || points.some(flagged))
    .map(([code,points])=>({code,name:points[0].display_name,...compareRows(points)}))
  const all=series.flatMap(s=>s.rows.map(r=>r.p))
  const alerts=all.filter(flagged)
  // A follow-up can cross year boundaries. Filter by the matching test, never trim its evidence by year.
  const followups=plan.followups.filter(f=>onlyPlans ||
    (matches(f.report_id,f.code) && (!attention || series.some(s=>s.code===f.code))))
  const questions:string[]=[]
  if (series.length) {
    if (preset) questions.push(preset.question)
    const comparable=series.filter(s=>!s.gap).slice(0,3).map(s=>s.name)
    if (comparable.length) questions.push('比较'+comparable.join('、')+'的历次结果时，哪些检查条件需要先核对？')
    if (alerts.length) {
      const p=alerts.reduce((a,b)=>a.report_date>b.report_date?a:b)
      questions.push(p.report_date+' 的'+p.display_name+flagText(p.flag)+'。有哪些可能的影响因素？是否需要复测，时间如何定？日常有哪些调整值得讨论？')
    }
    if (series.some(s=>s.gap)) questions.push('有些记录缺少可比的两次结果，应该补带哪份原件？')
  }
  if (followups.length) questions.push('报告中的复查安排和后来的检查能否对应？还需要补哪些记录或安排后续就诊？')
  const scope=(dept||'全部科室')+' · '+(year?year+' 年':'全部年份')+(attention?' · 仅含超出参考范围的项目':'')
  return {series,all,alerts,followups,questions,scope}
}

export function summary(view:ReturnType<typeof review>) {
  return [
    '复诊准备清单　'+view.scope,
    ...view.series.flatMap(s=>[s.name+'　首末变化 '+s.total,
      ...s.rows.map(({p,step})=>[p.report_date,p.value+' '+p.unit,'参考 '+rangeText(p.reference_range),flagText(p.flag),
        step==='起点'?step:'较上次 '+step,p.facility,p.report_id].join('　'))]),
    '复查安排与后续检查（跨年份）',
    ...view.followups.flatMap(f=>['原计划（'+f.report_date+'，'+f.report_id+'）'+f.text+' · '+followupStatus(f),
      ...f.matches.map(t=>(f.confirmed_report_id===t.report_id?'本人关联 ':'候选 ')+t.report_date+' '+t.display_name+' '+t.value+' '+t.unit+'（'+t.report_id+'）')]),
    ...view.questions.map(q=>'想问医生　'+q),
    '仅整理所选材料。关联是本人核对记录，不能证明已按计划复查。请以原始报告和医生意见为准。',
  ].join('\n')
}
