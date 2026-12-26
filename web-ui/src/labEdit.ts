import type {Evidence} from './EvidenceLocation'
import type {Observation} from './visitReview'

export type Hint={layout:string;source:string;target:string;abbr:string;unit:string;confirmations:number}
export type ResultRow=Pick<Observation,'display_name'|'value'|'unit'|'code'|'reference_range'> & {
  flag?:string;range_note?:string;evidence?:Evidence;reason?:string;source_label?:string;unit_suggestion?:string
  editor?:{abbr:string;observed_abbr?:string;value:string;raw:string;expected_unit:string;start:number;uncertain_tail?:boolean}
}
export type Cells={name:string;value:string;unit:string;range:string}

export function initialCells(row?:ResultRow,hint?:Hint):Cells {
  if(!row)return {name:'',value:'',unit:'',range:''}
  const limits=row.reference_range
  const range=limits?.lower!=null&&limits.upper!=null?limits.lower+'-'+limits.upper:
    row.flag!=='unknown'?row.evidence?.fields?.reference_range?.text||limits?.text||'':''
  return {name:hint?.abbr||row.editor?.abbr||row.display_name,value:row.editor?.value||String(row.value),
    unit:hint?.unit||row.unit,range}
}

// The server counts Unicode code points. Only replace the original cell at that position.
export function editRow(text:string,row:ResultRow|undefined,fields:Cells){
  const [name,value,unit,range]=[fields.name,fields.value,fields.unit,fields.range].map(v=>v.trim())
  if(!name||!unit||![name,value,unit,range].every(v=>!/[|\r\n]/.test(v)))throw Error('请按报告填写项目和单位。')
  if(!/^\d{1,6}(?:\.\d{1,6})?$/.test(value))throw Error('结果请填写数字，例如 5.20。')
  const pair=range.match(/^(\d+(?:\.\d+)?)\s*[-~～—–至]\s*(\d+(?:\.\d+)?)$/)
  const single=!row?.editor&&/^[<>≤≥]=?\s*\d+(?:\.\d+)?$/.test(range)
  if(range&&!single&&(!pair||Number(pair[1])>Number(pair[2])))throw Error('请填写完整参考范围，例如 4-10。看不清请留空。')
  const next=single?[name,value,range,unit].join(' '):[name,value,unit,pair?pair[1]+'-'+pair[2]:range].filter(Boolean).join(' ')
  if(!row)return text.trimEnd()+'\n'+next
  const raw=row.editor?.raw||row.evidence?.quote
  const start=row.editor?.start??row.evidence?.span_start
  const chars=Array.from(text)
  if(!raw||start==null||start<0||chars.slice(start,start+Array.from(raw).length).join('')!==raw)
    throw Error('原文位置已变化，请先更新预览。')
  if(raw.startsWith('result|'))throw Error('结构化记录请在原文按“项目 | 结果 | 单位 | 下限 | 上限”修改。')
  if(row.editor?.uncertain_tail&&(!row.unit||row.reason))throw Error('单位后仍有无法归类的文字，请点“修改识别文字”对照原件修正整行。')
  if(!row.editor){
    // A normal (non-grid) evidence quote can include a date, notes or other tests.
    // Retain everything outside the precise server-supplied spans.
    const initial=initialCells(row)
    const edits:{a:number;b:number;replacement:string}[]=[]
    function change(key:string,replacement:string){
      const field=row?.evidence?.fields?.[key]
      const a=field?.span_start,b=field?.span_end
      if(a==null||b==null||a<start!||b>start!+Array.from(raw!).length||chars.slice(a,b).join('')!==field?.text)
        throw Error('无法准确定位该列，请在原文核对。')
      edits.push({a,b,replacement})
    }
    if(name!==initial.name)throw Error('本行含有其他文字，项目名称请在原文核对。')
    if(value!==initial.value)change('value',value)
    if(unit!==initial.unit)change('unit',unit)
    if(range!==initial.range){
      if(pair&&!row.evidence?.fields?.reference_range){
        change('reference_lower',pair[1])
        change('reference_upper',pair[2])
      }else if(single)change('reference_range',range)
      else throw Error('请在原文核对这项的参考范围格式。')
    }
    for(const {a,b,replacement} of edits.sort((x,y)=>y.a-x.a))chars.splice(a,b-a,replacement)
    return chars.join('')
  }
  const end=start+Array.from(raw).length
  return chars.slice(0,start).join('')+next+chars.slice(end).join('')
}
