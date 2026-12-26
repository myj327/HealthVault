import {test} from 'node:test'
import assert from 'node:assert/strict'
import {editRow,initialCells} from '../src/labEdit.ts'
import {monthDays,shiftMonth} from '../src/month.ts'
import {auditLabs,visitRows,organize,proposeRoutine} from '../src/archive.ts'

test('repair only the selected result even when the other column contains the same digits',()=>{
  const raw='RDW-CV 14 11-'
  const before='📄\nMCV 14 fL '
  const row={editor:{raw,start:Array.from(before).length,abbr:'RDW-CV',value:'14'},flag:'unknown'}
  const fields=initialCells(row,{abbr:'RDW-CV',unit:'%'})
  assert.equal(fields.range,'')
  assert.equal(editRow(before+raw+' PLT 150',row,fields),before+'RDW-CV 14 % PLT 150')
  assert.throws(()=>editRow('x'+before+raw,row,fields))
  assert.throws(()=>editRow(before+raw,row,{...fields,range:'11-'}))
  assert.throws(()=>editRow(before+raw,row,{...fields,range:'9-2'}))
  assert.equal(editRow('原文',undefined,{name:'空腹血糖',value:'5.1',unit:'mmol/L',range:'3.9–6.1'}),'原文\n空腹血糖 5.1 mmol/L 3.9-6.1')
})
test('an attention filter and a department keep exactly the visible lab codes',()=>{
  const row=makeRow('2025-01-01','high','U',8)
  row.report.indicators.push({...row.report.indicators[0],code:'other',display_name:'其他科项目'})
  row.advice='转述的医嘱'
  for(const attention of [true,false]){
    const selected=visitRows([row],[{report_id:row.date,code:'test'}],attention)
    const cards=organize(selected,['reconcile_labs']).cards
    assert.equal(cards.length,1)
    assert.doesNotMatch(cards[0].title,/其他科/)
    assert.equal(selected[0].advice,attention?'':row.advice)
  }
})
test('ordinary rows preserve a leading date and a trailing note',()=>{
  const quote='检查日期 2025-01-01 空腹血糖 5.1 mmol/L 3.9-6.1 医嘱：带片'
  const index=quote.indexOf('5.1')
  const row={display_name:'空腹血糖',value:5.1,unit:'mmol/L',reference_range:{lower:3.9,upper:6.1},
    evidence:{quote,span_start:0,fields:{value:{text:'5.1',span_start:index,span_end:index+3}}}}
  assert.equal(editRow(quote,row,{...initialCells(row),value:'5.3'}),quote.replace('5.1','5.3'))
  assert.throws(()=>editRow('WBC 5 mmol/L',{editor:{raw:'WBC 5',start:0,uncertain_tail:true}},
    {name:'WBC',value:'5',unit:'10^9/L',range:''}),/原件/)
})
test('month grid is Monday-first, leap-year and year transition safe',()=>{
  const days=monthDays('2024-02-14')
  assert.equal(days[3],'2024-02-01')
  assert.equal(days.filter(Boolean).length,29)
  assert.equal(days.length%7,0)
  assert.equal(shiftMonth('2024-01-31',-1),'2023-12-01')
  assert.equal(shiftMonth('2024-12-01',1),'2025-01-01')
  assert.equal(monthDays('2024-09-01')[6],'2024-09-01')
})
function makeRow(date,flag,unit,value,upper=6){
  return {date,facility:'医院',department:'内分泌科',departments:['内分泌科'],findings:[],
    report:{report_id:date,indicators:[{code:'test',display_name:'项目',value,unit,flag,reference_range:{lower:3,upper}}]}}
}
test('same-day records do not imply recurrence or a first-to-last difference',()=>{
  const row=makeRow('2025-01-01','high','A',9)
  const [group]=auditLabs([row,row])
  assert.equal(group.days,1)
  assert.equal(group.delta,null)
  assert.match(group.label,/同日/)
  const [mixed]=auditLabs([row,makeRow('2025-02-01','normal','B',4)])
  assert.equal(mixed.delta,null)
  assert.match(mixed.label,/单位不同/)
})
test('trial runs are ordered, include intervening results, and recompute when records change',()=>{
  const first={...makeRow('2025-01-01','high','A',8),advice:'带上报告'}
  const rows=[makeRow('2025-03-02','high','A',9,7),makeRow('2025-02-01','normal','A',4),first]
  const proposal=proposeRoutine('先找反复异常的指标，再列医嘱和同科后续材料',rows,[])
  assert.deepEqual(proposal.steps,['reconcile_labs','match_advice'])
  assert.match(proposal.preview[0].title,/2 个日期/)
  assert.match(proposal.preview[0].title,/参考范围有变化/)
  assert.equal(proposal.preview[0].lines.length,3)
  assert.ok(proposal.preview[0].lines[1].includes('2025-02-01'))
  assert.equal(auditLabs(rows)[0].delta,1)
  assert.match(organize(rows.slice(1),proposal.steps).cards[0].title,/单日/)
  assert.equal(proposeRoutine('找反复异常的指标然后自动用药',rows,[]),null)
})
