import {test} from 'node:test'
import assert from 'node:assert/strict'
import {emptyArchive,filterRows,organize,proposeRoutine,rowsFor} from '../src/archive.ts'
import {review} from '../src/visitReview.ts'
const visit=(id,department,date,advice='',findings=[])=>({id,department,kind:'门诊病历',facility:'',date_of_visit:date,advice,findings,version:1,notes:'记录 '+id})
const build=(...entries)=>rowsFor({...emptyArchive,entries},[],{})
const first=visit('first','口腔科','2025-01-01','转述')
const fields=side=>({side,label:'结节',site:'部位',size:'',state:'有',shape:''})
const second=visit('second','眼科','2025-01-02','',[fields('左'),fields('右'),fields('未注明')])
test('department lookups combine explicit reports, notes and instructions, never unrelated numbers',()=>{
  const report={report_id:'r',report_date:'2025-04-20',facility:'',indicators:[{code:'x',display_name:'字段'}]}
  const a={...emptyArchive,entries:[first,second],labels:{r:{department:'口腔科',kind:'检查报告'}}}
  const rows=rowsFor(a,[report],{})
  assert.equal(filterRows(rows,'口腔科','','').length,2)
  assert.equal(filterRows(rows,'','医嘱','转述').length,1)
  const view=review({observations:[report],followups:[]},'','口腔科',false)
  assert.equal(view.series.length,0)
})
test('a correction needs applicable material and must change output',()=>{
  const note='先按部位和左右分开影像，再列医嘱和同科后续材料'
  assert.equal(proposeRoutine(note,build(first),[]),null)
  const result=proposeRoutine(note,build(first,second),[])
  assert.deepEqual(result.steps,['group_sites','match_advice'])
  assert.equal(result.preview.length,4)
  assert.equal(proposeRoutine(note,build(first,second),result.steps),null)
  assert.equal(proposeRoutine(note+'并发送给他人',build(first,second),[]),null)
})
test('a saved procedure re-evaluates changed inputs instead of saving past conclusions',()=>{
  const next=visit('late','口腔科','2025-02-01')
  const steps=['match_advice']
  assert.match(organize(build(first,second),steps).cards[0].lines[0],/未找到/)
  const result=organize(build(first,second,next),steps)
  assert.equal(result.cards[0].lines.length,1)
  assert.match(result.cards[0].lines[0],/待核对用途.*late/)
  assert.equal(organize(build(first,second,next),[]).cards.length,0)
})
