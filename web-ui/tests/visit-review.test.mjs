import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { review, summary, compareRows, rangeText } from '../src/visitReview.ts'

const { plan } = JSON.parse(readFileSync(new URL('../src/demoRecords.json', import.meta.url), 'utf8'))
const slides = (year='',department='',flagged=false)=>review(plan,year,department,flagged)
test('adjacent and first-to-last comparisons preserve a reversal and percentage points',()=>{
  const view=slides()
  assert.equal(view.all.length,9)
  assert.deepEqual(view.series[0].rows.map(r=>r.step),['起点','+1.1 mmol/L','-0.6 mmol/L'])
  assert.equal(view.series[0].total,'+0.5 mmol/L')
  assert.equal(view.series[1].total,'+0.2 个百分点')
  assert.equal(view.alerts[0].value,6.5)
  assert.equal(view.alerts[0].reference_range.upper,6.1)
})
test('year filters rows but preserve cross-year candidate evidence',()=>{
  const v=slides('2024','内分泌科')
  assert.equal(v.all.length,2)
  assert.equal(v.followups[0].matches.length,2)
  assert.equal(v.series[0].total,'仅一次记录')
  assert.doesNotMatch(v.questions.join(''),/历次结果/)
  assert.equal(slides('2026','',true).all.length,0)
  assert.equal(slides('','',true).all.length,3)
})
test('handout is limited to selected tests and keeps provenance',()=>{
  const v=slides('','心血管内科')
  assert.equal(v.all.length,3)
  assert.match(summary(v),/SYN-2025/)
  assert.match(summary(v),/用药清单/)
  assert.doesNotMatch(summary(v),/血糖|糖化|6\.5/)
  assert.equal(slides('','肾内科').all.length,0)
})
test('same-day ambiguity, reference bounds and mixed units do not produce invented comparisons',()=>{
  const p=slides().all[0]
  assert.equal(compareRows([p,p]).total,'同日多条，待核对')
  assert.equal(compareRows([p,{...p,report_date:'2025-06-01',unit:'mg/dL'}]).total,'单位不一致，暂不比较')
  assert.equal(rangeText({lower:null,upper:6.1,text:'<6.1'}),'<6.1')
})
test('personal link is labelled separately and does not rewrite candidates',()=>{
  const copy=structuredClone(plan)
  copy.followups[0].confirmed_report_id='SYN-2025'
  const text=summary(review(copy,'','',false))
  assert.match(text,/本人关联 2025-06-18/)
  assert.match(text,/候选 2026-07-11/)
  assert.match(text,/不能证明已按计划复查/)
})
