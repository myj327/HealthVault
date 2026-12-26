import { test } from 'node:test'
import assert from 'node:assert/strict'
import { emptyArchive, organize, proposeRoutine, rowsFor, visitRows } from '../src/archive.ts'

const build=(...quotes)=>rowsFor(emptyArchive,quotes.map((quote,i)=>({
  report_id:'s'+i,report_date:'2025-01-0'+(i+1),indicators:[],facility:'',
  imaging_findings:[{finding_type:'plaque',body_site:'颈动脉',laterality:'unspecified',location:'',
    state:'有',original_dimensions:'8×2',original_unit:'mm',evidence:{quote}}]
})),{})
const phrase='把斑块按双侧和多部位分开'
const old=['group_sites']
const a='双侧颈动脉及分叉处可见低回声斑块，较大者约8×2mm'
const b='双侧颈动脉可见低回声斑块，较大者约8×2mm'
const rows=build(a,b)

test('a proposed procedure preserves each measurement once and checks conflicting scopes',()=>{
  assert.deepEqual(proposeRoutine('我看不出两次斑块量的是不是同一处',rows,old)?.steps,['review_plaque_scope','group_sites'])
  const proposal=proposeRoutine(phrase,rows,old)
  assert.deepEqual(proposal.steps,['review_plaque_scope','group_sites'])
  const result=organize(rows,proposal.steps)
  assert.deepEqual(proposal.preview,result.cards)
  assert.deepEqual(result.cards.flatMap(c=>c.lines).map(l=>l.split(' · ').at(-1)),[a,b])
  assert.match(result.cards[0].title,/多部位/)
  assert.match(result.cards[1].title,/双侧/)
  assert.match(result.questions.join(' '),/低回声.*不同/)
  assert.match(result.questions.join(' '),/相同尺寸.*重复/)
  assert.equal(proposeRoutine(phrase,rows,proposal.steps),null)
})
test('no scope inference with missing sources, uncertain findings or unrelated visits',()=>{
  assert.equal(proposeRoutine(phrase,build(a),old),null)
  assert.equal(proposeRoutine(phrase+'并判断是否缩小',rows,old),null)
  const conflicts=['18×2mm','3.8×2mm','6×8×2mm','8×2mm/s','8×2mm，另有5mm']
  for(const invalid of [...conflicts.map(s=>({quote:b.replace('8×2mm',s)})),
    {quote:''},{state:'未见'},{state:'待核对'},{label:'结节'},{size:'3×1 mm'}]){
    const input=build(a,b)
    Object.assign(input[0].findings[0],invalid)
    assert.equal(proposeRoutine(phrase,input,old),null)
    assert.deepEqual(organize(input,['review_plaque_scope']),organize(input,old))
  }
  assert.equal(organize(visitRows(rows,[],true),['review_plaque_scope']).cards.length,0)
})
test('replaying the steps recalculates questions and preserves other findings',()=>{
  const next=build(b,b)
  next[0].findings.push({label:'结节',site:'甲状腺',side:'左',state:'未见',size:'',shape:''})
  const result=organize(next,proposeRoutine(phrase,rows,old).steps)
  assert.doesNotMatch(result.questions.join(' '),/范围不同/)
  assert.match(result.questions.join(' '),/哪一侧/)
  assert.equal(result.cards.length,2)
  assert.match(result.cards[1].lines[0],/结节.*未见/)
})
