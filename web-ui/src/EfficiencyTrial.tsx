import {useState} from 'react'

// Disjoint, equally sized synthetic cases. Only the presentation changes.
const dates = ['2023-02-16','2023-10-07','2024-04-12','2024-09-03','2025-01-15','2025-08-22']
const cases = [
  {id:'A', values: [5.2,4.9,5.3,5.7,5.8,5.6], codes:[47,62,19,83,24,51]},
  {id:'B', values: [5.4,5.1,5.9,5.8,5.7,5.9], codes:[92,33,66,14,57,28]},
]
type Result = {caseId:string;mode:string;seconds:number;value:boolean;delta:boolean;source:boolean;score:number}

export default function EfficiencyTrial(){
  const [order] = useState(()=>({manualFirst:Math.random()<0.5, offset:Math.random()<0.5?0:1}))
  const [results,setResults] = useState<Result[]>([])
  const [start,setStart] = useState<number|null>(null)
  const round=results.length
  const manual=(round===0)===order.manualFirst
  const current=cases[(round+order.offset)%2]
  const reports=dates.map((date,i)=>({date,code:current.codes[i],value:current.values[i]}))
  const latest=reports[reports.length-1]
  const diff=Number((latest.value-reports[0].value).toFixed(1))
  const mode=manual?'手动查原件':'系统整理'
  function submit(data:FormData) {
    if (start===null) return
    const value=Number(data.get('value'))===latest.value
    const delta=Number(data.get('delta'))===diff
    const source=Number(data.get('source'))===latest.code
    setResults([...results,{caseId:current.id,mode,seconds:Math.round((performance.now()-start)/100)/10,
      value,delta,source,score:Number(value)+Number(delta)+Number(source)}])
    setStart(null)
  }
  return <section className="hv-sheet"><span className="hv-kicker">匿名体验　/　合成数据</span>
    <h2>找一条记录，需要多久？</h2>
    {round===2?<div aria-live="polite">
      <p>本次两轮结果仅反映这一轮操作，未上传或保存。</p>
      {results.map(r=><div className="hv-follow" key={r.caseId}><div className="hv-between"><strong>{r.mode} · 组 {r.caseId}</strong><b>{r.seconds} 秒　{r.score}/3 项正确</b></div>
        <div>数值{r.value?'正确':'错误'}　差值{r.delta?'正确':'错误'}　出处{r.source?'正确':'错误'}</div></div>)}
      <a className="primary-button" download="healthvault-trial.json" href={'data:application/json;charset=utf-8,'+encodeURIComponent(JSON.stringify({version:1,results},null,2))}>导出本次结果</a>
      <button className="text-button" onClick={()=>window.location.reload()}>结束体验</button>
    </div>:<>
      <p>第 {round+1} 轮，共 2 轮。请找出最新的空腹血糖、与最早一次相比的差值，以及最新报告的编号。</p>
      {start===null?<><p className="hv-caption">两组不同的合成档案，每组 6 份。随机安排组别与查看方式，开始后计时，提交即停止。请勿输入个人资料。</p>
        <button className="primary-button" onClick={()=>setStart(performance.now())}>开始第 {round+1} 轮 · {mode}</button></>:<>
        <h3>{mode}　/　组 {current.id}</h3>
        {manual?<div className="hv-trial-list">{reports.map((r,i)=><details key={r.code}><summary>报告 {r.code}</summary>
          <p>{r.date}<br/>糖化血红蛋白　{[5.6,5.7,5.3,5.4,5.8,5.7][i]}%<br/>空腹血糖　{r.value} mmol/L<br/>甘油三酯　{[1.5,1.6,1.7,1.5,1.4,1.3][i]} mmol/L</p></details>)}</div>
        :<div className="hv-follow"><strong>空腹血糖　{reports[0].value} → {latest.value} mmol/L　变化 +{diff} mmol/L</strong>
          <p>最早　{reports[0].date}　报告 {reports[0].code}<br/>最近　{latest.date}　报告 {latest.code}</p></div>}
        <form onSubmit={e=>{e.preventDefault();submit(new FormData(e.currentTarget))}}>
          <div className="hv-trial-fields">{[['value','最新值（mmol/L）'],['delta','最新减最早（mmol/L）'],['source','最新报告编号']].map(([key,label])=>
            <label key={key} className="field-label">{label}<input type="number" step="any" inputMode="decimal" name={key} required autoComplete="off"/></label>)}</div>
          <button type="submit" className="primary-button">提交并停止计时</button>
        </form>
      </>}
    </>}
  </section>
}
