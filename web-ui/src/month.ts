const pad=(n:number)=>String(n).padStart(2,'0')
export function shiftMonth(day:string,offset:number){
  const [year,month]=day.split('-').map(Number)
  const target=new Date(year,month-1+offset,1)
  return target.getFullYear()+'-'+pad(target.getMonth()+1)+'-01'
}
export function monthDays(day:string){
  const [year,month]=day.split('-').map(Number)
  const offset=(new Date(year,month-1,1).getDay()+6)%7
  const size=new Date(year,month,0).getDate()
  return Array.from({length:Math.ceil((size+offset)/7)*7},(_,i)=>
    i<offset||i>=offset+size?'':day.slice(0,7)+'-'+pad(i-offset+1))
}
