import { build } from 'vite'
import { mkdir, readFile, writeFile } from 'node:fs/promises'

// Use the same CSS and components as the demo route. Write a single portable
// document with no external scripts or styles, even when opened via file://.
const results = await build({
  define:{'process.env.NODE_ENV': JSON.stringify('production')},
  build:{
    lib:{entry:'src/offline.tsx', name:'HealthVaultDemo', formats:['iife']},
    write:false, cssCodeSplit:false, minify:'esbuild',
  },
})
const files = [results].flat().flatMap(bundle=>bundle.output)
const js = files.find(file=>file.type==='chunk' && file.isEntry)?.code
const css = files.find(file=>file.fileName.endsWith('.css'))?.source
if (!js || !css || js.includes('/api/profiles/') || js.includes('/api/auth/')) {
  throw Error('Expected a self-contained guest demo without app API routes')
}
const template = await readFile('index.html','utf8')
const html = template
  .replace('</head>', () => '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'; script-src \'unsafe-inline\'"><style>'+css+'</style></head>')
  .replace('<script type="module" src="/src/main.tsx"></script>', () => '<script>'+js.replace(/<\/script/gi, '<\\/script')+'</script>')
if (html.includes('src="/src/')) throw Error('Demo entry was not replaced')
await mkdir('dist',{recursive:true})
await writeFile('dist/HealthVault-demo.html',html)
console.log('Created dist/HealthVault-demo.html')
