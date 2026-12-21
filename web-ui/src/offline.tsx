import { createRoot } from 'react-dom/client'
import Experience from './Experience'
import './styles.css'
import './enhancements.css'
import './workspace.css'

// No account, API, draft or model modules belong in the portable demo.
createRoot(document.getElementById('root')!).render(<Experience offline />)
