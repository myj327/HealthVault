import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import './styles.css'
import './enhancements.css'
import './workspace.css'
import Experience from './Experience'

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>{new URLSearchParams(location.search).has('demo') ? <Experience /> : <App />}</React.StrictMode>,
)
