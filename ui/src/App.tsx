import { lazy, Suspense } from 'react'
import { Route, Routes } from 'react-router-dom'
import { Header } from './components/Header'
import { Skeleton } from './components/States'
import { HealthProvider } from './hooks/useHealth'
import Analyze from './pages/Analyze'

const Compare = lazy(() => import('./pages/Compare'))
const Evals = lazy(() => import('./pages/Evals'))

export default function App() {
  return (
    <HealthProvider>
      <Header />
      <main className="mx-auto max-w-[1360px] px-6 py-6">
        <Suspense fallback={<Skeleton className="h-40 w-full" />}>
          <Routes>
            <Route path="/" element={<Analyze />} />
            <Route path="/compare" element={<Compare />} />
            <Route path="/evals" element={<Evals />} />
            <Route path="*" element={<p className="text-sm text-slate-600">Page not found.</p>} />
          </Routes>
        </Suspense>
      </main>
    </HealthProvider>
  )
}
