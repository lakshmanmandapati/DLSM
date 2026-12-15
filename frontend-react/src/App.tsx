import { lazy, Suspense } from 'react'
import { BrowserRouter, Navigate, Route, Routes, useParams } from 'react-router-dom'
import { ProtectedRoute } from './components/auth/ProtectedRoute'
import { AppShell } from './components/layout/AppShell'
import { AuthProvider } from './context/AuthContext'
import { DocumentDetailPage } from './pages/DocumentDetailPage'
import { EmbeddingMapPage } from './pages/EmbeddingMapPage'
import { LoginPage } from './pages/LoginPage'
import { RepositoriesPage } from './pages/RepositoriesPage'
import { SearchPage } from './pages/SearchPage'
import { StatusPage } from './pages/StatusPage'
import { UploadPage } from './pages/UploadPage'

const AskPage = lazy(() => import('./pages/AskPage').then((module) => ({ default: module.AskPage })))
const SharesPage = lazy(() => import('./pages/SharesPage').then((module) => ({ default: module.SharesPage })))
const PublicSharePage = lazy(() => import('./pages/SharesPage').then((module) => ({ default: module.PublicSharePage })))

function LegacyDocumentLink() {
  const { id, page } = useParams()
  return <Navigate to={id ? `/documents/${encodeURIComponent(id)}?page=${encodeURIComponent(page ?? '')}` : '/'} replace />
}

export function App() {
  return <AuthProvider>
    <BrowserRouter>
      <div className="app-content">
        <Suspense fallback={<p className="p-6 text-center" role="status">Loading workspace…</p>}>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
            <Route path="/share/:token" element={<PublicSharePage />} />
            <Route element={<ProtectedRoute />}>
              <Route element={<AppShell />}>
                <Route path="/" element={<RepositoriesPage />} />
                <Route path="/ask" element={<AskPage />} />
                <Route path="/search" element={<SearchPage />} />
                <Route path="/shares" element={<SharesPage />} />
                <Route path="/status" element={<StatusPage />} />
                <Route path="/upload" element={<UploadPage />} />
                <Route path="/embeddings/:id" element={<EmbeddingMapPage />} />
                <Route path="/documents/:id" element={<DocumentDetailPage />} />
                <Route path="/documents/:id/versions/:version/pages/:page" element={<LegacyDocumentLink />} />
              </Route>
            </Route>
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </div>
    </BrowserRouter>
  </AuthProvider>
}

export default App
