import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  FileText,
  FolderOpen,
  Loader2,
  Upload,
  X,
} from 'lucide-react'
import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
} from 'react'
import { Link } from 'react-router-dom'
import { ApiError } from '../api/client'
import { uploadDocument } from '../api/documents'
import { DocumentTypeBadge } from '../components/documents/DocumentTypeBadge'
import { useAuth } from '../context/useAuth'
import type { DocumentFileType, UploadResult } from '../types/document'
import { formatFileSize } from '../utils/documentFormat'

const SUPPORTED_EXTENSIONS = ['.txt', '.pdf', '.csv', '.md'] as const
const EXTENSION_TO_TYPE: Record<string, DocumentFileType> = {
  '.txt': 'TXT',
  '.pdf': 'PDF',
  '.csv': 'CSV',
  '.md': 'MD',
}

type UploadPhase = 'idle' | 'selected' | 'uploading' | 'success' | 'error'

function getFileExtension(filename: string): string {
  const lastDot = filename.lastIndexOf('.')
  if (lastDot < 0) {
    return ''
  }
  return filename.slice(lastDot).toLowerCase()
}

function validateSelectedFile(file: File): string | null {
  const extension = getFileExtension(file.name)
  if (!extension || !(extension in EXTENSION_TO_TYPE)) {
    return `Unsupported file type${extension ? ` (${extension})` : ''}. Supported formats: TXT, PDF, CSV, and MD.`
  }
  return null
}

export function UploadPage() {
  const { accessToken } = useAuth()
  const [phase, setPhase] = useState<UploadPhase>('idle')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [validationError, setValidationError] = useState<string | null>(null)
  const [errorState, setErrorState] = useState<{
    isDuplicate: boolean
    message: string
  } | null>(null)
  const [uploadResult, setUploadResult] = useState<UploadResult | null>(null)
  const [isDragActive, setIsDragActive] = useState(false)

  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const abortControllerRef = useRef<AbortController | null>(null)
  const isMountedRef = useRef(true)

  useEffect(() => {
    isMountedRef.current = true
    return () => {
      isMountedRef.current = false
      abortControllerRef.current?.abort()
    }
  }, [])

  function resetInputElement() {
    if (fileInputRef.current) {
      fileInputRef.current.value = ''
    }
  }

  function acceptSingleFile(file: File) {
    const validation = validateSelectedFile(file)
    setSelectedFile(file)
    setValidationError(validation)
    setErrorState(null)
    setUploadResult(null)
    setPhase(validation ? 'error' : 'selected')
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const files = event.target.files
    if (!files || files.length === 0) {
      return
    }
    if (files.length > 1) {
      setValidationError('Select one file at a time.')
      setErrorState(null)
      setUploadResult(null)
      setPhase('error')
      return
    }
    acceptSingleFile(files[0])
  }

  function handleDragOver(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    if (phase === 'uploading') {
      return
    }
    setIsDragActive(true)
  }

  function handleDragLeave(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setIsDragActive(false)
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setIsDragActive(false)
    if (phase === 'uploading') {
      return
    }
    const files = event.dataTransfer.files
    if (!files || files.length === 0) {
      return
    }
    if (files.length > 1) {
      setSelectedFile(null)
      setValidationError('Drop one file at a time.')
      setErrorState(null)
      setUploadResult(null)
      setPhase('error')
      resetInputElement()
      return
    }
    acceptSingleFile(files[0])
  }

  function handleRemoveFile() {
    if (phase === 'uploading') {
      return
    }
    setSelectedFile(null)
    setValidationError(null)
    setErrorState(null)
    setPhase(uploadResult ? 'success' : 'idle')
    resetInputElement()
  }

  async function performUpload() {
    if (!accessToken || phase === 'uploading') {
      return
    }
    if (!selectedFile) {
      setValidationError('Choose a supported file before uploading.')
      setPhase('error')
      return
    }
    const validation = validateSelectedFile(selectedFile)
    if (validation) {
      setValidationError(validation)
      setPhase('error')
      return
    }

    abortControllerRef.current?.abort()
    const controller = new AbortController()
    abortControllerRef.current = controller

    setPhase('uploading')
    setValidationError(null)
    setErrorState(null)
    setUploadResult(null)

    try {
      const result = await uploadDocument(
        accessToken,
        selectedFile,
        controller.signal,
      )
      if (!isMountedRef.current || controller.signal.aborted) {
        return
      }
      setUploadResult(result)
      setSelectedFile(null)
      setPhase('success')
      resetInputElement()
    } catch (error) {
      if (!isMountedRef.current || controller.signal.aborted) {
        return
      }
      if (error instanceof ApiError) {
        setErrorState({
          isDuplicate: error.status === 409,
          message: error.detail,
        })
      } else {
        setErrorState({
          isDuplicate: false,
          message: 'Could not upload the document right now. Please try again.',
        })
      }
      setPhase('error')
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    void performUpload()
  }

  const isUploading = phase === 'uploading'
  const selectedExtension = selectedFile
    ? getFileExtension(selectedFile.name)
    : ''
  const selectedFileType = selectedExtension
    ? EXTENSION_TO_TYPE[selectedExtension] ?? null
    : null

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Upload Documents
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Upload a TXT, PDF, CSV, or Markdown file to your personal document library.
          </p>
        </div>

        <Link
          to="/library"
          className="inline-flex items-center gap-2 self-start rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 shadow-xs transition hover:bg-slate-50"
        >
          <FolderOpen className="h-4 w-4" />
          <span>Document Library</span>
        </Link>
      </div>

      {uploadResult && phase === 'success' && (
        <div
          role="status"
          className="rounded-xl border border-emerald-200 bg-emerald-50 p-5 text-emerald-900 shadow-xs"
        >
          <div className="flex items-start gap-3">
            <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600" />
            <div className="min-w-0 flex-1 space-y-3">
              <div>
                <p className="text-sm font-semibold">
                  Document uploaded successfully
                </p>
                <p className="mt-0.5 text-sm text-emerald-800">
                  {uploadResult.message}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3 rounded-lg border border-emerald-200/80 bg-white/80 px-3.5 py-2.5 text-sm">
                <span className="font-semibold text-slate-700">
                  Document No. #{uploadResult.document.owner_document_number}
                </span>
                <span className="truncate font-medium text-slate-900">
                  {uploadResult.document.name}
                </span>
                <DocumentTypeBadge fileType={uploadResult.document.file_type} />
                <span className="text-xs text-slate-500">
                  {formatFileSize(uploadResult.document.file_size)}
                </span>
              </div>

              <div className="flex flex-wrap gap-3 pt-1">
                <Link
                  to={`/documents/${uploadResult.document.id}`}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-700 px-3.5 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-emerald-800"
                >
                  <span>Inspect Document</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
                <Link
                  to="/library"
                  className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-300 bg-white px-3.5 py-2 text-xs font-semibold text-emerald-800 transition hover:bg-emerald-100"
                >
                  <span>Return to Document Library</span>
                </Link>
              </div>
            </div>
          </div>
        </div>
      )}

      {validationError && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-red-200 bg-red-50 px-4 py-3.5 text-sm text-red-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <div>
            <p className="font-medium">Invalid file selection</p>
            <p className="mt-0.5 text-red-700">{validationError}</p>
          </div>
        </div>
      )}

      {errorState && (
        <div
          role="alert"
          className={
            errorState.isDuplicate
              ? 'flex flex-col gap-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3.5 text-sm text-amber-900 sm:flex-row sm:items-center sm:justify-between'
              : 'flex flex-col gap-3 rounded-xl border border-red-200 bg-red-50 px-4 py-3.5 text-sm text-red-800 sm:flex-row sm:items-center sm:justify-between'
          }
        >
          <div className="flex items-start gap-2.5">
            {errorState.isDuplicate ? (
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            ) : (
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
            )}
            <div>
              <p className="font-medium">
                {errorState.isDuplicate
                  ? 'Duplicate document detected'
                  : 'Upload failed'}
              </p>
              <p
                className={`mt-0.5 ${
                  errorState.isDuplicate ? 'text-amber-800' : 'text-red-700'
                }`}
              >
                {errorState.message}
              </p>
            </div>
          </div>

          {errorState.isDuplicate ? (
            <Link
              to="/library"
              className="inline-flex shrink-0 items-center justify-center rounded-lg border border-amber-300 bg-white px-3 py-1.5 text-xs font-semibold text-amber-900 shadow-xs transition hover:bg-amber-100"
            >
              Browse Library
            </Link>
          ) : (
            <button
              type="button"
              onClick={() => void performUpload()}
              disabled={!selectedFile || isUploading}
              className="inline-flex shrink-0 items-center justify-center rounded-lg border border-red-300 bg-white px-3 py-1.5 text-xs font-semibold text-red-700 shadow-xs transition hover:bg-red-100 disabled:opacity-60"
            >
              Retry
            </button>
          )}
        </div>
      )}

      <form
        onSubmit={handleSubmit}
        className="space-y-5 rounded-xl border border-slate-200 bg-white p-6 shadow-xs"
      >
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={[
            'rounded-xl border-2 border-dashed px-6 py-10 text-center transition',
            isUploading
              ? 'cursor-not-allowed border-slate-200 bg-slate-50 opacity-75'
              : isDragActive
                ? 'border-indigo-500 bg-indigo-50/70'
                : 'border-slate-300 bg-slate-50/60 hover:border-slate-400',
          ].join(' ')}
        >
          <input
            ref={fileInputRef}
            id="document-upload-input"
            type="file"
            accept={SUPPORTED_EXTENSIONS.join(',')}
            disabled={isUploading}
            onChange={handleFileChange}
            className="sr-only"
          />

          <Upload className="mx-auto h-9 w-9 text-indigo-500" />
          <p className="mt-3 text-sm font-semibold text-slate-900">
            Drag and drop a document here, or choose a file
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Accepted formats: PDF, TXT, CSV, and MD (one file per upload).
          </p>

          <div className="mt-5">
            <label
              htmlFor="document-upload-input"
              className={[
                'inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 shadow-xs transition hover:bg-slate-50',
                isUploading ? 'pointer-events-none opacity-60' : '',
              ].join(' ')}
            >
              <span>{selectedFile ? 'Choose another file' : 'Choose file'}</span>
            </label>
          </div>
        </div>

        {selectedFile && (
          <div className="flex flex-col gap-3 rounded-lg border border-slate-200 bg-slate-50 p-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex min-w-0 items-center gap-3">
              <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-white text-slate-500 ring-1 ring-slate-200">
                <FileText className="h-5 w-5" />
              </span>
              <div className="min-w-0">
                <p className="truncate text-sm font-medium text-slate-900">
                  {selectedFile.name}
                </p>
                <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                  <span>{formatFileSize(selectedFile.size)}</span>
                  {selectedFileType ? (
                    <DocumentTypeBadge fileType={selectedFileType} />
                  ) : (
                    <span className="rounded bg-red-100 px-1.5 py-0.5 font-medium text-red-700">
                      {selectedExtension || 'No extension'}
                    </span>
                  )}
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={handleRemoveFile}
              disabled={isUploading}
              aria-label="Remove selected file"
              className="inline-flex items-center justify-center gap-1.5 self-start rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-60 sm:self-auto"
            >
              <X className="h-3.5 w-3.5" />
              <span>Remove</span>
            </button>
          </div>
        )}

        <div className="flex flex-col gap-3 border-t border-slate-100 pt-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="text-xs text-slate-500">
            {isUploading ? (
              <span className="inline-flex items-center gap-2 font-medium text-indigo-700">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>
                  Uploading and validating document with the server...
                </span>
              </span>
            ) : (
              <span>
                Files are hashed for duplicate detection and queued for extraction.
              </span>
            )}
          </div>

          <button
            type="submit"
            disabled={
              !selectedFile || Boolean(validationError) || isUploading
            }
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isUploading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Upload className="h-4 w-4" />
            )}
            <span>{isUploading ? 'Uploading...' : 'Upload Document'}</span>
          </button>
        </div>
      </form>
    </div>
  )
}
