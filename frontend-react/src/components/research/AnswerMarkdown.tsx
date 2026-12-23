import { Children, isValidElement, useEffect, useRef, type ReactNode } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Link } from 'react-router-dom'
import { sourceHref } from '../../utils/source'
import type { Citation } from '../../types/chat'

interface ChartData {
  type: 'bar' | 'line' | 'pie'
  title: string
  labels: string[]
  series: { name: string; values: number[] }[]
  unit?: string
}

const palette = ['#6959d3', '#07847c', '#c56a16', '#bb5280', '#3982c6', '#71802f']

function readChart(source: string): ChartData | null {
  try {
    const value = JSON.parse(source)
    if (!['bar', 'line', 'pie'].includes(value?.type) || typeof value.title !== 'string' ||
      !Array.isArray(value.labels) || value.labels.length < 2 || value.labels.length > 40 ||
      !value.labels.every((label: unknown) => typeof label === 'string') ||
      !Array.isArray(value.series) || !value.series.length || value.series.length > 12 ||
      !value.series.every((item: ChartData['series'][number]) => typeof item?.name === 'string' &&
        Array.isArray(item.values) && item.values.length === value.labels.length && item.values.every(Number.isFinite)) ||
      (value.unit != null && typeof value.unit !== 'string')) return null
    if (value.type === 'pie' && (value.series.length !== 1 || value.series[0].values.some((n: number) => n < 0))) return null
    return value
  } catch {
    return null
  }
}

function Chart({ chart }: { chart: ChartData }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    context.clearRect(0, 0, 640, 240)
    if (chart.type === 'pie') {
      const values = chart.series[0].values
      const max = Math.max(...values)
      if (!max) return
      const sum = values.reduce((total, value) => total + value / max, 0)
      let angle = -Math.PI / 2
      values.forEach((value, index) => {
        const end = angle + (value / max / sum) * 2 * Math.PI
        context.beginPath()
        context.fillStyle = palette[index % palette.length]
        context.moveTo(320, 120)
        context.arc(320, 120, 102, angle, end)
        context.fill()
        angle = end
      })
      return
    }
    const values = chart.series.flatMap((series) => series.values)
    const scale = Math.max(1, ...values.map(Math.abs))
    const low = Math.min(0, ...values) / scale
    const high = Math.max(0, ...values) / scale
    const y = (value: number) => 211 - ((value / scale - low) / (high - low || 1)) * 192
    const slot = 604 / chart.labels.length
    const zero = y(0)
    context.strokeStyle = '#8591a9'
    context.beginPath()
    context.moveTo(18, zero)
    context.lineTo(622, zero)
    context.stroke()
    chart.series.forEach((series, seriesIndex) => {
      context.fillStyle = context.strokeStyle = palette[seriesIndex % palette.length]
      context.lineWidth = 2.75
      context.beginPath()
      series.values.forEach((value, index) => {
        const x = 18 + (index + .5) * slot
        if (chart.type === 'line') {
          if (index === 0) context.moveTo(x, y(value))
          else context.lineTo(x, y(value))
        } else {
          const width = slot * .78 / chart.series.length
          context.fillRect(x - slot * .39 + seriesIndex * width, Math.min(y(value), zero), Math.max(1, width - 1), Math.max(1, Math.abs(zero - y(value))))
        }
      })
      if (chart.type === 'line') context.stroke()
    })
  }, [chart])

  return <figure className="workspace-panel workspace-tint my-3">
    <figcaption className="font-semibold">{chart.title}{chart.unit && ` (${chart.unit})`}</figcaption>
    <canvas ref={canvas} width={640} height={240} className="mx-auto w-full max-w-2xl"
      role="img" aria-label={`${chart.type} chart. Data is available in the table below.`} />
    <div className="overflow-x-auto">
      <table>
        <thead><tr><th scope="col">Category</th>{chart.series.map((series, index) => <th scope="col" key={index}>
          {chart.type !== 'pie' && <span aria-hidden style={{ color: palette[index % palette.length] }}>● </span>}{series.name}
        </th>)}</tr></thead>
        <tbody>{chart.labels.map((label, index) => <tr key={index}><th scope="row">
          {chart.type === 'pie' && <span aria-hidden style={{ color: palette[index % palette.length] }}>● </span>}{label}
        </th>{chart.series.map((series, position) => <td key={position}>{series.values[index]}</td>)}</tr>)}</tbody>
      </table>
    </div>
  </figure>
}

export function AnswerMarkdown({ content, citations = [] }: { content: string; citations?: Citation[] }) {
  const sources = new Map(citations.map((citation) => [citation.number, citation]))
  function linkCitations(children: ReactNode) {
    return Children.map(children, (child) => typeof child !== 'string' ? child :
      child.split(/(\[\d+(?:\s*,\s*\d+)*\]|【\d+(?:\s*,\s*\d+)*】)/g).map((part, index) => {
        if (!/^(?:\[\d+(?:\s*,\s*\d+)*\]|【\d+(?:\s*,\s*\d+)*】)$/.test(part)) return part
        return <span key={index}>{part[0]}{part.slice(1, -1).split(',').map((number, position) => {
          const citation = sources.get(Number(number))
          return <span key={position}>{position > 0 && ', '}{citation
            ? <Link to={sourceHref(citation.document_id, citation.chunk_id, citation.page_number)} aria-label={`Citation ${citation.number}: ${citation.filename}`}>{citation.number}</Link>
            : number.trim()}</span>
        })}{part.at(-1)}</span>
      }))
  }
  return <div className="ws-prose">
    <Markdown skipHtml remarkPlugins={[remarkGfm]} components={{
      a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer">{children}</a>,
      img: ({ alt }) => <span>{alt}</span>,
      p: ({ children }) => <p>{linkCitations(children)}</p>,
      li: ({ children }) => <li>{linkCitations(children)}</li>,
      td: ({ children }) => <td>{linkCitations(children)}</td>,
      table: ({ children }) => <div className="my-3 overflow-x-auto"><table>{children}</table></div>,
      pre: ({ children }) => {
        if (isValidElement<{ className?: string; children?: ReactNode }>(children) &&
          children.props.className === 'language-chart' && typeof children.props.children === 'string') {
          const chart = readChart(children.props.children)
          if (chart) return <Chart chart={chart} />
        }
        return <pre>{children}</pre>
      },
    }}>{content}</Markdown>
  </div>
}
