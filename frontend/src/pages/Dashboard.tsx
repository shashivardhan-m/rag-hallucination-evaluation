import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight, AlertCircle, Activity, Beaker, FileText, FlaskConical,
  MessageSquare, RefreshCw, ShieldCheck, Plus, BarChart2,
} from 'lucide-react';
import { analyticsAPI, qaAPI, getErrorMessage } from '../api/client';
import type { AnalyticsSummary, MetricTimeSeries, QASession } from '../types';
import { MetricCard } from '../components/ui/MetricCard';
import { ExperimentLineChart } from '../components/charts/ExperimentLineChart';

const workflow = [
  { title: 'Add documents', description: 'Build your knowledge base', to: '/documents', icon: FileText },
  { title: 'Evaluate an answer', description: 'Check claims against evidence', to: '/evaluation', icon: ShieldCheck },
  { title: 'Run an experiment', description: 'Compare retrieval configurations', to: '/experiments', icon: Beaker },
];
const retrievalEvidence = [
  { label: 'BM25', recall: 85.07, latency: 7.63 },
  { label: 'Dense BGE', recall: 97.73, latency: 41.62 },
  { label: 'Hybrid', recall: 96.13, latency: 53.19 },
  { label: 'Hybrid + rerank', recall: 98.00, latency: 340.38 },
];

const displayLatency = (value: number | undefined) => value === undefined ? '—' : `${Math.round(value).toLocaleString()} ms`;

export const Dashboard: React.FC = () => {
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null);
  const [timeSeries, setTimeSeries] = useState<MetricTimeSeries[]>([]);
  const [sessions, setSessions] = useState<QASession[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [lastRefreshed, setLastRefreshed] = useState<string | null>(null);
  const [benchmarkMetric, setBenchmarkMetric] = useState<'recall' | 'latency'>('recall');

  async function loadSnapshot(signal?: AbortSignal) {
    const [overview, trends, recent] = await Promise.allSettled([
      analyticsAPI.getSummary(), analyticsAPI.getMetricsOverTime(20), qaAPI.getSessions(5),
    ]);
    if (signal?.aborted) return;
    if (overview.status === 'fulfilled') setSummary(overview.value);
    if (trends.status === 'fulfilled' && Array.isArray(trends.value)) setTimeSeries(trends.value);
    if (recent.status === 'fulfilled' && Array.isArray(recent.value)) setSessions(recent.value);
    const failed = [overview, trends, recent].find(result => result.status === 'rejected');
    if (failed?.status === 'rejected') setError(getErrorMessage(failed.reason));
    else setLastRefreshed(new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }));
    setLoading(false);
  }
  function refreshSnapshot() {
    setLoading(true);
    setError(null);
    void loadSnapshot();
  }
  useEffect(() => {
    const controller = new AbortController();
    void loadSnapshot(controller.signal);
    return () => controller.abort();
  }, []);

  const evaluated = (summary?.total_evaluations ?? 0) > 0;
  const hasQueries = (summary?.total_qa_sessions ?? 0) > 0;
  const latencyDelta = hasQueries && summary && summary.avg_standard_latency_ms > 0
    ? (summary.avg_rag_latency_ms / summary.avg_standard_latency_ms - 1) * 100 : null;

  return (
    <div className="dashboard">
      <div className="dashboard-heading">
        <div>
          <h1>Research overview</h1>
          <p>Evaluate factual grounding, compare retrieval, and track your experiments.</p>
        </div>
        <div className="dashboard-actions">
          <button type="button" className="btn btn-secondary" onClick={refreshSnapshot} disabled={loading}>
            <RefreshCw size={15} className={loading ? 'animate-spin' : ''} /> Refresh
          </button>
          <Link to="/playground" className="btn btn-primary"><Plus size={17} /> New query</Link>
        </div>
      </div>

      {error && <div role="status" className="flex flex-wrap items-center gap-2 rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-card)] p-3 text-sm">
        <AlertCircle size={17} style={{color:'var(--color-amber)'}} />
        <span className="flex-1 min-w-[160px]">Live workspace data is unavailable. {error}</span>
        <button type="button" className="btn btn-secondary btn-sm" onClick={refreshSnapshot} disabled={loading}>Retry connection</button>
      </div>}

      <section aria-label="Live workspace metrics" className="dashboard-metrics">
        <MetricCard label="Q&A sessions" value={summary?.total_qa_sessions ?? '—'} icon={<MessageSquare size={17}/>} loading={loading} sublabel="Queries run in your workspace" />
        <MetricCard label="Experiments" value={summary?.total_experiments ?? '—'} icon={<Beaker size={17}/>} color="var(--color-teal)" loading={loading} sublabel="Experiment configurations" />
        <MetricCard label="Mean faithfulness" value={evaluated ? summary!.avg_faithfulness : '—'} format="percentage" icon={<ShieldCheck size={17}/>} color="var(--color-emerald)" loading={loading} sublabel="Across evaluated answers" />
        <MetricCard label="Hallucination rate" value={evaluated ? summary!.avg_hallucination_rate : '—'} format="percentage" icon={<AlertCircle size={17}/>} color="var(--color-rose)" loading={loading} sublabel="Unsupported claims" />
      </section>

      <div className="dashboard-charts">
        <section className="dashboard-panel">
          <div className="panel-heading">
            <div><h2>Published retrieval benchmark</h2><p>250 questions · 2,000 passages · K=5</p></div>
            <a className="text-xs font-medium text-[var(--color-accent-primary)] hover:underline shrink-0" href="https://github.com/shashivardhan-m/rag-hallucination-evaluation/blob/main/EXPERIMENT_RESULTS.md" target="_blank" rel="noreferrer">View evidence ↗</a>
          </div>
          <div className="tabs mb-5 max-w-[310px]" role="group" aria-label="Benchmark metric">
            <button type="button" className={'tab '+(benchmarkMetric==='recall'?'active':'')} aria-pressed={benchmarkMetric==='recall'} onClick={()=>setBenchmarkMetric('recall')}>Recall@5</button>
            <button type="button" className={'tab '+(benchmarkMetric==='latency'?'active':'')} aria-pressed={benchmarkMetric==='latency'} onClick={()=>setBenchmarkMetric('latency')}>Mean latency</button>
          </div>
          <div className="space-y-4">
            {retrievalEvidence.map(row => {
              const value = row[benchmarkMetric];
              return <div key={row.label}>
                <div className="flex justify-between items-baseline text-sm gap-2 mb-1.5">
                  <span className="font-medium">{row.label}</span>
                  <span className="font-semibold tabular-nums">{value.toFixed(2)}{benchmarkMetric==='recall'?'%':' ms'}</span>
                </div>
                <div className="h-3 rounded-sm overflow-hidden bg-[var(--color-bg-tertiary)]">
                  <div className="h-full rounded-sm transition-all duration-300" style={{width: `${value/(benchmarkMetric==='recall'?100:350)*100}%`, background:row.label==='Dense BGE'?'var(--color-accent-primary)':'var(--color-border-active)'}} />
                </div>
              </div>;
            })}
          </div>
          <p className="text-xs text-[var(--color-text-tertiary)] mt-5 pt-3 border-t border-[var(--color-border)]">Verified historical benchmark. These numbers are not live workspace measurements.</p>
        </section>

        <section className="dashboard-panel">
          <div className="panel-heading">
            <div><h2>Faithfulness over time</h2><p>Latest 20 workspace evaluations</p></div>
            <Activity size={19} className="text-[var(--color-text-tertiary)]" />
          </div>
          {timeSeries.length > 0 ? <ExperimentLineChart data={timeSeries} xKey="timestamp" lines={[{key:'faithfulness',color:'var(--color-accent-primary)',label:'Faithfulness'}]} height={220} yDomain={[0,1]} /> :
            <div className="empty-chart" style={{minHeight:220}}>
              <BarChart2 size={30} /><strong>{loading?'Loading evaluations…':'No evaluations yet'}</strong>
              <span>{error?'Connect the backend to load your evaluation history.':'Run an evaluation to start tracking faithfulness.'}</span>
              {!loading && <Link to="/evaluation" className="btn btn-secondary btn-sm">Open evaluation <ArrowRight size={13}/></Link>}
            </div>}
          <div className="metric-strip">
            <div><strong>{displayLatency(hasQueries?summary?.avg_rag_latency_ms:undefined)}</strong><span>RAG latency</span></div>
            <div><strong>{displayLatency(hasQueries?summary?.avg_standard_latency_ms:undefined)}</strong><span>Baseline latency</span></div>
            <div><strong>{latencyDelta===null?'—':(latencyDelta>=0?'+':'')+latencyDelta.toFixed(1)+'%'}</strong><span>Latency change</span></div>
          </div>
        </section>
      </div>

      {evaluated && summary && <section className="dashboard-panel">
        <div className="panel-heading"><div><h2>Evaluation quality</h2><p>Aggregate live scores</p></div><Link to="/analytics" className="text-sm font-medium text-[var(--color-accent-primary)]">Analytics →</Link></div>
        <div className="grid grid-cols-2 gap-4">
          {[['Answer relevance',summary.avg_answer_relevance],['Correctness',summary.avg_answer_correctness]].map(([label,value])=>
            <div key={label} className="rounded-lg p-3 bg-[var(--color-bg-tertiary)]"><div className="text-xs text-[var(--color-text-secondary)]">{label}</div><strong className="text-xl tabular-nums">{(Number(value)*100).toFixed(1)}%</strong></div>)}
        </div>
      </section>}

      <section aria-label="Workspace actions">
        <div className="flex items-center justify-between mb-3"><h2 className="font-semibold text-sm">Research workflow</h2><span className="text-xs text-[var(--color-text-tertiary)]">{summary ? summary.total_documents+' documents · '+summary.total_chunks+' indexed chunks' : 'Manage your workspace'}</span></div>
        <div className="dashboard-workflow">
          {workflow.map(({title,description,to,icon:Icon})=><Link key={to} to={to} className="workflow-link">
            <span className="workflow-icon"><Icon size={18}/></span><span className="flex-1 min-w-0"><strong>{title}</strong><small>{description}</small></span><ArrowRight size={16} className="shrink-0 text-[var(--color-text-tertiary)]"/>
          </Link>)}
        </div>
      </section>

      <section className="dashboard-panel">
        <div className="panel-heading">
          <div><h2>Recent Q&A sessions</h2><p>{lastRefreshed?'Last refreshed '+lastRefreshed:'Most recent workspace queries'}</p></div>
          <Link to="/evaluation" className="text-sm text-[var(--color-accent-primary)] font-medium flex items-center gap-1 shrink-0">View evaluations <ArrowRight size={14}/></Link>
        </div>
        {sessions.length===0 ? <div className="empty-chart" style={{minHeight:130}}>
          <MessageSquare size={22}/><strong>{loading?'Loading sessions…':'No sessions recorded'}</strong><Link to="/playground" className="text-sm text-[var(--color-accent-primary)] font-medium">Run a query →</Link>
        </div> : <div className="overflow-x-auto"><table className="workspace-table">
          <thead><tr><th>Question</th><th>Model</th><th>RAG</th><th>Baseline</th><th>Top K</th><th>Action</th></tr></thead>
          <tbody>{sessions.map(s=><tr key={s.id}>
            <td className="min-w-[180px] max-w-[330px]"><div className="font-medium truncate" title={s.question}>{s.question}</div><div className="text-xs text-[var(--color-text-tertiary)] mt-0.5">{s.session_time?new Date(s.session_time).toLocaleString():'—'}</div></td>
            <td className="max-w-[180px] truncate" title={s.model_used??undefined}>{s.model_used??'—'}</td>
            <td className="whitespace-nowrap">{displayLatency(s.rag_latency_ms)}</td><td className="whitespace-nowrap">{displayLatency(s.standard_latency_ms)}</td><td>{s.top_k??'—'}</td>
            <td><Link to={`/evaluation?session_id=${s.id}`} className="btn btn-secondary btn-sm"><FlaskConical size={13}/> Evaluate</Link></td>
          </tr>)}</tbody>
        </table></div>}
      </section>
    </div>
  );
};
export default Dashboard;
