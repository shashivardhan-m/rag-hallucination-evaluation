import React, { useEffect, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { ChevronRight, Cpu, Database, RefreshCw } from 'lucide-react';
import { healthAPI } from '../../api/client';
import { useSettingsStore } from '../../store/settingsStore';

const titles: Record<string, string> = {
  '/': 'Overview', '/documents': 'Documents', '/playground': 'Playground',
  '/evaluation': 'Evaluation', '/experiments': 'Experiment Lab', '/analytics': 'Analytics', '/settings': 'Settings',
};
type ApiStatus = 'checking' | 'connected' | 'offline';
async function checkHealth(): Promise<ApiStatus> {
  try {
    const res = await healthAPI.check();
    return res.status === 'ok' || res.status === 'healthy' ? 'connected' : 'offline';
  } catch { return 'offline'; }
}

export const TopBar: React.FC = () => {
  const { pathname } = useLocation();
  const { llmBackend, llmModel, embeddingModel } = useSettingsStore();
  const [status, setStatus] = useState<ApiStatus>('checking');
  const [refreshing, setRefreshing] = useState(false);
  useEffect(() => {
    let active = true;
    const poll = async () => {
      const result = await checkHealth();
      if (active) setStatus(result);
    };
    void poll();
    const interval = setInterval(poll, 30000);
    return () => { active = false; clearInterval(interval); };
  }, []);
  async function refresh() {
    setRefreshing(true);
    setStatus(await checkHealth());
    setRefreshing(false);
  }
  const color = status === 'connected' ? 'var(--color-emerald)' : status === 'offline' ? 'var(--color-rose)' : 'var(--color-amber)';
  return (
    <header className="workspace-topbar">
      <div className="workspace-breadcrumb">
        <Link to="/">Workspace</Link><ChevronRight size={14} aria-hidden="true" />
        <strong>{titles[pathname] || 'Overview'}</strong>
      </div>
      <div className="workspace-status">
        <span className="workspace-model embedding-model" title={embeddingModel}><Database size={14}/><span className="truncate max-w-[140px]">{embeddingModel.split('/').pop()}</span></span>
        <span className="workspace-model" title={llmBackend + ': ' + llmModel}><Cpu size={14}/><span className="capitalize">{llmBackend}</span><span className="truncate max-w-[145px]">{llmModel}</span></span>
        <button className="status-button" type="button" onClick={refresh} disabled={refreshing} title="Refresh API connection">
          <span className="status-dot" style={{ background: color }} />
          <span>{status === 'connected' ? 'Connected' : status === 'offline' ? 'Offline' : 'Checking'}</span>
          <RefreshCw size={13} className={refreshing ? 'animate-spin' : ''} aria-hidden="true" />
        </button>
      </div>
    </header>
  );
};
export default TopBar;
