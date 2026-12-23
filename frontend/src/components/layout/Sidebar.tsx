import React from 'react';
import { Link, NavLink } from 'react-router-dom';
import {
  LayoutDashboard, FileText, MessageSquare, FlaskConical, Beaker,
  BarChart2, Settings, Moon, Sun, ShieldCheck,
} from 'lucide-react';
import { useSettingsStore } from '../../store/settingsStore';

const groups = [
  { name: 'Workspace', items: [
    { name: 'Overview', to: '/', icon: LayoutDashboard },
    { name: 'Documents', to: '/documents', icon: FileText },
    { name: 'Playground', to: '/playground', icon: MessageSquare },
    { name: 'Evaluation', to: '/evaluation', icon: FlaskConical },
  ] },
  { name: 'Research', items: [
    { name: 'Experiment Lab', to: '/experiments', icon: Beaker },
    { name: 'Analytics', to: '/analytics', icon: BarChart2 },
  ] },
  { name: 'Preferences', items: [
    { name: 'Settings', to: '/settings', icon: Settings },
  ] },
];

export const Sidebar: React.FC = () => {
  const { theme, toggleTheme } = useSettingsStore();
  return (
    <aside className="workspace-sidebar">
      <Link to="/" className="workspace-brand">
        <span className="brand-mark"><ShieldCheck size={22} aria-hidden="true" /></span>
        <span><span className="brand-name">RAG Eval</span><span className="brand-subtitle">Research workspace</span></span>
      </Link>
      <nav className="workspace-nav" aria-label="Main navigation">
        {groups.map(group => (
          <React.Fragment key={group.name}>
            <div className="nav-group-label">{group.name}</div>
            {group.items.map(({ name, to, icon: Icon }) => (
              <NavLink key={to} to={to} end={to === '/'}
                className={({ isActive }) => 'workspace-nav-link' + (isActive ? ' active' : '')}>
                <Icon size={17} aria-hidden="true" /> <span>{name}</span>
              </NavLink>
            ))}
          </React.Fragment>
        ))}
      </nav>
      <div className="workspace-sidebar-footer">
        <button type="button" className="btn btn-secondary w-full justify-start" onClick={toggleTheme}
          aria-label={theme === 'light' ? 'Switch to dark mode' : 'Switch to light mode'}>
          {theme === 'light' ? <Moon size={16} /> : <Sun size={16} />}
          <span className="theme-label">{theme === 'light' ? 'Dark mode' : 'Light mode'}</span>
        </button>
      </div>
    </aside>
  );
};
export default Sidebar;
