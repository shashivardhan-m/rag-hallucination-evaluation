import React from 'react';
import { Loader2 } from 'lucide-react';

export interface LoadingStateProps {
  message?: string;
  submessage?: string;
  fullPage?: boolean;
  size?: 'sm' | 'md' | 'lg';
}

export const LoadingState: React.FC<LoadingStateProps> = ({
  message = 'Loading...',
  submessage,
  fullPage = false,
  size = 'md',
}) => {
  const sizeMap = {
    sm: { icon: 'w-5 h-5', text: 'text-xs' },
    md: { icon: 'w-8 h-8', text: 'text-sm' },
    lg: { icon: 'w-12 h-12', text: 'text-base' },
  }[size];

  const content = (
    <div className="flex flex-col items-center justify-center gap-3 p-6 text-center fade-in">
      <div className="relative">
        <Loader2
          className={`${sizeMap.icon} animate-spin text-[var(--color-accent-primary)]`}
        />
        <div
          className="absolute inset-0 rounded-full blur-md opacity-30"
          style={{ backgroundColor: 'var(--color-accent-primary)' }}
        />
      </div>

      <div className="space-y-1">
        <p
          className={`${sizeMap.text} font-medium`}
          style={{ color: 'var(--color-text-primary)' }}
        >
          {message}
        </p>
        {submessage && (
          <p
            className="text-xs"
            style={{ color: 'var(--color-text-tertiary)' }}
          >
            {submessage}
          </p>
        )}
      </div>
    </div>
  );

  if (fullPage) {
    return (
      <div className="fixed inset-0 z-50 flex items-center justify-center bg-[var(--color-bg-primary)]/80 backdrop-blur-sm">
        <div
          className="p-8 rounded-2xl border shadow-2xl"
          style={{
            backgroundColor: 'var(--color-bg-card)',
            borderColor: 'var(--color-border)',
          }}
        >
          {content}
        </div>
      </div>
    );
  }

  return <div className="w-full py-8 flex items-center justify-center">{content}</div>;
};

export default LoadingState;
