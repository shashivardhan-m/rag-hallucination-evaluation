import React from 'react';
import {
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
  Legend,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';

export interface ComparisonRadarProps {
  data: Array<{ metric: string; standard: number; rag: number }>;
  title?: string;
  height?: number;
}

export const ComparisonRadar: React.FC<ComparisonRadarProps> = ({
  data,
  title,
  height = 300,
}) => {
  if (!data || data.length === 0) {
    return (
      <div
        className="flex items-center justify-center rounded-xl border border-dashed text-xs"
        style={{
          height: `${height}px`,
          borderColor: 'var(--color-border)',
          color: 'var(--color-text-tertiary)',
        }}
      >
        No comparison data available
      </div>
    );
  }

  return (
    <div className="w-full">
      {title && (
        <h4
          className="text-xs font-semibold uppercase tracking-wider mb-2"
          style={{ color: 'var(--color-text-secondary)' }}
        >
          {title}
        </h4>
      )}

      <div style={{ width: '100%', height: `${height}px` }}>
        <ResponsiveContainer width="100%" height="100%">
          <RadarChart
            cx="50%"
            cy="50%"
            outerRadius="70%"
            data={data}
            margin={{ top: 10, right: 20, bottom: 10, left: 20 }}
          >
            <PolarGrid stroke="var(--color-border)" />
            <PolarAngleAxis
              dataKey="metric"
              tick={{ fill: 'var(--color-text-secondary)', fontSize: 11 }}
            />
            <PolarRadiusAxis
              angle={30}
              domain={[0, 1]}
              stroke="var(--color-text-tertiary)"
              tick={{ fill: 'var(--color-text-tertiary)', fontSize: 10 }}
              tickFormatter={(v) => `${Math.round(v * 100)}%`}
            />
            <Tooltip
              content={({ active, payload }) => {
                if (active && payload && payload.length) {
                  const metricName = payload[0]?.payload?.metric;
                  return (
                    <div
                      className="p-3 rounded-lg border shadow-xl text-xs backdrop-blur-md space-y-1.5"
                      style={{
                        backgroundColor: 'var(--color-bg-card)',
                        borderColor: 'var(--color-border-active)',
                        color: 'var(--color-text-primary)',
                      }}
                    >
                      <div className="font-semibold text-[var(--color-text-primary)] border-b border-[var(--color-border)] pb-1">
                        {metricName}
                      </div>
                      {payload.map((entry, index) => {
                        const val = Number(entry.value);
                        return (
                          <div
                            key={index}
                            className="flex items-center justify-between gap-4 font-mono"
                          >
                            <span className="flex items-center gap-1.5">
                              <span
                                className="w-2 h-2 rounded-full"
                                style={{ backgroundColor: entry.color }}
                              />
                              <span style={{ color: 'var(--color-text-secondary)' }}>
                                {entry.name}:
                              </span>
                            </span>
                            <span className="font-bold text-[var(--color-text-primary)]">
                              {(val * 100).toFixed(1)}%
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  );
                }
                return null;
              }}
            />
            <Legend
              wrapperStyle={{
                fontSize: '11px',
                color: 'var(--color-text-secondary)',
                paddingTop: '8px',
              }}
            />
            <Radar
              name="Standard LLM"
              dataKey="standard"
              stroke="var(--color-rose)"
              fill="var(--color-rose)"
              fillOpacity={0.25}
              strokeWidth={2}
            />
            <Radar
              name="RAG Pipeline"
              dataKey="rag"
              stroke="var(--color-teal)"
              fill="var(--color-teal)"
              fillOpacity={0.3}
              strokeWidth={2}
            />
          </RadarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};

export default ComparisonRadar;
