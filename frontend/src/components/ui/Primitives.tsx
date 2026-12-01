import React from "react";
import { clsx } from "clsx";

export function GlassCard({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div className={clsx("glass-panel rounded-2xl p-5", className)}>
      {children}
    </div>
  );
}

export function StatCard({
  label,
  value,
  subtext,
  icon,
  accent = "cyan",
}: {
  label: string;
  value: string | number;
  subtext?: string;
  icon: React.ReactNode;
  accent?: "cyan" | "purple" | "emerald" | "amber";
}) {
  const accentMap = {
    cyan: "text-cyan-400 bg-cyan-500/10 border-cyan-500/20",
    purple: "text-violet-400 bg-violet-500/10 border-violet-500/20",
    emerald: "text-emerald-400 bg-emerald-500/10 border-emerald-500/20",
    amber: "text-amber-400 bg-amber-500/10 border-amber-500/20",
  };

  return (
    <div className="glass-card rounded-2xl p-5 flex items-start justify-between gap-4">
      <div>
        <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
          {label}
        </p>
        <p className="mt-2 text-2xl font-display font-bold text-slate-50">
          {value}
        </p>
        {subtext && (
          <p className="mt-1 text-xs text-slate-400">{subtext}</p>
        )}
      </div>
      <div className={clsx("p-2.5 rounded-xl border", accentMap[accent])}>
        {icon}
      </div>
    </div>
  );
}

export function Badge({
  children,
  variant = "neutral",
}: {
  children: React.ReactNode;
  variant?: "cyan" | "purple" | "emerald" | "amber" | "rose" | "neutral";
}) {
  const styles = {
    cyan: "bg-cyan-500/10 text-cyan-300 border-cyan-500/30",
    purple: "bg-violet-500/10 text-violet-300 border-violet-500/30",
    emerald: "bg-emerald-500/10 text-emerald-300 border-emerald-500/30",
    amber: "bg-amber-500/10 text-amber-300 border-amber-500/30",
    rose: "bg-rose-500/10 text-rose-300 border-rose-500/30",
    neutral: "bg-slate-800/70 text-slate-300 border-slate-700/70",
  };
  return (
    <span
      className={clsx(
        "inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium border",
        styles[variant]
      )}
    >
      {children}
    </span>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return (
    <div
      className={clsx(
        "animate-pulse rounded-xl bg-slate-800/60",
        className
      )}
    />
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon: React.ReactNode;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="glass-panel rounded-2xl p-10 text-center flex flex-col items-center justify-center max-w-lg mx-auto">
      <div className="p-3.5 rounded-2xl bg-slate-800/80 border border-slate-700/60 text-cyan-400 mb-4">
        {icon}
      </div>
      <h3 className="text-lg font-display font-semibold text-slate-100">
        {title}
      </h3>
      <p className="mt-2 text-sm text-slate-400 leading-relaxed">
        {description}
      </p>
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}
