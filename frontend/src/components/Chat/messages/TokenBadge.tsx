import type { UsagePayload, TurnUsage } from "@/types";

function fmt(n: number): string {
  if (n < 1000) return String(n);
  if (n < 1_000_000) return `${(n / 1000).toFixed(n < 10_000 ? 1 : 0)}k`;
  return `${(n / 1_000_000).toFixed(2)}M`;
}

/** Turn-level summary badge — inline variant for use inside a <button>. */
export function TurnTotalBadge({ turnUsage }: { turnUsage: TurnUsage }) {
  return (
    <span className="relative group/tokens inline-block flex-shrink-0" data-print-hide>
      <span className="text-[10px] font-mono text-muted-foreground/45 cursor-default">
        ↑{fmt(turnUsage.input_tokens)} ↓{fmt(turnUsage.output_tokens)}
      </span>
      <span
        className="pointer-events-none absolute top-full right-0 mt-1 z-10
                   min-w-[190px] px-2.5 py-1.5 rounded-md
                   bg-foreground text-background text-[11px] font-mono
                   opacity-0 group-hover/tokens:opacity-100 transition-opacity duration-150 shadow-lg
                   flex flex-col"
      >
        <span className="flex justify-between gap-4 mb-1 pb-1 border-b border-background/20 opacity-70">
          <span>本轮</span>
          <span>{turnUsage.calls} 次调用</span>
        </span>
        {turnUsage.model && (
          <span className="flex justify-between gap-4 mb-1">
            <span className="opacity-70">模型</span>
            <span className="truncate max-w-[120px]" title={turnUsage.model}>
              {turnUsage.model}
            </span>
          </span>
        )}
        <span className="flex justify-between gap-4">
          <span className="opacity-70">输入</span>
          <span>{turnUsage.input_tokens.toLocaleString()}</span>
        </span>
        <span className="flex justify-between gap-4">
          <span className="opacity-70">输出</span>
          <span>{turnUsage.output_tokens.toLocaleString()}</span>
        </span>
        {turnUsage.cache_read_tokens > 0 && (
          <span className="flex justify-between gap-4">
            <span className="opacity-70">缓存读取</span>
            <span>{turnUsage.cache_read_tokens.toLocaleString()}</span>
          </span>
        )}
        {turnUsage.cache_creation_tokens > 0 && (
          <span className="flex justify-between gap-4">
            <span className="opacity-70">缓存写入</span>
            <span>{turnUsage.cache_creation_tokens.toLocaleString()}</span>
          </span>
        )}
        <span className="flex justify-between gap-4 mt-1 pt-1 border-t border-background/20 font-semibold">
          <span className="opacity-70">总计</span>
          <span>{turnUsage.total_tokens.toLocaleString()}</span>
        </span>
      </span>
    </span>
  );
}

/** Per-call badge — for use in ThinkingMessage and other per-message contexts. */
export function TokenBadge({ usage }: { usage: UsagePayload }) {
  const hasCache = usage.cache_read_tokens > 0 || usage.cache_creation_tokens > 0;

  return (
    <span className="relative group/badge inline-block" data-print-hide>
      <span
        className="inline-flex items-center gap-1 text-[10px] text-muted-foreground
                   px-1.5 py-0.5 rounded border border-border bg-background/60 font-mono
                   cursor-default"
      >
        ↑{fmt(usage.input_tokens)} ↓{fmt(usage.output_tokens)}
        {hasCache && <span className="opacity-70">· 缓存</span>}
      </span>
      <span
        className="pointer-events-none absolute top-full left-0 mt-1 z-10
                   min-w-[160px] px-2.5 py-1.5 rounded-md
                   bg-foreground text-background text-[11px] font-mono
                   opacity-0 group-hover/badge:opacity-100 transition-opacity duration-150
                   shadow-lg flex flex-col"
      >
        <span className="flex justify-between gap-4">
          <span className="opacity-70">输入</span>
          <span>{usage.input_tokens.toLocaleString()}</span>
        </span>
        <span className="flex justify-between gap-4">
          <span className="opacity-70">输出</span>
          <span>{usage.output_tokens.toLocaleString()}</span>
        </span>
        {usage.cache_read_tokens > 0 && (
          <span className="flex justify-between gap-4">
            <span className="opacity-70">缓存读取</span>
            <span>{usage.cache_read_tokens.toLocaleString()}</span>
          </span>
        )}
        {usage.cache_creation_tokens > 0 && (
          <span className="flex justify-between gap-4">
            <span className="opacity-70">缓存写入</span>
            <span>{usage.cache_creation_tokens.toLocaleString()}</span>
          </span>
        )}
        <span className="flex justify-between gap-4 mt-1 pt-1 border-t border-background/20 font-semibold">
          <span className="opacity-70">总计</span>
          <span>{usage.total_tokens.toLocaleString()}</span>
        </span>
      </span>
    </span>
  );
}
