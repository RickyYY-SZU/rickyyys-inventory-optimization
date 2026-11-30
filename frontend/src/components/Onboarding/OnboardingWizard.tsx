import { useState, useRef, useEffect } from "react";
import { Check, Eye, EyeOff, Loader2, X } from "lucide-react";
import { saveDisplaySettings, saveLlmSettings, testLlmKey } from "@/api/settings";
import { useDisplayStore } from "@/store/display";

type Provider = "deepseek" | "anthropic" | "openai" | "google" | "bedrock" | "openai-compatible";
type HeaderPair = { key: string; value: string };

interface WizardProps {
  onComplete: () => void;
  onDismiss: () => void;
}

// ─── Model options ─────────────────────────────────────────────────────────────

const CUSTOM_MODEL_VALUE = "__custom__";

const MODELS = {
  deepseek: [
    { value: "deepseek-chat", label: "DeepSeek Chat", note: "推荐" },
  ],
  anthropic: [
    { value: "claude-opus-4-7",           label: "Claude Opus 4.7",    note: "能力最强" },
    { value: "claude-sonnet-4-6",         label: "Claude Sonnet 4.6",  note: "推荐"  },
    { value: "claude-haiku-4-5-20251001", label: "Claude Haiku 4.5",   note: "速度最快"      },
  ],
  openai: [
    { value: "gpt-4o",      label: "GPT-4o",      note: "推荐" },
    { value: "gpt-4o-mini", label: "GPT-4o Mini", note: "速度最快"     },
    { value: "o1",          label: "o1",           note: "推理模型"   },
  ],
  google: [
    { value: "gemini-2.0-flash",   label: "Gemini 2.0 Flash",   note: "推荐" },
    { value: "gemini-1.5-pro",     label: "Gemini 1.5 Pro",     note: "能力最强"},
    { value: "gemini-1.5-flash",   label: "Gemini 1.5 Flash",   note: "速度最快"     },
  ],
  bedrock: [
    { value: "us.anthropic.claude-sonnet-4-5-20250929-v1:0", label: "Claude Sonnet 4.5 (Bedrock)", note: "推荐" },
    { value: "us.anthropic.claude-haiku-4-5-20251001-v1:0",  label: "Claude Haiku 4.5 (Bedrock)",  note: "速度最快"     },
    { value: CUSTOM_MODEL_VALUE,                              label: "自定义模型 ID",            note: "手动输入" },
  ],
} as Record<Exclude<Provider, "openai-compatible">, { value: string; label: string; note: string }[]>;

function defaultModelFor(p: Provider): string {
  if (p === "openai-compatible") return "";
  const options = MODELS[p];
  return (p === "bedrock" || p === "deepseek" ? options[0] : options[1] ?? options[0]).value;
}

const providerLabel = (p: Provider) =>
  p === "deepseek" ? "DeepSeek"
    : p === "anthropic" ? "Anthropic"
    : p === "openai" ? "OpenAI"
    : p === "google" ? "Google"
    : p === "bedrock" ? "AWS Bedrock"
    : "OpenAI 兼容";

// ─── Step 1 — warm inline sentence ────────────────────────────────────────────

const SAMPLE_NAMES = ["小析", "阿数", "星图", "灵犀", "知微", "洞察", "问数", "数据助手", "分析智能体"];

function Step1Name({ value, onChange, onSubmit }: { value: string; onChange: (v: string) => void; onSubmit: () => void }) {
  const measureRef = useRef<HTMLSpanElement>(null);
  const [inputWidth, setInputWidth] = useState(200);

  // Typewriter cycling state — only active while the user hasn't typed anything
  const [nameIdx, setNameIdx] = useState(0);
  const [charIdx, setCharIdx] = useState(0);
  const [fading, setFading] = useState(false);

  useEffect(() => {
    if (value) return;
    const name = SAMPLE_NAMES[nameIdx];
    if (charIdx < name.length) {
      const t = setTimeout(() => setCharIdx(c => c + 1), 85);
      return () => clearTimeout(t);
    }
    // Fully typed — hold, then fade out and advance to next name
    const t = setTimeout(() => {
      setFading(true);
      setTimeout(() => {
        setNameIdx(i => (i + 1) % SAMPLE_NAMES.length);
        setCharIdx(0);
        setFading(false);
      }, 350);
    }, 1600);
    return () => clearTimeout(t);
  }, [charIdx, nameIdx, value]);

  const typedPlaceholder = value ? "" : SAMPLE_NAMES[nameIdx].slice(0, charIdx);

  // Width tracks whichever is wider: actual value or current placeholder
  useEffect(() => {
    if (measureRef.current) {
      setInputWidth(Math.max(measureRef.current.offsetWidth + 8, 80));
    }
  }, [value, typedPlaceholder]);

  return (
    <div className="flex flex-col justify-center h-full select-none">
      {/* Hidden measuring span */}
      <span
        ref={measureRef}
        aria-hidden
        className="absolute invisible whitespace-pre text-[2.6rem] font-light tracking-[-0.02em]"
      >
        {value || typedPlaceholder || "M"}
      </span>

      {/* The sentence */}
      <div className="text-[2.6rem] font-light tracking-[-0.02em] leading-[1.25] text-foreground">
        你好！我是{" "}
        <span
          className="relative"
          style={{ display: "inline-block", verticalAlign: "baseline", lineHeight: 1 }}
        >
          <input
            autoFocus
            type="text"
            value={value}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                onSubmit();
              } else if (e.key === "Tab" && !value) {
                e.preventDefault();
                onChange(SAMPLE_NAMES[nameIdx]);
              }
            }}
            placeholder=""
            style={{ width: inputWidth, height: "1.15em", lineHeight: 1, padding: 0 }}
            className="inline bg-transparent outline-none border-b-2 border-primary/40
                       hover:border-primary/60 focus:border-primary
                       text-[2.6rem] font-light tracking-[-0.02em]
                       text-primary transition-colors duration-150 pb-0.5 block"
          />
          {/* Cycling typewriter placeholder — only visible when input is empty */}
          {!value && (
            <span
              aria-hidden
              className={`absolute inset-0 pointer-events-none whitespace-pre
                          text-[2.6rem] font-light tracking-[-0.02em] leading-none
                          text-muted-foreground/30 transition-opacity duration-300
                          ${fading ? "opacity-0" : "opacity-100"}`}
            >
              {typedPlaceholder}
            </span>
          )}
        </span>
        ,
      </div>
      <div className="text-[2.6rem] font-light tracking-[-0.02em] leading-[1.25] text-foreground">
        你的数据分析智能体。
      </div>

      <p className="mt-7 text-base text-muted-foreground/60 font-normal tracking-normal">
        你想怎么称呼我？
      </p>
    </div>
  );
}

// ─── Step 2 — model picker, Apple-feeling ──────────────────────────────────────

export type KeyStatus = { state: "idle" } | { state: "testing" } | { state: "ok"; msg: string } | { state: "fail"; msg: string };

interface Step2Props {
  provider: Provider;   onProvider: (p: Provider) => void;
  model: string;        onModel: (m: string) => void;
  customModel: string;  onCustomModel: (m: string) => void;
  showModelInput?: boolean; onShowModelInput?: (v: boolean) => void;
  customUrl?: string;   onCustomUrl?: (u: string) => void;
  customHeaders?: HeaderPair[]; onCustomHeaders?: (h: HeaderPair[]) => void;
  apiKey: string;       onApiKey: (k: string) => void;
  awsRegion: string;    onAwsRegion: (v: string) => void;
  awsAccessKey: string; onAwsAccessKey: (v: string) => void;
  awsSecret: string;    onAwsSecret: (v: string) => void;
  awsSessionToken: string; onAwsSessionToken: (v: string) => void;
  keyStatus: KeyStatus; onVerify: () => void;
}

function Step2Model(p: Step2Props) {
  const [showKey, setShowKey] = useState(false);
  const [showAwsSecret, setShowAwsSecret] = useState(false);
  const models = p.provider !== "openai-compatible" ? MODELS[p.provider as Exclude<Provider, "openai-compatible">] : [];
  const isCustom = p.model === CUSTOM_MODEL_VALUE;

  const handleProvider = (next: Provider) => {
    p.onProvider(next);
    p.onModel(defaultModelFor(next));
    p.onCustomModel("");
    p.onShowModelInput?.(false);
  };

  return (
    <div className="flex flex-col justify-center h-full max-w-lg">
      <div className="text-[2rem] font-light tracking-[-0.02em] leading-[1.3] text-foreground mb-10">
        开始之前，需要先选择一个<br />
        用于思考和回答的模型。
      </div>

      <div className="flex flex-nowrap rounded-xl border border-border p-1 gap-1 mb-7 w-fit max-w-full overflow-x-auto">
        {(["deepseek", "anthropic", "openai", "google", "bedrock", "openai-compatible"] as Provider[]).map((name) => (
          <button
            key={name}
            type="button"
            onClick={() => handleProvider(name)}
            className={`px-3 py-2 rounded-lg text-sm font-medium transition-all duration-150 whitespace-nowrap
              ${p.provider === name
                ? "bg-primary text-primary-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground"
              }`}
          >
            {providerLabel(name)}
          </button>
        ))}
      </div>

      {p.provider !== "openai-compatible" && (
        <div className="space-y-1 mb-4">
          {models.map((m: any) => {
            const active = p.model === m.value;
            return (
              <button
                key={m.value}
                type="button"
                onClick={() => p.onModel(m.value)}
                className={`w-full flex items-center gap-4 px-4 py-3 rounded-xl text-left
                  transition-all duration-150 border
                  ${active
                    ? "border-primary/30 bg-primary/[0.05]"
                    : "border-transparent hover:border-border hover:bg-muted/40"
                  }`}
              >
                <div className={`w-5 h-5 rounded-full border-2 flex-shrink-0 flex items-center justify-center
                  transition-all duration-150
                  ${active ? "border-primary bg-primary" : "border-border"}`}>
                  {active && <div className="w-2 h-2 rounded-full bg-white" />}
                </div>
                <div className="flex-1 min-w-0">
                  <span className={`text-sm font-medium ${active ? "text-foreground" : "text-foreground/80"}`}>
                    {m.label}
                  </span>
                </div>
                <span className={`text-xs flex-shrink-0 ${active ? "text-primary/70" : "text-muted-foreground/50"}`}>
                  {m.note}
                </span>
              </button>
            );
          })}
        </div>
      )}
      {p.provider === "openai-compatible" && (
        <div className="space-y-4 rounded-lg border border-border bg-muted/20 p-4 mb-4">
          <div>
            <label className="text-xs font-medium text-muted-foreground">
              大模型服务地址 <span className="text-primary">*</span>
            </label>
            <input
              type="text"
              value={p.customUrl ?? ""}
              onChange={(e) => p.onCustomUrl?.(e.target.value)}
              placeholder="http://localhost:8000/v1"
              className="w-full mt-1 bg-background border border-border rounded-xl px-4 py-3
                         text-sm font-mono focus:outline-none focus:ring-2 focus:ring-primary/25
                         focus:border-primary/50 placeholder:text-muted-foreground/30"
            />
            <p className="text-xs text-muted-foreground/60 mt-1">OpenAI 兼容接口地址</p>
          </div>
          <div>
            <label className="text-xs font-medium text-muted-foreground">模型名称</label>
            <p className="text-xs text-muted-foreground/60 mt-0.5 mb-2">通常由代理服务决定，仅在需要时覆盖</p>
            {(p.showModelInput || p.customModel) ? (
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  value={p.customModel}
                  onChange={(e) => p.onCustomModel(e.target.value)}
                  placeholder="model-id"
                  className="flex-1 text-xs bg-background border border-border rounded px-2.5 py-1.5 font-mono focus:outline-none focus:ring-1 focus:ring-primary/50 placeholder:text-muted-foreground/30"
                />
                <button
                  type="button"
                  onClick={() => { p.onCustomModel(""); p.onShowModelInput?.(false); }}
                  className="text-muted-foreground/40 hover:text-red-500 transition-colors p-0.5"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => p.onShowModelInput?.(true)}
                className="flex items-center gap-1 text-xs text-muted-foreground hover:text-primary transition-colors"
              >
                + 设置模型名称
              </button>
            )}
          </div>
          <div>
            <label className="text-xs font-medium text-muted-foreground">自定义请求头（可选）</label>
            <p className="text-xs text-muted-foreground/60 mt-0.5 mb-2">用于身份验证或其他请求要求的键值对</p>
            <div className="space-y-1">
              {p.customHeaders && p.customHeaders.map((header, idx) => (
                <div key={idx} className="flex items-center gap-1.5">
                  <input
                    type="text"
                    value={header.key}
                    placeholder="Authorization"
                    onChange={(e) => {
                      const updated = [...(p.customHeaders || [])];
                      updated[idx] = { ...updated[idx], key: e.target.value };
                      p.onCustomHeaders?.(updated);
                    }}
                    className="w-32 text-xs bg-background border border-border rounded px-2.5 py-1.5 font-mono focus:outline-none focus:ring-1 focus:ring-primary/50"
                  />
                  <span className="text-muted-foreground/40 text-xs">=</span>
                  <input
                    type="text"
                    value={header.value}
                    placeholder="Bearer …"
                    onChange={(e) => {
                      const updated = [...(p.customHeaders || [])];
                      updated[idx] = { ...updated[idx], value: e.target.value };
                      p.onCustomHeaders?.(updated);
                    }}
                    className="flex-1 text-xs bg-background border border-border rounded px-2.5 py-1.5 font-mono focus:outline-none focus:ring-1 focus:ring-primary/50"
                  />
                  <button
                    type="button"
                    onClick={() => {
                      const updated = (p.customHeaders || []).filter((_, i) => i !== idx);
                      p.onCustomHeaders?.(updated);
                    }}
                    className="text-muted-foreground/40 hover:text-red-500 transition-colors p-0.5"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
              <button
                type="button"
                onClick={() => {
                  const updated = [...(p.customHeaders || []), { key: "", value: "" }];
                  p.onCustomHeaders?.(updated);
                }}
                className="flex items-center gap-1 text-xs text-muted-foreground hover:text-primary transition-colors"
              >
                + 添加请求头
              </button>
            </div>
          </div>
          <button
            type="button"
            onClick={p.onVerify}
            disabled={p.keyStatus.state === "testing" || !p.customUrl?.trim()}
            className="text-sm px-4 py-2 rounded-lg border border-border
                       hover:bg-muted/50 transition-colors disabled:opacity-40"
          >
            {p.keyStatus.state === "testing" ? "正在验证…" : "验证配置"}
          </button>
        </div>
      )}
      {isCustom && p.provider !== "openai-compatible" && (
        <input
          type="text"
          value={p.customModel}
          onChange={(e) => p.onCustomModel(e.target.value)}
          placeholder={p.provider === "bedrock"
            ? "us.anthropic.claude-opus-4-5-20251001-v1:0"
            : "model-id"}
          className="w-full mb-6 bg-background border border-border rounded-xl px-4 py-3
                     text-sm font-mono focus:outline-none focus:ring-2 focus:ring-primary/25
                     focus:border-primary/50 placeholder:text-muted-foreground/30"
        />
      )}
      {!isCustom && p.provider !== "openai-compatible" && <div className="mb-6" />}

      {/* Credentials — single API key, Bedrock AWS fields, or nothing for openai-compatible (configured above). */}
      {p.provider === "bedrock" ? (
        <div className="space-y-3">
          <div>
            <label className="text-sm font-medium text-foreground">AWS 凭据</label>
            <p className="text-xs text-muted-foreground/60 mt-1">
              留空密钥时，将使用系统默认的 AWS 凭据链（环境变量、
              <span className="font-mono"> ~/.aws</span> 或 IAM 角色）。
            </p>
          </div>
          <input
            type="text"
            value={p.awsRegion}
            onChange={(e) => p.onAwsRegion(e.target.value)}
            placeholder="us-west-2"
            className="w-full bg-background border border-border rounded-xl px-4 py-2.5
                       text-sm font-mono focus:outline-none focus:ring-2 focus:ring-primary/25
                       focus:border-primary/50"
          />
          <input
            type="text"
            value={p.awsAccessKey}
            onChange={(e) => p.onAwsAccessKey(e.target.value)}
            placeholder="访问密钥 ID（AKIA…，可选）"
            className="w-full bg-background border border-border rounded-xl px-4 py-2.5
                       text-sm font-mono focus:outline-none focus:ring-2 focus:ring-primary/25
                       focus:border-primary/50 placeholder:text-muted-foreground/30"
          />
          <div className="relative">
            <input
              type={showAwsSecret ? "text" : "password"}
              value={p.awsSecret}
              onChange={(e) => p.onAwsSecret(e.target.value)}
            placeholder="私有访问密钥（可选）"
              className="w-full bg-background border border-border rounded-xl px-4 py-2.5
                         text-sm font-mono focus:outline-none focus:ring-2 focus:ring-primary/25
                         focus:border-primary/50 placeholder:text-muted-foreground/30 pr-11"
            />
            <button
              type="button"
              onClick={() => setShowAwsSecret((v) => !v)}
              className="absolute right-3.5 top-1/2 -translate-y-1/2 text-muted-foreground/40 hover:text-muted-foreground"
            >
              {showAwsSecret ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
            </button>
          </div>
          <input
            type="password"
            value={p.awsSessionToken}
            onChange={(e) => p.onAwsSessionToken(e.target.value)}
            placeholder="会话令牌（可选，用于 STS）"
            className="w-full bg-background border border-border rounded-xl px-4 py-2.5
                       text-sm font-mono focus:outline-none focus:ring-2 focus:ring-primary/25
                       focus:border-primary/50 placeholder:text-muted-foreground/30"
          />
          <button
            type="button"
            onClick={p.onVerify}
            disabled={p.keyStatus.state === "testing"}
            className="text-sm px-4 py-2 rounded-lg border border-border
                       hover:bg-muted/50 transition-colors disabled:opacity-40"
          >
            {p.keyStatus.state === "testing" ? "正在验证…" : "验证凭据"}
          </button>
        </div>
      ) : p.provider !== "openai-compatible" ? (
        <div className="space-y-2">
          <label className="text-sm font-medium text-foreground">
            API Key <span className="text-primary">*</span>
          </label>
          <div className="relative">
            <input
              type={showKey ? "text" : "password"}
              value={p.apiKey}
              onChange={(e) => p.onApiKey(e.target.value)}
              onBlur={p.onVerify}
              placeholder={p.provider === "anthropic" ? "sk-ant-api03-…" : p.provider === "google" ? "AIza…" : p.provider === "deepseek" ? "sk-…" : "sk-proj-…"}
              className={`w-full bg-background border rounded-xl px-4 py-3 text-sm font-mono
                focus:outline-none focus:ring-2 focus:ring-primary/25
                placeholder:text-muted-foreground/30 transition-all pr-11
                ${p.keyStatus.state === "ok"   ? "border-emerald-500/50 focus:border-emerald-500/60"
                : p.keyStatus.state === "fail" ? "border-red-400/50 focus:border-red-400/60"
                : "border-border focus:border-primary/50"}`}
            />
            <button
              type="button"
              onClick={() => setShowKey((v) => !v)}
              className="absolute right-3.5 top-1/2 -translate-y-1/2 text-muted-foreground/40
                         hover:text-muted-foreground transition-colors"
            >
              {showKey ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
            </button>
          </div>
        </div>
      ) : null}

      <div className="mt-2 min-h-[1.25rem]">
        {p.keyStatus.state === "testing" && (
          <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
            <Loader2 className="w-3 h-3 animate-spin" /> 正在验证…
          </p>
        )}
        {p.keyStatus.state === "ok" && (
          <p className="flex items-center gap-1.5 text-xs text-emerald-600 dark:text-emerald-400">
            <Check className="w-3 h-3" strokeWidth={3} /> {p.keyStatus.msg}
          </p>
        )}
        {p.keyStatus.state === "fail" && (
          <p className="flex items-center gap-1.5 text-xs text-red-500">
            <X className="w-3 h-3" strokeWidth={3} /> {p.keyStatus.msg}
          </p>
        )}
        {p.keyStatus.state === "idle" && p.provider !== "bedrock" && p.provider !== "openai-compatible" && (
          <p className="text-xs text-muted-foreground/50">
            {p.provider === "anthropic"
              ? "console.anthropic.com/settings/api-keys"
              : p.provider === "google"
              ? "aistudio.google.com/app/apikey"
              : p.provider === "deepseek"
              ? "platform.deepseek.com/api_keys"
              : "platform.openai.com/api-keys"}
          </p>
        )}
      </div>
    </div>
  );
}

// ─── Step indicator ────────────────────────────────────────────────────────────

function StepNode({ index, current }: { index: number; current: number }) {
  const done = index < current;
  const active = index === current;
  const labels = ["给智能体命名", "选择模型"];
  return (
    <div className="flex items-start gap-3 relative">
      {index === 0 && (
        <div className="absolute left-[13px] top-7 w-px h-8 bg-border/60">
          <div className="w-full bg-primary transition-all duration-500"
               style={{ height: done ? "100%" : "0%" }} />
        </div>
      )}
      <div className={`w-7 h-7 rounded-full flex-shrink-0 flex items-center justify-center
        text-xs font-bold transition-all duration-300 border-2
        ${done
          ? "bg-primary border-primary text-primary-foreground"
          : active
          ? "bg-background border-primary text-primary shadow-[0_0_0_4px_hsl(var(--primary)/0.12)]"
          : "bg-background border-border text-muted-foreground/50"}`}>
        {done ? <Check className="w-3.5 h-3.5" strokeWidth={3} /> : <span>{index + 1}</span>}
      </div>
      <span className={`pt-0.5 text-sm leading-tight transition-colors duration-200
        ${active ? "text-foreground font-semibold" : done ? "text-muted-foreground/60" : "text-muted-foreground/40"}`}>
        {labels[index]}
      </span>
    </div>
  );
}

// ─── Wizard shell ──────────────────────────────────────────────────────────────

export function OnboardingWizard({ onComplete, onDismiss }: WizardProps) {
  const { setDisplay } = useDisplayStore();

  const [agentName, setAgentName] = useState("");
  const [provider, setProvider] = useState<Provider>("deepseek");
  const [model, setModel] = useState(defaultModelFor("deepseek"));
  const [customModel, setCustomModel] = useState("");
  const [showModelInput, setShowModelInput] = useState(false);
  const [customUrl, setCustomUrl] = useState("");
  const [customHeaders, setCustomHeaders] = useState<HeaderPair[]>([]);
  const [apiKey, setApiKey] = useState("");
  const [awsRegion, setAwsRegion] = useState("us-west-2");
  const [awsAccessKey, setAwsAccessKey] = useState("");
  const [awsSecret, setAwsSecret] = useState("");
  const [awsSessionToken, setAwsSessionToken] = useState("");
  const [keyStatus, setKeyStatus] = useState<KeyStatus>({ state: "idle" });

  // Reset verification whenever any credential field changes.
  useEffect(() => { setKeyStatus({ state: "idle" }); }, [apiKey, provider, awsAccessKey, awsSecret, awsRegion, awsSessionToken, customModel, customUrl]);

  const [step, setStep] = useState(0);
  const [animKey, setAnimKey] = useState(0);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const displayName = agentName.trim() || "分析智能体";
  const isCustomModel = model === CUSTOM_MODEL_VALUE;
  const effectiveModel =
    provider === "openai-compatible" ? customModel.trim() : isCustomModel ? customModel.trim() : model;

  // Step 2 advance rules:
  //  - OpenAI-compatible: require URL, model, and verification passed.
  //  - Bedrock: allow as long as we have a model and verification didn't fail.
  //  - Others: require an API key that isn't known-bad.
  const canAdvanceStep2 = provider === "openai-compatible"
    ? customUrl.trim().length > 0 && keyStatus.state !== "fail"
    : provider === "bedrock"
    ? !!effectiveModel && keyStatus.state !== "fail"
    : apiKey.trim().length > 0 && keyStatus.state !== "fail";
  const canContinue = step === 0 ? agentName.trim().length > 0 : canAdvanceStep2;

  const navigate = (next: number) => {
    setError(null);
    setStep(next);
    setAnimKey(k => k + 1);
  };

  const serializeHeaders = (headers: HeaderPair[]): string => {
    const filtered = headers
      .filter(h => h.key.trim() && h.value.trim())
      .reduce((acc, h) => {
        acc[h.key.trim()] = h.value.trim();
        return acc;
      }, {} as Record<string, string>);
    return Object.keys(filtered).length > 0 ? JSON.stringify(filtered) : "";
  };

  const runKeyTest = async (): Promise<boolean> => {
    if (provider === "openai-compatible" && !customUrl.trim()) return false;
    if (provider !== "bedrock" && provider !== "openai-compatible" && !apiKey.trim()) return false;
    setKeyStatus({ state: "testing" });
    try {
      const result = await testLlmKey({
        provider,
        api_key: apiKey.trim(),
        model: effectiveModel,
        aws_region: awsRegion.trim(),
        aws_access_key_id: awsAccessKey.trim(),
        aws_secret_access_key: awsSecret.trim(),
        aws_session_token: awsSessionToken.trim(),
        base_url: customUrl.trim(),
        openai_compatible_model: customModel.trim(),
        openai_compatible_headers: serializeHeaders(customHeaders),
      });
      const next: KeyStatus = result.ok
        ? { state: "ok", msg: result.message }
        : { state: "fail", msg: result.message };
      setKeyStatus(next);
      return result.ok;
    } catch {
      setKeyStatus({ state: "fail", msg: "无法连接服务器进行验证" });
      return false;
    }
  };

  const handleContinue = async () => {
    setError(null);
    setSaving(true);
    try {
      if (step === 0) {
        await saveDisplaySettings({ app_name: displayName, logo_url: "" });
        setDisplay(displayName, "");
        navigate(1);
      } else {
        if (isCustomModel && !customModel.trim()) {
          setError("请输入模型 ID，或从列表中选择一个模型。");
          return;
        }
        if (provider === "openai-compatible") {
          if (!customUrl.trim()) {
            setError("请输入大模型服务地址。");
            return;
          }
        }
        if (keyStatus.state !== "ok") {
          const ok = await runKeyTest();
          if (!ok) return;
        }
        await saveLlmSettings({
          provider,
          api_key: apiKey.trim(),
          model: effectiveModel,
          aws_region: awsRegion.trim(),
          aws_access_key_id: awsAccessKey.trim(),
          aws_secret_access_key: awsSecret.trim(),
          aws_session_token: awsSessionToken.trim(),
          base_url: customUrl.trim(),
          openai_compatible_model: customModel.trim(),
          openai_compatible_headers: serializeHeaders(customHeaders),
        });
        onComplete();
      }
    } catch (e) {
      const raw = String(e);
      if (raw.includes("Failed to fetch") || raw.includes("NetworkError") || raw.includes("ERR_CONNECTION")) {
        setError("无法连接服务器，请确认后端正在运行。");
      } else {
        setError(raw.replace(/^(TypeError|Error):\s*/i, ""));
      }
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex bg-background">

      {/* ── Left panel ── */}
      <div className="onboarding-left w-[260px] xl:w-[300px] flex-shrink-0 border-r border-border
                      flex flex-col relative overflow-hidden">

        {/* Step number watermark */}
        <div className="absolute right-0 bottom-0 text-[200px] font-black leading-none
                        select-none pointer-events-none translate-x-8 translate-y-6
                        transition-all duration-500"
             style={{ color: "hsl(var(--primary) / 0.07)" }}>
          {String(step + 1).padStart(2, "0")}
        </div>

        {/* Logo */}
        <div className="px-8 pt-10 pb-8 flex items-center gap-2.5">
          <svg width="26" height="26" viewBox="0 0 64 64" fill="none" aria-hidden>
            <path d="M8 42 A30 30 0 0 1 52 10" stroke="#0078D4" strokeWidth="7" strokeLinecap="round"/>
            <path d="M56 42 A30 30 0 0 0 12 10" stroke="#E8A030" strokeWidth="7" strokeLinecap="round"/>
            <circle cx="24" cy="28" r="3.5" fill="#D44B20"/>
            <circle cx="32" cy="28" r="3.5" fill="#D44B20"/>
            <circle cx="40" cy="28" r="3.5" fill="#D44B20"/>
            <path d="M8 42 L3 54 L17 45" stroke="#0078D4" strokeWidth="5" strokeLinecap="round" strokeLinejoin="round"/>
            <path d="M56 42 L61 54 L47 45" stroke="#E8A030" strokeWidth="5" strokeLinecap="round" strokeLinejoin="round"/>
          </svg>
          <span className="text-sm font-semibold tracking-tight">
            {step > 0 && agentName.trim() ? agentName.trim() : "初始化设置"}
          </span>
        </div>

        {/* Steps */}
        <div className="flex-1 px-8 space-y-5">
          <StepNode index={0} current={step} />
          <StepNode index={1} current={step} />
        </div>

        {/* Skip */}
        <div className="px-8 pb-8">
          <button onClick={onDismiss}
            className="text-xs text-muted-foreground/35 hover:text-muted-foreground/60 transition-colors">
            跳过设置
          </button>
        </div>
      </div>

      {/* ── Right panel ── */}
      <div className="flex-1 flex flex-col overflow-hidden">

        {/* Progress bar */}
        <div className="h-[2px] bg-border/30 flex-shrink-0">
          <div className="h-full bg-primary transition-all duration-600 ease-out"
               style={{ width: step === 0 ? "0%" : "100%" }} />
        </div>

        {/* Content — full height, padding handles centering */}
        <div key={animKey}
             className="flex-1 overflow-y-auto px-16 xl:px-24 py-16 ob-enter-fwd">
          {step === 0 && <Step1Name value={agentName} onChange={setAgentName} onSubmit={handleContinue} />}
          {step === 1 && (
            <Step2Model
              provider={provider} onProvider={setProvider}
              model={model}       onModel={setModel}
              customModel={customModel} onCustomModel={setCustomModel}
              showModelInput={showModelInput} onShowModelInput={setShowModelInput}
              customUrl={customUrl} onCustomUrl={setCustomUrl}
              customHeaders={customHeaders} onCustomHeaders={setCustomHeaders}
              apiKey={apiKey}     onApiKey={setApiKey}
              awsRegion={awsRegion} onAwsRegion={setAwsRegion}
              awsAccessKey={awsAccessKey} onAwsAccessKey={setAwsAccessKey}
              awsSecret={awsSecret} onAwsSecret={setAwsSecret}
              awsSessionToken={awsSessionToken} onAwsSessionToken={setAwsSessionToken}
              keyStatus={keyStatus} onVerify={runKeyTest}
            />
          )}
          {error && (
            <p className="mt-6 text-sm text-red-500 bg-red-500/8 border border-red-500/20
                          rounded-xl px-4 py-3 max-w-md">
              {error}
            </p>
          )}
        </div>

        {/* Footer */}
        <div className="flex-shrink-0 border-t border-border/40 px-16 xl:px-24 py-5
                        flex items-center justify-between">
          <div>
            {step > 0 && (
              <button type="button" onClick={() => navigate(0)} disabled={saving}
                className="text-sm px-4 py-2 rounded-lg border border-border
                           hover:bg-muted/50 transition-colors disabled:opacity-40">
                返回
              </button>
            )}
          </div>
          <div className="flex items-center gap-4">
            {step === 1 && (
              <p className="text-xs text-muted-foreground/50 max-w-[240px] text-right leading-relaxed hidden xl:block">
                下一步将连接并配置<br />数据源。
              </p>
            )}
            <button
              type="button"
              onClick={handleContinue}
              disabled={saving || !canContinue}
              className="flex items-center gap-2 text-sm px-7 py-2.5 rounded-xl font-medium
                         bg-primary text-primary-foreground hover:bg-primary/90
                         transition-colors disabled:opacity-40"
            >
              {saving && <Loader2 className="w-4 h-4 animate-spin" />}
              {step === 0 ? "继续" : "前往连接设置 →"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
