import { useEffect, useRef, useState, useCallback } from "react";
import {
  X,
  Database,
  CheckCircle2,
  AlertCircle,
  Clock,
  ChevronDown,
  ChevronRight,
  Eye,
  EyeOff,
  Loader2,
  Save,
  FlaskConical,
  Link2,
  BarChart3,
  Settings2,
  FileText,
  Monitor,
  Cpu,
  RotateCcw,
  Wrench,
  LogIn,
  LogOut,
  KeyRound,
  Lock,
  Trash2,
  Plus,
  Layers,
  BookOpen,
  Pencil,
  Info,
  TrendingUp,
} from "lucide-react";
import {
  listConnections,
  testConnection,
  saveConnection,
  splitConnectionValues,
  patchConnectionLabel,
  updateConnectionTools,
  createConnection,
  deleteConnection,
  getPrompt,
  savePrompt,
  resetPrompt,
  getDisplaySettings,
  saveDisplaySettings,
  type Connection,
  type ConnectionField,
  type TestConnectionResult,
  type ToolToggle,
} from "@/api/settings";
import {
  browserSso,
  parseSnowflakeAccount,
  initiateOAuthFlow,
  disconnectOAuth,
  saveOAuthAppConfig,
  removeOAuthApp,
  saveSnowflakePat,
} from "@/api/oauth";
import { SnowflakeAuthSection } from "./SnowflakeAuthSection";
import { ThemeSwitcher } from "@/components/Brand/ThemeSwitcher";
import { useDisplayStore } from "@/store/display";
import { useConversationsStore } from "@/store/conversations";
import { useConnectionSettingsStore } from "@/store/connectionSettings";
import { listEngines } from "@/api/conversations";
import { AddConnectionFlow } from "./connections/AddConnectionFlow";
import type { NewConnectionPayload, ConnectionPlugin } from "./connections/types";
import { ModelSection } from "./ModelSection";
import { AboutSection } from "./AboutSection";

type Section = "connections" | "model" | "prompt" | "display" | "about";

interface Props {
  onClose: () => void;
  /** When true the About nav item shows an update-available badge. */
  updateAvailable?: boolean;
}

// --- Status badge ---

function StatusBadge({ status }: { status: Connection["status"] }) {
  if (status === "connected")
    return (
      <span className="flex items-center gap-1.5 text-xs font-medium text-emerald-600">
        <span className="relative flex h-2 w-2">
          <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
          <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500" />
        </span>
        已连接
      </span>
    );
  if (status === "error")
    return (
      <span className="flex items-center gap-1.5 text-xs font-medium text-red-500">
        <AlertCircle className="w-3 h-3" />
        错误
      </span>
    );
  return (
    <span className="flex items-center gap-1.5 text-xs font-medium text-amber-500">
      <Clock className="w-3 h-3" />
      未配置
    </span>
  );
}

// --- Field row ---

function FieldRow({
  field,
  value,
  onChange,
}: {
  field: ConnectionField;
  value: string;
  onChange: (v: string) => void;
}) {
  const [revealed, setRevealed] = useState(false);
  const isMasked = field.sensitive && value.includes("•");

  return (
    <div className="grid grid-cols-[140px_1fr] items-center gap-3">
      <label className="text-xs text-muted-foreground text-right leading-tight">
        {field.label}
      </label>
      <div className="relative">
        <input
          type={field.sensitive && !revealed ? "password" : "text"}
          value={isMasked ? "" : value}
          placeholder={isMasked ? "未修改，输入新值可更新" : field.placeholder}
          onChange={(e) => onChange(e.target.value)}
          className="w-full text-xs bg-background border border-border rounded px-2.5 py-1.5 pr-8
                     focus:outline-none focus:ring-1 focus:ring-primary/50
                     placeholder:text-muted-foreground/40 font-mono"
        />
        {field.sensitive && (
          <button
            type="button"
            onClick={() => setRevealed((v) => !v)}
            className="absolute right-2 top-1/2 -translate-y-1/2 text-muted-foreground/50 hover:text-muted-foreground"
          >
            {revealed ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
          </button>
        )}
      </div>
    </div>
  );
}

// --- Tool toggle row ---

function ToolToggleRow({
  tool,
  enabled,
  onToggle,
  saving,
}: {
  tool: ToolToggle;
  enabled: boolean;
  onToggle: () => void;
  saving: boolean;
}) {
  return (
    <div className="flex items-center justify-between py-1">
      <span
        className="text-xs text-muted-foreground font-mono"
        title={tool.description || undefined}
      >
        {tool.label}
      </span>
      <button
        onClick={onToggle}
        disabled={saving}
        className={`relative inline-flex h-4 w-8 flex-shrink-0 rounded-full transition-colors duration-200 focus:outline-none disabled:opacity-50 ${
          enabled ? "bg-primary" : "bg-muted-foreground/30"
        }`}
        role="switch"
        aria-checked={enabled}
      >
        <span
          className={`inline-block h-3 w-3 rounded-full bg-white shadow transform transition-transform duration-200 mt-0.5 ${
            enabled ? "translate-x-4" : "translate-x-0.5"
          }`}
        />
      </button>
    </div>
  );
}

const OAUTH_SUPPORTED = new Set(["snowflake"]);

// --- Connection card ---

const TYPE_ICONS: Record<string, React.ReactNode> = {
  snowflake: <Database className="w-4 h-4" />,
  chart: <BarChart3 className="w-4 h-4" />,
  planning: <TrendingUp className="w-4 h-4" />,
};

function ConnectionCard({
  connection,
  disabledTools,
  disabledConnections,
  onToolToggle,
  onGlobalToggle,
  toolSaving,
  onOAuthChange,
  onDelete,
}: {
  connection: Connection;
  disabledTools: Set<string>;
  disabledConnections: Set<string>;
  onToolToggle: (name: string, currentlyEnabled: boolean) => void;
  onGlobalToggle: (enable: boolean, connection: Connection) => void;
  toolSaving: boolean;
  onOAuthChange: () => void;
  onDelete?: (name: string) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const [values, setValues] = useState<Record<string, string>>(
    Object.fromEntries(connection.fields.map((f) => [f.key, f.value]))
  );
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<{ success: boolean; message?: string; error?: string } | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveResult, setSaveResult] = useState<string | null>(null);
  const [editingLabel, setEditingLabel] = useState(false);
  const [labelDraft, setLabelDraft] = useState(connection.label);

  const handleLabelSave = async () => {
    setEditingLabel(false);
    if (!labelDraft.trim() || labelDraft === connection.label) return;
    await patchConnectionLabel(connection.name, labelDraft.trim());
    onOAuthChange();
  };

  const handleTest = async () => {
    setTesting(true);
    setTestResult(null);
    try {
      setTestResult(await testConnection(connection.name));
    } catch (e) {
      setTestResult({ success: false, error: String(e) });
    } finally {
      setTesting(false);
    }
  };

  const handleSave = async () => {
    setSaving(true);
    setSaveResult(null);
    try {
      const body = splitConnectionValues(connection.fields, values);
      const result = await saveConnection(connection.name, body);
      setSaveResult(result.message);
    } catch (e) {
      setSaveResult("保存失败：" + String(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      className={`border rounded-lg overflow-hidden transition-all duration-200 ${
        expanded ? "border-border" : "border-border/60 hover:border-border"
      }`}
    >
      <div className="flex items-center">
        <button
          onClick={() => setExpanded((v) => !v)}
          className="flex-1 flex items-center gap-3 px-4 py-3 bg-muted/20 hover:bg-muted/40 transition-colors text-left"
        >
          <div
            className={`w-1 h-8 rounded-full flex-shrink-0 ${
              connection.status === "connected"
                ? "bg-emerald-500"
                : connection.status === "error"
                ? "bg-red-500"
                : "bg-amber-400"
            }`}
          />
          <span className="text-muted-foreground flex-shrink-0">
            {TYPE_ICONS[connection.type] ?? <Database className="w-4 h-4" />}
          </span>
          <div
            className="flex-1 min-w-0"
            onClick={(e) => {
              if (connection.source === "ui") e.stopPropagation();
            }}
          >
            {editingLabel && connection.source === "ui" ? (
              <input
                autoFocus
                value={labelDraft}
                onChange={(e) => setLabelDraft(e.target.value)}
                onBlur={handleLabelSave}
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleLabelSave();
                  if (e.key === "Escape") setEditingLabel(false);
                }}
                className="text-sm font-medium bg-background border border-primary/50 rounded px-1.5 py-0.5 w-full outline-none focus:ring-1 focus:ring-primary/50"
              />
            ) : (
              <p
                className={`text-sm font-medium truncate ${connection.source === "ui" ? "cursor-text hover:text-primary transition-colors" : ""}`}
                title={connection.source === "ui" ? "点击重命名" : undefined}
                onClick={() => {
                  if (connection.source === "ui") {
                    setLabelDraft(connection.label);
                    setEditingLabel(true);
                  }
                }}
              >
                {connection.label}
              </p>
            )}
            <p className="text-xs text-muted-foreground capitalize">{connection.type}</p>
          </div>
          <StatusBadge status={connection.status} />
          <span className="text-muted-foreground/50 ml-1">
            {expanded ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
          </span>
        </button>
        {/* Enable / disable toggle */}
        <button
          onClick={(e) => { e.stopPropagation(); onGlobalToggle(disabledConnections.has(connection.name), connection); }}
          disabled={toolSaving}
          title={disabledConnections.has(connection.name) ? "启用数据源" : "停用数据源"}
          className={`mx-1 relative inline-flex h-5 w-9 flex-shrink-0 rounded-full transition-colors duration-200 focus:outline-none disabled:opacity-50 ${
            !disabledConnections.has(connection.name) ? "bg-primary" : "bg-muted-foreground/30"
          }`}
          role="switch"
          aria-checked={!disabledConnections.has(connection.name)}
        >
          <span className={`inline-block h-4 w-4 rounded-full bg-white shadow transform transition-transform duration-200 mt-0.5 ${
            !disabledConnections.has(connection.name) ? "translate-x-4" : "translate-x-0.5"
          }`} />
        </button>
        {/* Source indicator / delete */}
        {(connection.source ?? "yaml") === "yaml" ? (
          <span className="px-3 text-muted-foreground/30" title="由 config.yaml 定义">
            <Lock className="w-3 h-3" />
          </span>
        ) : (
          <button
            onClick={() => onDelete?.(connection.name)}
            className="px-3 text-muted-foreground/40 hover:text-red-500 transition-colors"
            title="删除连接"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        )}
      </div>

      {expanded && (
        <div className="px-4 py-4 border-t border-border/60 space-y-3 bg-background">
          {/* Connection fields */}
          {connection.fields.length > 0 && (
            <div className="space-y-2.5">
              {connection.fields.map((field) => (
                <FieldRow
                  key={field.key}
                  field={field}
                  value={values[field.key] ?? ""}
                  onChange={(v) => setValues((prev) => ({ ...prev, [field.key]: v }))}
                />
              ))}
            </div>
          )}

          {testResult && (
            <div
              className={`flex items-start gap-2 text-xs px-3 py-2 rounded border ${
                testResult.success
                  ? "bg-emerald-50 border-emerald-200 text-emerald-700"
                  : "bg-red-50 border-red-200 text-red-700"
              }`}
            >
              {testResult.success ? (
                <CheckCircle2 className="w-3.5 h-3.5 mt-0.5 flex-shrink-0" />
              ) : (
                <AlertCircle className="w-3.5 h-3.5 mt-0.5 flex-shrink-0" />
              )}
              <span>{testResult.success ? testResult.message : testResult.error}</span>
            </div>
          )}

          {saveResult && <p className="text-xs text-muted-foreground px-1">{saveResult}</p>}

          {connection.fields.length > 0 && (
            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                onClick={handleTest}
                disabled={testing}
                className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded border border-border
                           hover:bg-muted/50 transition-colors disabled:opacity-50"
              >
                {testing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FlaskConical className="w-3.5 h-3.5" />}
                测试
              </button>
              <button
                onClick={handleSave}
                disabled={saving}
                className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded
                           bg-primary text-primary-foreground hover:bg-primary/90
                           transition-colors disabled:opacity-50"
              >
                {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
                保存
              </button>
            </div>
          )}

          {/* Tool toggles */}
          {(connection.tools ?? []).length > 0 && (
            <div className={`${connection.fields.length > 0 ? "border-t border-border/40 pt-3" : ""}`}>
              <div className="flex items-center gap-1.5 mb-2">
                <Wrench className="w-3 h-3 text-muted-foreground" />
                <p className="text-xs font-medium text-muted-foreground">可用工具</p>
              </div>
              <div className="space-y-0.5">
                {(connection.tools ?? []).map((tool) => (
                  <ToolToggleRow
                    key={tool.name}
                    tool={tool}
                    enabled={!disabledTools.has(tool.name)}
                    onToggle={() => onToolToggle(tool.name, !disabledTools.has(tool.name))}
                    saving={toolSaving}
                  />
                ))}
              </div>
            </div>
          )}

          {/* Auth section — replaces ad-hoc SSO panel for engine connections */}
          {OAUTH_SUPPORTED.has(connection.type) && (
            <div className="border-t border-border/40 pt-3 mt-1">
              <SnowflakeAuthSection
                connectedAuth={
                  connection.oauth?.connected
                    ? { method: "sso" as const, username: connection.oauth.username }
                    : connection.auth_method
                    ? {
                        method: connection.auth_method as "password" | "privatekey" | "sso" | "pat" | "oauth",
                        username: connection.fields.find((f) => f.key === "user")?.value ?? "",
                      }
                    : null
                }
                onConnect={async (method, fields) => {
                  if (method === "sso") {
                    await browserSso(connection.name, undefined, fields.username);
                  } else if (method === "password") {
                    await saveConnection(connection.name, {
                      config: { user: fields.username },
                      secrets: { password: fields.password },
                    });
                  } else if (method === "privatekey") {
                    await saveConnection(connection.name, {
                      config: { user: fields.username },
                      secrets: { private_key: fields.private_key },
                    });
                  } else if (method === "oauth") {
                    await saveOAuthAppConfig(connection.name, {
                      client_id: fields.client_id,
                      client_secret: fields.client_secret,
                      redirect_uri: fields.redirect_uri,
                    });
                    initiateOAuthFlow(
                      connection.name,
                      () => {},
                      (err) => { throw new Error(err); },
                    );
                  } else if (method === "pat") {
                    // PAT: store via the SSO credential endpoint with auth_type=pat
                    await saveSnowflakePat(connection.name, fields.token, fields.username);
                  }
                  onOAuthChange();
                }}
                onDisconnect={async () => {
                  await disconnectOAuth(connection.name);
                  onOAuthChange();
                }}
              />
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// --- Connections section ---

function ConnectionsSection() {
  const [connections, setConnections] = useState<Connection[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [discovering, setDiscovering] = useState<Set<string>>(new Set());

  const {
    disabledTools: disabledToolsArr,
    disabledConnections: disabledConnectionsArr,
    saving: toolSaving,
    isToolDisabled,
    isConnectionDisabled,
    initialize,
    toggleTool,
    toggleConnection,
  } = useConnectionSettingsStore();

  // Expose as Sets for the card components that still consume them that way
  const disabledTools = new Set(disabledToolsArr);
  const disabledConnections = new Set(disabledConnectionsArr);

  useEffect(() => {
    listConnections()
      .then((conns) => {
        setConnections(conns);
        initialize(conns);
      })
      .catch((e) => setError(String(e)))
      .finally(() => setLoading(false));
  }, [initialize]);

  const refreshConnections = useCallback(() => {
    listConnections().then((conns) => { setConnections(conns); initialize(conns); }).catch(() => {});
  }, [initialize]);

  const handleToolToggle = useCallback(
    async (toolName: string, currentlyEnabled: boolean, connection?: Connection) => {
      await toggleTool(toolName, currentlyEnabled);
    },
    [toggleTool, refreshConnections]
  );

  const handleGlobalContextToggle = useCallback(
    (enable: boolean, connection: Connection) => toggleConnection(connection.name, enable),
    [toggleConnection]
  );

  const { setEngines } = useConversationsStore();

  const handleConnectionDone = useCallback(
    async (payload: NewConnectionPayload, plugin: ConnectionPlugin) => {
      await createConnection({
        name: payload.name,
        type: plugin.id,
        label: payload.label,
        config: payload.config,
        category: plugin.category,
        mcp_config: payload.mcpConfig,
      });
      if (plugin.category === "engine") {
        listEngines().then(setEngines).catch(() => {});
      }
      await payload.postCreate?.(payload.name);
      refreshConnections();

      // MCP: show discovering state and poll until tools land (max 20s)
      if (payload.mcpConfig) {
        const connName = payload.name.trim().toLowerCase().replace(/ /g, "-");
        setDiscovering((prev) => new Set(prev).add(connName));
        const start = Date.now();
        const poll = setInterval(async () => {
          try {
            const conns = await listConnections();
            setConnections(conns);
            const target = conns.find((c) => c.name === connName);
            if ((target?.tools ?? []).length > 0 || Date.now() - start > 20_000) {
              clearInterval(poll);
              setDiscovering((prev) => { const s = new Set(prev); s.delete(connName); return s; });
            }
          } catch { clearInterval(poll); }
        }, 1500);
      }
    },
    [setEngines, refreshConnections]
  );

  const handleDelete = async (name: string) => {
    try { await deleteConnection(name); refreshConnections(); }
    catch (e) { setError(String(e)); }
  };

  if (loading)
    return (
      <div className="flex items-center justify-center py-16 text-muted-foreground">
        <Loader2 className="w-5 h-5 animate-spin" />
      </div>
    );

  if (error)
    return (
      <div className="flex items-center gap-2 text-sm text-red-500 py-8">
        <AlertCircle className="w-4 h-4" />
        {error}
      </div>
    );

  const engineConns = connections.filter(
    (c) => c.type !== "chart" && c.type !== "planning"
  );
  const toolConns = connections.filter(
    (c) => c.type === "chart" || c.type === "planning"
  );

  return (
    <div className="space-y-6">
      {/* Data Sources section */}
      <div className="space-y-2">
        <div className="flex items-center justify-between mb-1">
          <div className="flex items-center gap-2">
            <Database className="w-3.5 h-3.5 text-muted-foreground" />
            <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">数据源</p>
          </div>
        </div>
        {engineConns.map((conn) => (
          <ConnectionCard
            key={conn.name}
            connection={conn}
            disabledTools={disabledTools}
            disabledConnections={disabledConnections}
            onToolToggle={handleToolToggle}
            onGlobalToggle={handleGlobalContextToggle}
            toolSaving={toolSaving}
            onOAuthChange={refreshConnections}
            onDelete={handleDelete}
          />
        ))}
        <AddConnectionFlow
          category="engine"
          onDone={handleConnectionDone}
          buttonLabel="添加数据源"
        />
      </div>

      {toolConns.length > 0 && (
        <div className="space-y-2">
          <div className="flex items-center gap-2 mb-1">
            <Wrench className="w-3.5 h-3.5 text-muted-foreground" />
            <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
              分析工具
            </p>
          </div>
          {toolConns.map((conn) => (
            <ConnectionCard
              key={conn.name}
              connection={conn}
              disabledTools={disabledTools}
              disabledConnections={disabledConnections}
              onToolToggle={handleToolToggle}
              onGlobalToggle={handleGlobalContextToggle}
              toolSaving={toolSaving}
              onOAuthChange={refreshConnections}
              onDelete={handleDelete}
            />
          ))}
        </div>
      )}
    </div>
  );
}

// --- Prompt section ---

function PromptSection() {
  const [content, setContent] = useState("");
  const [isCustom, setIsCustom] = useState(false);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [status, setStatus] = useState<string | null>(null);

  useEffect(() => {
    getPrompt()
      .then((d) => {
        setContent(d.content);
        setIsCustom(d.is_custom);
      })
      .finally(() => setLoading(false));
  }, []);

  const handleSave = async () => {
    setSaving(true);
    setStatus(null);
    try {
      await savePrompt(content);
      setIsCustom(true);
      setStatus("提示词已保存。");
    } catch {
      setStatus("保存失败。");
    } finally {
      setSaving(false);
    }
  };

  const handleReset = async () => {
    setResetting(true);
    setStatus(null);
    try {
      await resetPrompt();
      const d = await getPrompt();
      setContent(d.content);
      setIsCustom(false);
      setStatus("已恢复默认值。");
    } catch {
      setStatus("恢复默认失败。");
    } finally {
      setResetting(false);
    }
  };

  if (loading)
    return (
      <div className="flex items-center justify-center py-16 text-muted-foreground">
        <Loader2 className="w-5 h-5 animate-spin" />
      </div>
    );

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <p className="text-sm text-muted-foreground">
            自定义每次对话发送给 AI 的系统提示词。
          </p>
          <p className="text-xs text-muted-foreground/70 mt-1">
            使用 <code className="bg-muted px-1 py-0.5 rounded text-xs font-mono">{"{engine_name}"}</code>
            作为所选查询引擎的占位符。
          </p>
        </div>
        {isCustom && (
          <span className="text-xs px-2 py-0.5 rounded-full bg-primary/10 text-primary border border-primary/20 flex-shrink-0 ml-3">
            已自定义
          </span>
        )}
      </div>

      <textarea
        value={content}
        onChange={(e) => setContent(e.target.value)}
        rows={20}
        className="w-full text-xs font-mono bg-muted/30 border border-border rounded-lg px-3 py-3
                   focus:outline-none focus:ring-1 focus:ring-primary/50 resize-y leading-relaxed"
        spellCheck={false}
      />

      {status && <p className="text-xs text-muted-foreground">{status}</p>}

      <div className="flex items-center gap-2 justify-end">
        {isCustom && (
          <button
            onClick={handleReset}
            disabled={resetting}
            className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded border border-border
                       hover:bg-muted/50 transition-colors disabled:opacity-50"
          >
            {resetting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RotateCcw className="w-3.5 h-3.5" />}
            恢复默认
          </button>
        )}
        <button
          onClick={handleSave}
          disabled={saving}
          className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded
                     bg-primary text-primary-foreground hover:bg-primary/90
                     transition-colors disabled:opacity-50"
        >
          {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
          保存提示词
        </button>
      </div>
    </div>
  );
}

// --- Display section ---

function DisplaySection() {
  const { appName: storeAppName, logoUrl: storeLogoUrl, setDisplay } = useDisplayStore();
  const [appName, setAppName] = useState(storeAppName);
  const [logoUrl, setLogoUrl] = useState(storeLogoUrl);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState<string | null>(null);

  useEffect(() => {
    getDisplaySettings()
      .then((d) => {
        setAppName(d.app_name);
        setLogoUrl(d.logo_url);
      })
      .finally(() => setLoading(false));
  }, []);

  const handleSave = async () => {
    setSaving(true);
    setStatus(null);
    setDisplay(appName, logoUrl);
    try {
      await saveDisplaySettings({ app_name: appName, logo_url: logoUrl });
      setStatus("显示设置已保存。");
    } catch {
      setStatus("保存失败。");
    } finally {
      setSaving(false);
    }
  };

  if (loading)
    return (
      <div className="flex items-center justify-center py-16 text-muted-foreground">
        <Loader2 className="w-5 h-5 animate-spin" />
      </div>
    );

  return (
    <div className="space-y-6 max-w-sm">
      <p className="text-sm text-muted-foreground">
        自定义用户看到的应用名称和徽标。
      </p>

      <div className="space-y-4">
        <div className="space-y-1.5">
          <label className="text-xs font-medium text-foreground">应用名称</label>
          <input
            type="text"
            value={appName}
            onChange={(e) => setAppName(e.target.value)}
            placeholder="数据分析智能体"
            className="w-full text-sm bg-background border border-border rounded px-3 py-2
                       focus:outline-none focus:ring-1 focus:ring-primary/50"
          />
        </div>

        <div className="space-y-1.5">
          <label className="text-xs font-medium text-foreground">徽标地址</label>
          <input
            type="url"
            value={logoUrl}
            onChange={(e) => setLogoUrl(e.target.value)}
            placeholder="https://example.com/logo.png"
            className="w-full text-sm bg-background border border-border rounded px-3 py-2
                       focus:outline-none focus:ring-1 focus:ring-primary/50 font-mono text-xs"
          />
          <p className="text-xs text-muted-foreground/70">
            留空则使用默认徽标。支持 PNG、SVG 或任意图片 URL。
          </p>
        </div>

        {/* Preview */}
        {(appName || logoUrl) && (
          <div className="border border-border rounded-lg p-3 bg-muted/20">
            <p className="text-xs text-muted-foreground mb-2">预览</p>
            <div className="flex items-center gap-2">
              {logoUrl ? (
                <img
                  src={logoUrl}
                  alt="徽标预览"
                  className="w-6 h-6 object-contain"
                  onError={(e) => ((e.target as HTMLImageElement).style.display = "none")}
                />
              ) : (
                <svg width="22" height="22" viewBox="0 0 64 64" fill="none" aria-hidden>
                  <path d="M8 42 A30 30 0 0 1 52 10" stroke="#0078D4" strokeWidth="7" strokeLinecap="round"/>
                  <path d="M56 42 A30 30 0 0 0 12 10" stroke="#E8A030" strokeWidth="7" strokeLinecap="round"/>
                  <circle cx="24" cy="28" r="3.5" fill="#D44B20"/>
                  <circle cx="32" cy="28" r="3.5" fill="#D44B20"/>
                  <circle cx="40" cy="28" r="3.5" fill="#D44B20"/>
                  <path d="M8 42 L3 54 L17 45" stroke="#0078D4" strokeWidth="5" strokeLinecap="round" strokeLinejoin="round"/>
                  <path d="M56 42 L61 54 L47 45" stroke="#E8A030" strokeWidth="5" strokeLinecap="round" strokeLinejoin="round"/>
                </svg>
              )}
              <span className="text-base font-semibold tracking-tight" style={{ letterSpacing: "-0.02em" }}>
                {appName || "数据分析智能体"}
              </span>
            </div>
          </div>
        )}
      </div>

      {status && <p className="text-xs text-muted-foreground">{status}</p>}

      <button
        onClick={handleSave}
        disabled={saving}
        className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded
                   bg-primary text-primary-foreground hover:bg-primary/90
                   transition-colors disabled:opacity-50"
      >
        {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
        保存显示设置
      </button>
    </div>
  );
}

// --- Nav item ---

function NavItem({
  label,
  icon,
  active,
  onClick,
  badge,
}: {
  label: string;
  icon: React.ReactNode;
  active: boolean;
  onClick: () => void;
  badge?: boolean;
}) {
  return (
    <button
      onClick={onClick}
      className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-md text-left text-sm transition-colors ${
        active
          ? "bg-primary/10 text-primary font-medium"
          : "text-muted-foreground hover:bg-muted/60 hover:text-foreground"
      }`}
    >
      <span className="flex-shrink-0 relative">
        {icon}
        {badge && (
          <span className="absolute -top-1 -right-1 flex h-2.5 w-2.5">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-amber-400 opacity-75" />
            <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-amber-500" />
          </span>
        )}
      </span>
      {label}
    </button>
  );
}

// --- Section headers ---

const SECTION_LABELS: Record<Section, string> = {
  connections: "连接",
  model: "模型",
  prompt: "提示词",
  display: "显示设置",
  about: "关于",
};

const SECTION_DESCRIPTIONS: Record<Section, string> = {
  connections: "管理数据源连接，控制可用的查询工具。",
  model: "选择 AI 服务商、模型并配置 API 密钥。",
  prompt: "查看并自定义 AI 助手使用的系统提示词。",
  display: "自定义应用名称和徽标。",
  about: "查看当前版本、发布说明和更新状态。",
};

// --- Main modal ---

export function SettingsModal({ onClose, updateAvailable }: Props) {
  const [section, setSection] = useState<Section>(updateAvailable ? "about" : "connections");

  return (
    <div className="fixed inset-0 z-50 bg-background flex flex-col">
      {/* Header */}
      <div className="flex items-center justify-between px-5 py-3 border-b border-border flex-shrink-0">
        <div className="flex items-center gap-2">
          <Settings2 className="w-4 h-4 text-muted-foreground" />
          <h1 className="text-sm font-semibold">设置</h1>
        </div>
        <button
          onClick={onClose}
          className="p-1.5 rounded-md text-muted-foreground hover:bg-muted/60 hover:text-foreground transition-colors"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Body */}
      <div className="flex flex-1 overflow-hidden">
        {/* Left nav */}
        <nav className="w-52 flex-shrink-0 border-r border-border flex flex-col">
          <div className="p-3 space-y-0.5 flex-1">
            <NavItem
              label="关于"
              icon={<Info className="w-4 h-4" />}
              active={section === "about"}
              onClick={() => setSection("about")}
              badge={updateAvailable}
            />
            <NavItem
              label="连接"
              icon={<Link2 className="w-4 h-4" />}
              active={section === "connections"}
              onClick={() => setSection("connections")}
            />
            <NavItem
              label="模型"
              icon={<Cpu className="w-4 h-4" />}
              active={section === "model"}
              onClick={() => setSection("model")}
            />
            <NavItem
              label="提示词"
              icon={<FileText className="w-4 h-4" />}
              active={section === "prompt"}
              onClick={() => setSection("prompt")}
            />
            <NavItem
              label="显示设置"
              icon={<Monitor className="w-4 h-4" />}
              active={section === "display"}
              onClick={() => setSection("display")}
            />
          </div>
          <div className="px-3 py-3 border-t border-border flex items-center justify-between">
            <ThemeSwitcher />
          </div>
        </nav>

        {/* Content */}
        <div className="flex-1 overflow-y-auto p-6 max-w-3xl w-full mx-auto">
          {/* Section header */}
          <div className="mb-6">
            <h2 className="text-base font-semibold">{SECTION_LABELS[section]}</h2>
            <p className="text-xs text-muted-foreground mt-1">{SECTION_DESCRIPTIONS[section]}</p>
          </div>

          {/* Keep ModelSection always mounted so its state survives tab switches */}
          <div className={section !== "connections" ? "hidden" : ""}><ConnectionsSection /></div>
          <div className={section !== "model"       ? "hidden" : ""}><ModelSection /></div>
          <div className={section !== "prompt"      ? "hidden" : ""}><PromptSection /></div>
          <div className={section !== "display"     ? "hidden" : ""}><DisplaySection /></div>
          {section === "about" && <AboutSection />}
        </div>
      </div>
    </div>
  );
}
