import { SimpleFormShell } from "../SimpleFormShell";
import type { ConnectionPlugin, NewConnectionPayload } from "../types";

const FIELDS = [
  { key: "database", label: "数据库文件路径", type: "mono" as const,
    placeholder: "/absolute/path/to/database.duckdb", required: true },
];

export const duckdbPlugin: ConnectionPlugin = {
  id: "duckdb",
  serviceId: "duckdb",
  label: "DuckDB",
  category: "engine",
  transport: "native",
  description: "连接本地 DuckDB 数据库文件",
  Form: ({ onDone, onCancel }) => (
    <SimpleFormShell
      fields={FIELDS}
      onCancel={onCancel}
      onDone={(payload: NewConnectionPayload) =>
        onDone({ ...payload, config: { dialect: "duckdb", ...payload.config } })
      }
    />
  ),
};
