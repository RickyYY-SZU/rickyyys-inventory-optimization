import { SimpleFormShell } from "../SimpleFormShell";
import type { ConnectionPlugin, NewConnectionPayload } from "../types";

const FIELDS = [
  { key: "host",     label: "主机",     placeholder: "localhost",  required: true },
  { key: "port",     label: "端口",     placeholder: "5432" },
  { key: "database", label: "数据库", placeholder: "my_database", required: true },
  { key: "user",     label: "用户名", placeholder: "db_user" },
  { key: "password", label: "密码", type: "password" as const, placeholder: "••••••••" },
];

export const postgresqlPlugin: ConnectionPlugin = {
  id: "postgresql",
  serviceId: "postgresql",
  label: "PostgreSQL",
  category: "engine",
  transport: "native",
  description: "连接 PostgreSQL 数据库",
  Form: ({ onDone, onCancel }) => (
    <SimpleFormShell
      fields={FIELDS}
      onCancel={onCancel}
      onDone={(payload: NewConnectionPayload) =>
        onDone({ ...payload, config: { dialect: "postgresql+psycopg2", ...payload.config } })
      }
    />
  ),
};
