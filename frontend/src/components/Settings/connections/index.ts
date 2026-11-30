export type { ConnectionPlugin, ConnectionCategory, ConnectionTransport, NewConnectionPayload, FieldDef } from "./types";
export { AddConnectionFlow } from "./AddConnectionFlow";

import { snowflakePlugin } from "./plugins/snowflake";
import { snowflakeMcpPlugin } from "./plugins/snowflake-mcp";
import { bigqueryPlugin } from "./plugins/bigquery";
import { hivePlugin } from "./plugins/hive";
import { mysqlPlugin } from "./plugins/mysql";
import { postgresqlPlugin } from "./plugins/postgresql";
import { sqlitePlugin } from "./plugins/sqlite";
import { duckdbPlugin } from "./plugins/duckdb";
import { customMcpEnginePlugin } from "./plugins/custom-mcp";
import type { ConnectionPlugin } from "./types";

// Order determines display order within each category group.
// Native connectors first, MCP variants follow, custom MCP wildcard always last.
export const CONNECTION_PLUGINS: ConnectionPlugin[] = [
  // Engines
  snowflakePlugin,
  snowflakeMcpPlugin,
  bigqueryPlugin,
  hivePlugin,
  mysqlPlugin,
  postgresqlPlugin,
  sqlitePlugin,
  duckdbPlugin,
  customMcpEnginePlugin,

];