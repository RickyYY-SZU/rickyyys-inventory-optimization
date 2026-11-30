import { createSimplePlugin } from "../helpers";

export const hivePlugin = createSimplePlugin({
  id: "hive",
  serviceId: "hive",
  label: "Hive / Kyuubi / Spark",
  category: "engine",
  description: "连接 HiveServer2、Apache Kyuubi 或 Spark Thrift Server",
  fields: [
    { key: "host",     label: "主机",     type: "mono", placeholder: "kyuubi-host 或 localhost", required: true },
    { key: "port",     label: "端口",     type: "mono", placeholder: "10000" },
    { key: "database", label: "数据库", type: "mono", placeholder: "default" },
    { key: "auth",     label: "认证方式",     type: "mono", placeholder: "NONE（或 NOSASL、LDAP、KERBEROS）" },
    { key: "user",                label: "用户名",             type: "mono",     placeholder: "analytics_user" },
    { key: "password",            label: "密码",             type: "password", placeholder: "仅 LDAP/PLAIN" },
    { key: "kerberos_service_name", label: "Kerberos 服务名", type: "mono",   placeholder: "hive" },
  ],
});
