"""Fail-closed SQL AST gate. Database read-only credentials remain mandatory."""


def readonly_sql(sql: str, dialect: str = "", limit: int = 1000) -> str:
    import sqlglot
    from sqlglot import exp

    aliases = {
        "postgresql": "postgres",
        "mysql": "mysql",
        "sqlite": "sqlite",
        "duckdb": "duckdb",
        "mssql": "tsql",
    }
    read_dialect: str | None = aliases.get(dialect, dialect or None)
    statements = sqlglot.parse(sql, read=read_dialect)
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise ValueError("Only one read-only SELECT query is allowed")
    query = statements[0]
    denied = {
        "insert",
        "update",
        "delete",
        "merge",
        "create",
        "drop",
        "alter",
        "command",
        "copy",
        "into",
        "transaction",
        "commit",
        "rollback",
        "lock",
        "execute",
        "grant",
        "revoke",
        "pragma",
        "attach",
        "detach",
        "set",
        "use",
    }
    for expression in query.walk():
        if expression.key.lower() in denied:
            raise ValueError(f"Forbidden SQL expression: {expression.key}")
        if isinstance(expression, exp.Func):
            name = (
                expression.name.lower()
                if isinstance(expression, exp.Anonymous)
                else expression.sql_name().lower()
            )
            if name in {
                "load_extension",
                "writefile",
                "readfile",
                "pg_read_file",
                "pg_read_binary_file",
                "pg_ls_dir",
                "lo_import",
                "lo_export",
                "dblink_exec",
                "pg_sleep",
                "sleep",
                "benchmark",
                "nextval",
                "setval",
                "set_config",
                "get_lock",
                "release_lock",
                "read_csv",
                "read_csv_auto",
                "read_parquet",
                "read_json",
                "read_json_auto",
                "glob",
                "http_get",
                "http_post",
                "sqlite_scan",
                "postgres_scan",
                "mysql_scan",
                "query",
                "query_table",
            }:
                raise ValueError(f"Forbidden SQL function: {name}")
    if not 1 <= int(limit) <= 100000:
        raise ValueError("Invalid row limit")
    existing = query.args.get("limit")
    if existing is None:
        query = query.limit(int(limit))
    else:
        expr = existing.expression
        if not isinstance(expr, exp.Literal) or not expr.is_int:
            raise ValueError("LIMIT must be a literal integer")
        if int(expr.this) < 0 or int(expr.this) > int(limit):
            query = query.limit(int(limit))
    return query.sql(dialect=dialect)
