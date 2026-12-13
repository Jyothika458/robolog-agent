# Pandas idiom: per-group last N rows
Use `df.sort_values(['unit','cycle']).groupby('unit').tail(N)` to take the last N rows of each group, and `.head(N)` for the first N rows. For a single engine: `g = engines[engines.unit == u].sort_values('cycle'); g.tail(N)['s_4'].mean()`.

# Pandas idiom: argmax returning the group id
"Which X has the highest Y": aggregate per group and use idxmax, e.g. `engines.groupby('unit')['cycle'].max().idxmax()` returns the engine id. For the row where a column is maximal use `df.loc[df[col].idxmax(), 'cycle']`. idxmax returns the first occurrence on ties.

# Pandas idiom: rolling windows
`s.rolling(window=10).mean()` computes a trailing moving average (first window-1 values are NaN; max() skips NaN). Sort by time before rolling. Per group: `df.groupby('unit')[col].transform(lambda x: x.rolling(10).mean())`.

# Pandas idiom: correlation
Pearson correlation between two columns: `df['a'].corr(df['b'])`. Correlation of many columns with one target: `df[cols].corrwith(df['RUL'])`; strongest absolute: `.abs().idxmax()`. Constant columns give NaN correlation; drop NaN first.

# Pandas idiom: final row per group
Final cycle per engine: `engines[engines.RUL == 0]` or `engines.loc[engines.groupby('unit')['cycle'].idxmax()]`.

# Pandas idiom: percentiles and filtering
`df[col].quantile(0.95)` gives the 95th percentile; filter with `df[df[col] > q]`. Fraction of rows satisfying a condition: `(df[col] < x).mean()`.

# DuckDB SQL idioms
DuckDB SQL supports window functions: `ROW_NUMBER() OVER (PARTITION BY unit ORDER BY cycle DESC)` to rank rows per engine, `AVG(x) OVER (PARTITION BY unit ORDER BY cycle ROWS BETWEEN 9 PRECEDING AND CURRENT ROW)` for a 10-row rolling mean, `CORR(a, b)` for Pearson correlation, `QUANTILE_CONT(x, 0.95)` for percentiles, `ARG_MAX(arg, val)` returns arg at the maximum val. Use `GREATEST(...)` across columns. Column names are case-sensitive only if quoted.
