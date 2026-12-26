"""Non-destructive, reversible Data Preparation pipeline (filter, compute, missing codes, recode)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from dar.engine.analyze.models import DataTransform


def _apply_single_transform(df: pd.DataFrame, step: DataTransform) -> tuple[pd.DataFrame, str]:
    """Apply a single structured DataTransform step to a DataFrame copy, returning (df, description)."""
    out = df.copy()

    if step.op == "filter":
        if not step.column or step.column not in out.columns:
            raise ValueError(f"Filter column '{step.column}' not found in dataset.")
        op = step.operator or "=="
        ser = out[step.column]

        if op == "notna":
            mask = ser.notna()
            desc = f"Filter: {step.column} is not missing"
        elif op == "isna":
            mask = ser.isna()
            desc = f"Filter: {step.column} is missing"
        elif op in ("in", "not_in"):
            raw_vals = step.values if step.values else ([step.value] if step.value is not None else [])
            str_targets = {str(v).strip() for v in raw_vals if str(v).strip() != ""}
            if not str_targets:
                raise ValueError("Filter 'in' / 'not_in' requires at least one value.")
            if pd.api.types.is_numeric_dtype(ser):
                num_targets = []
                for t in str_targets:
                    try:
                        num_targets.append(float(t))
                    except ValueError:
                        pass
                mask = ser.astype(float).isin(num_targets) if num_targets else ser.astype(str).isin(str_targets)
            else:
                mask = ser.astype(str).isin(str_targets)
            if op == "not_in":
                mask = ~mask
            desc = f"Filter: {step.column} {'in' if op == 'in' else 'not in'} [{', '.join(sorted(str_targets))}]"
        else:
            if step.value is None or str(step.value).strip() == "":
                raise ValueError(f"Filter operator '{op}' requires a comparison value.")
            if op in (">", ">=", "<", "<="):
                num_ser = pd.to_numeric(ser, errors="coerce")
                try:
                    rhs = float(step.value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Numeric comparison '{op}' requires a numeric value, got '{step.value}'.") from exc
                if op == ">":
                    mask = num_ser > rhs
                elif op == ">=":
                    mask = num_ser >= rhs
                elif op == "<":
                    mask = num_ser < rhs
                else:
                    mask = num_ser <= rhs
            else:
                if pd.api.types.is_numeric_dtype(ser):
                    try:
                        rhs_num = float(step.value)
                        mask = pd.to_numeric(ser, errors="coerce") == rhs_num
                    except (TypeError, ValueError):
                        mask = ser.astype(str) == str(step.value).strip()
                else:
                    mask = ser.astype(str) == str(step.value).strip()
                if op == "!=":
                    mask = ~mask
            desc = f"Filter: {step.column} {op} {step.value}"

        filtered = out.loc[mask.fillna(False)].reset_index(drop=True)
        if len(filtered) == 0:
            raise ValueError(f"Filter '{desc}' removed all rows (0 rows remaining). Step was not applied.")
        return filtered, desc

    if step.op == "compute":
        kind = step.formula_kind
        new_col = (step.new_column or "").strip()
        if not new_col:
            raise ValueError("Compute transform requires a 'new_column' name.")
        if not kind:
            raise ValueError("Compute transform requires a 'formula_kind'.")

        if kind in ("mean_score", "sum_score"):
            cols = [c for c in step.columns if c in out.columns]
            if len(cols) < 2:
                raise ValueError(f"'{kind}' requires at least 2 numeric columns.")
            num_df = out[cols].apply(pd.to_numeric, errors="coerce")
            out[new_col] = num_df.mean(axis=1) if kind == "mean_score" else num_df.sum(axis=1, min_count=1)
            fn_lbl = "mean" if kind == "mean_score" else "sum"
            return out, f"Compute: {new_col} = {fn_lbl}({', '.join(cols)})"

        if kind in ("diff", "ratio"):
            cols = [c for c in step.columns if c in out.columns]
            if len(cols) != 2:
                raise ValueError(f"'{kind}' requires exactly 2 numeric columns.")
            a = pd.to_numeric(out[cols[0]], errors="coerce")
            b = pd.to_numeric(out[cols[1]], errors="coerce")
            if kind == "diff":
                out[new_col] = a - b
                return out, f"Compute: {new_col} = {cols[0]} − {cols[1]}"
            out[new_col] = np.where(b != 0, a / b, np.nan)
            return out, f"Compute: {new_col} = {cols[0]} / {cols[1]}"

        # Single-column transforms
        col = step.column or (step.columns[0] if step.columns else None)
        if not col or col not in out.columns:
            raise ValueError(f"Source column '{col}' not found in dataset.")
        num = pd.to_numeric(out[col], errors="coerce")
        if num.notna().sum() == 0:
            raise ValueError(f"Column '{col}' has no usable numeric values.")

        if kind == "reverse_code":
            s_min = float(step.scale_min) if step.scale_min is not None else float(num.min())
            s_max = float(step.scale_max) if step.scale_max is not None else float(num.max())
            out[new_col] = (s_min + s_max) - num
            return out, f"Compute: {new_col} = ({s_min:g} + {s_max:g}) − {col} (reverse-coded)"
        if kind == "log1p":
            if (num.dropna() <= -1.0).any():
                raise ValueError(f"log1p requires values > -1 in '{col}'.")
            out[new_col] = np.log1p(num)
            return out, f"Compute: {new_col} = ln({col} + 1)"
        if kind == "log":
            if (num.dropna() <= 0.0).any():
                raise ValueError(f"ln requires strictly positive values (> 0) in '{col}'.")
            out[new_col] = np.log(num)
            return out, f"Compute: {new_col} = ln({col})"
        if kind == "sqrt":
            if (num.dropna() < 0.0).any():
                raise ValueError(f"sqrt requires non-negative values (≥ 0) in '{col}'.")
            out[new_col] = np.sqrt(num)
            return out, f"Compute: {new_col} = √({col})"
        if kind == "zscore":
            sd = float(num.std(ddof=1))
            if sd <= 0 or not np.isfinite(sd):
                raise ValueError(f"Cannot z-score constant column '{col}' (SD = 0).")
            out[new_col] = (num - float(num.mean())) / sd
            return out, f"Compute: {new_col} = z({col})"
        if kind == "center":
            out[new_col] = num - float(num.mean())
            return out, f"Compute: {new_col} = {col} − mean({col})"
        raise ValueError(f"Unsupported compute formula_kind '{kind}'.")

    if step.op == "missing_values":
        cols = [c for c in (step.columns or ([step.column] if step.column else [])) if c in out.columns]
        if not cols:
            raise ValueError("Missing-values transform requires at least one valid column.")
        raw_vals = step.values if step.values else ([step.value] if step.value is not None else [])
        sentinels = [v for v in raw_vals if str(v).strip() != ""]
        if not sentinels:
            raise ValueError("Specify at least one missing-value sentinel code (e.g., -99, 999, N/A).")
        for col in cols:
            ser = out[col]
            if pd.api.types.is_numeric_dtype(ser):
                num_codes = []
                for s in sentinels:
                    try:
                        num_codes.append(float(s))
                    except (TypeError, ValueError):
                        pass
                if num_codes:
                    out[col] = ser.mask(ser.astype(float).isin(num_codes), np.nan)
            else:
                str_codes = {str(s).strip() for s in sentinels}
                out[col] = ser.mask(ser.astype(str).str.strip().isin(str_codes), np.nan)
        return out, f"Missing codes [{', '.join(str(s) for s in sentinels)}] → NaN in {', '.join(cols)}"

    if step.op == "recode":
        if not step.column or step.column not in out.columns:
            raise ValueError(f"Recode column '{step.column}' not found in dataset.")
        if not step.mapping:
            raise ValueError("Recode requires a non-empty value mapping.")
        target_col = (step.new_column or "").strip() or step.column
        str_ser = out[step.column].astype(str)
        mapped = str_ser.map(step.mapping)
        if step.default_value is not None and step.default_value != "":
            mapped = mapped.fillna(step.default_value)
        else:
            mapped = mapped.where(mapped.notna(), out[step.column])
        mapped = mapped.where(out[step.column].notna(), np.nan)
        out[target_col] = mapped
        pairs_preview = ", ".join(f"{k}→{v}" for k, v in list(step.mapping.items())[:4])
        more = "…" if len(step.mapping) > 4 else ""
        return out, f"Recode {step.column} → {target_col} ({pairs_preview}{more})"

    raise ValueError(f"Unsupported transform op '{step.op}'.")


def apply_transforms(raw_df: pd.DataFrame, transforms: list[DataTransform]) -> tuple[pd.DataFrame, list[DataTransform]]:
    """Deterministically materialize a DataFrame from raw_df + ordered DataTransform list."""
    cur = raw_df.copy()
    resolved: list[DataTransform] = []
    for step in transforms:
        cur, desc = _apply_single_transform(cur, step)
        resolved.append(step.model_copy(update={"description": desc}))
    return cur, resolved
