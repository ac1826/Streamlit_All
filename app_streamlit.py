# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import io
import re
import unicodedata as ud
from pathlib import Path
from openpyxl.chart import LineChart, Reference
from openpyxl.chart.data_source import AxDataSource, StrData, StrRef, StrVal
from openpyxl.chart.plotarea import DataTable
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# —— 指定物料号统一 ×1.09（数量不变）——
CODES_FACTOR_109 = {
    "AEB0630362860",
    "ADB0100000048", "ADB0100362848", "ADS0300000048", "ADL0400000048",
    "ADL2000000048", "ADL2018362848", "ADL0343362848", "ADL2054362848",
    "ADL0359362848", "ADT0100362848", "ADD0120000048", "ADO0100000048",
    "ADO0600000048", "ADB0700000048", "ADN0600362848", "ADO0700362848",
    "ADO0600362848", "ADB0600000048", "ADG0800000048", "ADG1100002848",
    "ADL0900362848", "ADL0251000028", "ABL0169332340", "ADB1600362848",
    "ADF0100000048", "ADG1900493648", "ADW0800000448", "ADW0843000048",
    "ADB1600005618", "ADG1300000018", "ADB0200000018", "ADB0100000018",
    "ADB0100366510", "ADS0300000018", "ADL0400000018", "ADL0463364418",
    "ADL2000000018", "ADL0455000418", "ADL2059000418", "ADL0454000418",
    "ADD0120000018", "ADO0100000018", "ADV0100000018", "ADB0700000018",
    "ADN0500000018", "ADB0600000018", "ADG0800000018", "ADN0151000018",
    "ABC0192233300", "ADL0459000048", "ADB0700000058", "ADB0600000058",
}

CHEST_CARTILAGE_CODE = "AEB0630362860"
CHEST_CARTILAGE_CODE_TIELING = "ABB0600322058"
CHEST_CARTILAGE_CODE_BY_SOURCE = {
    "大连": CHEST_CARTILAGE_CODE,
    "DL": CHEST_CARTILAGE_CODE,
    "铁岭": CHEST_CARTILAGE_CODE_TIELING,
    "TL": CHEST_CARTILAGE_CODE_TIELING,
}
CHEST_CARTILAGE_TAX_FACTOR = 1.0  # AEB0630362860 已在 CODES_FACTOR_109 统一乘 1.09
CHEST_RESTORE_META_COLS = [
    "胸软骨还原来源物料号",
    "胸软骨还原胸软骨物料号",
    "胸软骨还原胸软骨占比",
    "胸软骨还原非胸占比",
]





def tax_factor_for_code(code: str) -> float:
    """命中名单 → 1.09；否则 1.0"""
    return 1.09 if str(code).strip() in CODES_FACTOR_109 else 1.0


def chest_cartilage_code_for_source(source) -> str:
    s = str(source or "").strip()
    for key, code in CHEST_CARTILAGE_CODE_BY_SOURCE.items():
        if key and key in s:
            return code
    return CHEST_CARTILAGE_CODE


def chest_cartilage_codes_for_rules(rules):
    if rules is None or getattr(rules, "empty", True):
        return [CHEST_CARTILAGE_CODE]
    if "来源" not in rules.columns:
        return [CHEST_CARTILAGE_CODE]
    codes = [chest_cartilage_code_for_source(v) for v in rules["来源"].dropna().astype(str).unique()]
    codes = [str(c).strip() for c in codes if str(c).strip()]
    return sorted(set(codes)) if codes else [CHEST_CARTILAGE_CODE]


def resolve_sel_month(overview):
    """Return the selected month Period('M') robustly using sel/sel2/overview; never raises NameError."""
    import pandas as pd
    g = globals()
    _ref = None
    # Prefer the 'sel' chosen in 总览
    if "sel" in g:
        try:
            _ref = pd.to_datetime(g["sel"], errors="coerce")
        except Exception:
            _ref = None
    # Fallback to 'sel2' (下钻)
    if (_ref is None) or (pd.isna(_ref)):
        if "sel2" in g:
            try:
                _ref = pd.to_datetime(g["sel2"], errors="coerce")
            except Exception:
                _ref = None
    # Final fallback: newest date in overview
    if (_ref is None) or (pd.isna(_ref)):
        try:
            _ref = pd.to_datetime(overview["日期"], errors="coerce").max()
        except Exception:
            _ref = None
    if _ref is None or pd.isna(_ref):
        return None
    return _ref.to_period("M")


# ===== 常量（同 v5） =====
_SALES_SHEETS    = ["销量-5001","销量-5002","销量"]
_TRANSFER_SHEETS = ["销量-转调理品原料","销量-调拨宫产量","销量-生肉转调理品原料"]
_DATE_CANDS   = ["单据日期","记帐日期","记账日期","凭证日期","日期","输入日期","过账日期"]
_CODE_CANDS   = ["物料","物料号","物料编码","物料编号","物料代码","Material"]
_REV_CANDS    = ["收入-折让 CNY","净收入 CNY","项目货币净值 CNY","收入PN00*n CNY","收入-折让"]
_NETW_CANDS   = ["净重","净重 KG","净重KG","数量(kg)","数量","重量","重量(kg)"]
_EXTAMT_CANDS = ["本币中的外部金额","本位币金额","本位币中的外部金额"]
_QTY_CANDS2   = ["数量","数量(kg)","净重","净重KG","净重 KG","重量","重量(kg)"]
_ARRIVE_CANDS = ["棚前-到场","棚前到场","到场","到场重量","到场(kg)","到场KG"]
_SOLD_TO_CANDS = ["售达方","售达方代码","售达方编码","客户代码","客户","Sold-to party","Sold-to"]
_BB_SPECIAL_SOLD_TO = "249666"
_BB_SPECIAL_SATY = {"or", "re", "zcr", "zdr"}

SPECIFIED = [
    "腿类","胸类","胸类-胸","胸类-胸皮","里肌类","翅类","整鸡类","骨架类",
    "爪类","鸡肝类","鸡心类","脖类","鸡胗类","鸡头类","油类"
]
ORDER = SPECIFIED + ["下料类","其他内脏","鸡头+鸡脖+骨架","总计"]
BASE_FOR_TOTAL = [x for x in ORDER if x not in ("胸类","鸡头+鸡脖+骨架","总计")]
MAIN_PRODUCTS = {"腿类", "胸类", "胸类-胸", "胸类-胸皮", "里肌类", "翅类", "爪类"}
# 出口去骨整鸡按物料固定比例还原产量，金额留在整鸡类。
BONELESS_YIELDS = {
    "AEC0700331640": {"胸类-胸": 0.4008, "胸类-胸皮": 0.0809, "腿类": 0.5183},
    "AEC0701331640": {"胸类-胸": 0.8907, "胸类-胸皮": 0.1093},
}
BONELESS_PARTS = {part for ratios in BONELESS_YIELDS.values() for part in ratios}


def _normalize_project_set(projects):
    present = set()
    for p in projects:
        if p is None or pd.isna(p):
            continue
        s = str(p).strip()
        if s:
            present.add(s)
    return present


def _dynamic_base_projects(projects):
    dynamic_base = set(BASE_FOR_TOTAL)
    present = _normalize_project_set(projects)
    if "胸类" in present:
        dynamic_base.discard("胸类-胸")
        dynamic_base.discard("胸类-胸皮")
        dynamic_base.add("胸类")
    else:
        dynamic_base.discard("胸类")
    return dynamic_base


def reconcile_month_project_amount_total(project_df, target_total_amount):
    if project_df is None or getattr(project_df, "empty", True):
        return project_df
    if target_total_amount is None or pd.isna(target_total_amount):
        return project_df
    out = project_df.copy()
    if "项目" not in out.columns or "含税金额" not in out.columns:
        return out
    out["含税金额"] = pd.to_numeric(out["含税金额"], errors="coerce").fillna(0.0)
    if "产量(kg)" in out.columns:
        out["产量(kg)"] = pd.to_numeric(out["产量(kg)"], errors="coerce").fillna(0.0)

    dynamic_base = _dynamic_base_projects(out["项目"])
    base_mask = out["项目"].isin(dynamic_base)
    if not base_mask.any():
        return out
    current_total = float(out.loc[base_mask, "含税金额"].sum())
    delta = float(target_total_amount) - current_total
    if abs(delta) <= 1e-6:
        return out

    target_mask = out["项目"].astype(str).str.strip().eq("骨架类")
    if not target_mask.any():
        target_mask = base_mask
    target_idx = out.index[target_mask][0]
    out.loc[target_idx, "含税金额"] = float(out.loc[target_idx, "含税金额"]) + delta
    if "含税单价" in out.columns and "产量(kg)" in out.columns:
        qty = pd.to_numeric(pd.Series([out.loc[target_idx, "产量(kg)"]]), errors="coerce").fillna(0.0).iloc[0]
        out.loc[target_idx, "含税单价"] = (float(out.loc[target_idx, "含税金额"]) / float(qty)) if float(qty) != 0.0 else np.nan

    combo_mask = out["项目"].astype(str).str.strip().eq("鸡头+鸡脖+骨架")
    if combo_mask.any():
        parts = out[out["项目"].isin(["鸡头类", "脖类", "骨架类"])]
        combo_idx = out.index[combo_mask][0]
        if "产量(kg)" in out.columns:
            out.loc[combo_idx, "产量(kg)"] = pd.to_numeric(parts["产量(kg)"], errors="coerce").sum(min_count=1)
        out.loc[combo_idx, "含税金额"] = pd.to_numeric(parts["含税金额"], errors="coerce").sum(min_count=1)
        if "含税单价" in out.columns and "产量(kg)" in out.columns:
            qty = pd.to_numeric(pd.Series([out.loc[combo_idx, "产量(kg)"]]), errors="coerce").fillna(0.0).iloc[0]
            out.loc[combo_idx, "含税单价"] = (float(out.loc[combo_idx, "含税金额"]) / float(qty)) if float(qty) != 0.0 else np.nan
    return out


def _dynamic_main_projects(projects):
    dynamic_main = set(MAIN_PRODUCTS)
    present = _normalize_project_set(projects)
    if "胸类" in present:
        dynamic_main.discard("胸类-胸")
        dynamic_main.discard("胸类-胸皮")
        dynamic_main.add("胸类")
    else:
        dynamic_main.discard("胸类")
    return dynamic_main


def _segment_metrics(seg, project_set, lw_sum):
    if seg is None or seg.empty or not project_set:
        return np.nan, np.nan, np.nan, np.nan
    scope = seg[seg["项目"].isin(project_set)]
    if scope.empty:
        return np.nan, np.nan, np.nan, np.nan
    qty = pd.to_numeric(scope["产量(kg)"], errors="coerce").sum(min_count=1)
    amt = pd.to_numeric(scope["含税金额"], errors="coerce").sum(min_count=1)
    rate = (qty / lw_sum * 100.0) if (pd.notna(lw_sum) and lw_sum > 0 and pd.notna(qty)) else np.nan
    unit = (amt / qty) if (pd.notna(qty) and qty != 0 and pd.notna(amt)) else np.nan
    return qty, amt, rate, unit


def _component_value_unit(total_qty, comp_amt):
    if not (pd.notna(total_qty) and total_qty != 0 and pd.notna(comp_amt)):
        return np.nan
    return comp_amt / total_qty


def _side_component_value_unit(total_unit, main_unit, total_qty, side_amt):
    if pd.notna(total_unit) and pd.notna(main_unit):
        return total_unit - main_unit
    return _component_value_unit(total_qty, side_amt)

def _find_col(cols, cands):
    for c in cands:
        if c in cols: return c
    return None

def _pick_col(cols, cands):
    for c in cands:
        if c in cols: return c
    return None


def _normalize_key_text(series):
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\.0+$", "", regex=True)
    )


def _is_bb_context(xls):
    names = []
    if isinstance(xls, SheetBundle):
        meta = getattr(xls, "meta", {}) or {}
        for key in ("sale_files", "prod_file", "trans_file", "transfer_file"):
            value = meta.get(key)
            if isinstance(value, (list, tuple, set)):
                names.extend([str(v) for v in value if v])
            elif value:
                names.append(str(value))
    else:
        name = _get_name(xls)
        if name:
            names.append(str(name))
    for name in names:
        low = name.lower()
        if ("bb" in low) or ("蚌埠" in name):
            return True
    return False


def _is_bb_309_name(name) -> bool:
    s = str(name or "").strip()
    low = s.lower()
    # 蚌埠 309 销量文件：A 开头物料按 MvT=309/310 做相反方向处理。
    return ("销量" in s) and ("309" in low)


def _pick_mvt_col(df):
    if df is None or df.empty:
        return None
    cols = [str(c).strip() for c in df.columns]
    for c in ["MvT", "MVT", "mvt", "移动类型"]:
        if c in cols:
            return c
    for c in cols:
        if c.lower() == "mvt":
            return c
    return None


def _normalize_bb_309_310_rows(tmp, source_df, qty_col="销售净重", amt_col="销售金额"):
    """
    BB 309 销量文件行级口径：
    - 仅取 A 开头物料
    - MvT=309 作为正销量/正金额
    - MvT=310 作为负销量/负金额
    """
    if tmp is None or tmp.empty or "__source_file__" not in tmp.columns:
        return tmp
    bb_file_mask = tmp["__source_file__"].map(_is_bb_309_name)
    if not bb_file_mask.any():
        return tmp

    mvt_col = _pick_mvt_col(source_df)
    if not mvt_col:
        return tmp.loc[~bb_file_mask].copy()

    mvt_norm = _normalize_key_text(source_df.loc[tmp.index, mvt_col])
    sign = pd.Series(np.nan, index=tmp.index, dtype="float64")
    sign.loc[mvt_norm.eq("309")] = 1.0
    sign.loc[mvt_norm.eq("310")] = -1.0

    a_material = tmp["物料号"].astype(str).str.startswith("A", na=False)
    eligible = bb_file_mask & a_material & sign.notna()
    tmp = tmp.copy()
    tmp.loc[eligible, qty_col] = pd.to_numeric(tmp.loc[eligible, qty_col], errors="coerce").abs() * sign.loc[eligible]
    tmp.loc[eligible, amt_col] = pd.to_numeric(tmp.loc[eligible, amt_col], errors="coerce").abs() * sign.loc[eligible]
    return tmp.loc[(~bb_file_mask) | eligible].copy()


def _adjust_bb_20261209_price_rows(df, *, transfer=False):
    """Correct pricing inputs for the verified BB40 frozen drumstick postings."""
    date_col = next((c for c in ("记帐日期", "记账日期") if c in df), None)
    required = {"工厂", "物料", "物料凭证", "MvT", "数量", "本位币金额", "本币中的外部金额"}
    if date_col is None or not required.issubset(df.columns):
        return df

    scope = (
        _normalize_key_text(df["工厂"]).eq("BB40")
        & _normalize_key_text(df["物料"]).eq("ABL0249491628")
        & pd.to_datetime(df[date_col], errors="coerce").dt.normalize().eq(pd.Timestamp("2026-12-09"))
    )
    if not scope.any():
        return df
    document = _normalize_key_text(df["物料凭证"])
    movement = _normalize_key_text(df["MvT"])
    quantity = pd.to_numeric(df["数量"], errors="coerce")
    booked = pd.to_numeric(df["本位币金额"], errors="coerce")
    external = pd.to_numeric(df["本币中的外部金额"], errors="coerce")

    if transfer:
        # This confirmed Z11 pair nets to zero in both quantity and booked amount.
        inbound = scope & movement.eq("Z11") & document.eq("4927478469") & quantity.eq(1120) & booked.eq(15104.29) & external.eq(31000262)
        reversal = scope & movement.eq("Z11") & document.eq("4927478542") & quantity.eq(-1120) & booked.eq(-15104.29) & external.eq(-11045.87)
        return df.loc[~(inbound | reversal)].copy() if inbound.sum() == reversal.sum() == 1 else df

    mask = scope & movement.eq("309") & document.eq("4927469061") & quantity.eq(-1120) & booked.eq(-15104.29) & external.eq(-31000262)
    if "__source_file__" not in df:
        return df
    mask &= df["__source_file__"].map(_is_bb_309_name)
    if mask.sum() != 1:
        return df
    out = df.copy()
    # 以已核对的 Z11 冲回凭证 4927478542 外部金额作为本笔取价。
    out.loc[mask, "本币中的外部金额"] = -11045.87
    return out


def _extract_special_sales_rows(df, rev_col=None, wt_col=None):
    """
    兼容新增销量表：
    - 日期：记账日期/记帐日期
    - 物料：仅保留以 A 开头；BB 309 销量文件进一步按 MvT=309 加、MvT=310 减
    - 金额：本币中的外部金额 * 1.09
    - 数量：数量
    仅在常规销量口径列对该行不可用时启用，避免影响原有销量表计算。
    """
    cols = ["日期", "物料号", "销售金额", "销售净重", "SaTy_norm", "售达方_norm"]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)

    date_col = next((c for c in ["记账日期", "记帐日期"] if c in df.columns), None)
    code_col = "物料" if "物料" in df.columns else None
    amt_col = "本币中的外部金额" if "本币中的外部金额" in df.columns else None
    qty_col = "数量" if "数量" in df.columns else None
    if not (date_col and code_col and amt_col and qty_col):
        return pd.DataFrame(columns=cols)

    df = _adjust_bb_20261209_price_rows(df)
    tmp = pd.DataFrame({
        "日期": pd.to_datetime(df[date_col], errors="coerce").dt.normalize(),
        "物料号": _normalize_key_text(df[code_col]),
        "销售金额": pd.to_numeric(df[amt_col], errors="coerce") * 1.09,
        "销售净重": pd.to_numeric(df[qty_col], errors="coerce"),
    })
    if "__source_file__" in df.columns:
        tmp["__source_file__"] = df["__source_file__"].astype(str)
        tmp = _normalize_bb_309_310_rows(tmp, df)
        tmp.drop(columns=["__source_file__"], inplace=True, errors="ignore")

    is_309_file = False
    if "__source_file__" in df.columns:
        try:
            is_309_file = df["__source_file__"].astype(str).map(_is_bb_309_name).any()
        except Exception:
            is_309_file = False
    mask = tmp["物料号"].str.startswith("A", na=False)
    # 只有常规“金额+净重”两列都存在时，才把 special 作为补充行，避免重复；
    # 309 类销量文件本身就是 special 口径，不能被“数量列非空”过滤掉。
    if (not is_309_file) and rev_col and wt_col and (rev_col in df.columns) and (wt_col in df.columns):
        mask &= pd.to_numeric(df[rev_col], errors="coerce").isna()
        mask &= pd.to_numeric(df[wt_col], errors="coerce").isna()

    tmp = tmp.loc[mask].dropna(subset=["日期", "物料号"])
    if tmp.empty:
        return pd.DataFrame(columns=cols)

    tmp["SaTy_norm"] = ""
    tmp["售达方_norm"] = ""
    return tmp[cols]


def _build_sales_base_rows(df):
    cols = ["日期", "物料号", "销售金额", "销售净重", "SaTy_norm", "售达方_norm"]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    dcol = _pick_col(df.columns, _DATE_CANDS)
    ccol = _pick_code_col(df)
    rev = _pick_col(df.columns, _REV_CANDS)
    wt = _pick_col(df.columns, _NETW_CANDS)

    parts = []
    if dcol and ccol and rev and wt:
        saty_col = next((c for c in df.columns if str(c).strip().lower() == "saty"), None)
        sold_to_col = _pick_col(df.columns, _SOLD_TO_CANDS)
        base = pd.DataFrame({
            "日期": pd.to_datetime(df[dcol], errors="coerce").dt.normalize(),
            "物料号": _normalize_key_text(df[ccol]),
            "销售金额": pd.to_numeric(df[rev], errors="coerce"),
            "销售净重": pd.to_numeric(df[wt], errors="coerce"),
        })

        if "__source_file__" in df.columns:
            base["__source_file__"] = df["__source_file__"].astype(str)
            base = _normalize_bb_309_310_rows(base, df)
            base.drop(columns=["__source_file__"], inplace=True, errors="ignore")
        base = base.dropna(subset=["日期", "物料号"])

        if saty_col:
            base["SaTy_norm"] = _normalize_key_text(df[saty_col]).str.lower()
        else:
            base["SaTy_norm"] = ""

        if sold_to_col:
            base["售达方_norm"] = _normalize_key_text(df[sold_to_col])
        else:
            base["售达方_norm"] = ""

        parts.append(base[cols])

    special = _extract_special_sales_rows(df, rev_col=rev, wt_col=wt)
    if not special.empty:
        parts.append(special[cols])

    if not parts:
        return pd.DataFrame(columns=cols)
    return pd.concat(parts, ignore_index=True)


def _aggregate_sales_rows(df, apply_bb_special=False):
    if df is None or df.empty:
        return pd.DataFrame(columns=["日期", "物料号", "销售金额", "销售净重"])

    base = _build_sales_base_rows(df)
    if base.empty:
        return pd.DataFrame(columns=["日期", "物料号", "销售金额", "销售净重"])

    has_saty = ("SaTy_norm" in base.columns) and base["SaTy_norm"].fillna("").astype(str).str.len().gt(0).any()
    has_sold_to = ("售达方_norm" in base.columns) and base["售达方_norm"].fillna("").astype(str).str.len().gt(0).any()

    if (not apply_bb_special) or (not has_saty) or (not has_sold_to):
        filtered = base.loc[~base["SaTy_norm"].isin({"zcr", "zdr"})].copy()
        if filtered.empty:
            return pd.DataFrame(columns=["日期", "物料号", "销售金额", "销售净重"])
        return filtered.groupby(["日期", "物料号"], as_index=False)[["销售金额", "销售净重"]].sum(min_count=1)

    default_rows = base.loc[base["售达方_norm"] != _BB_SPECIAL_SOLD_TO].copy()
    default_rows = default_rows.loc[~default_rows["SaTy_norm"].isin({"zcr", "zdr"})]

    special_rows = base.loc[base["售达方_norm"] == _BB_SPECIAL_SOLD_TO].copy()
    special_other = special_rows.loc[~special_rows["SaTy_norm"].isin(_BB_SPECIAL_SATY)].copy()
    special_other = special_other.loc[~special_other["SaTy_norm"].isin({"zcr", "zdr"})]
    special_target = special_rows.loc[special_rows["SaTy_norm"].isin(_BB_SPECIAL_SATY)].copy()

    parts = []
    if not default_rows.empty:
        parts.append(default_rows.groupby(["日期", "物料号"], as_index=False)[["销售金额", "销售净重"]].sum(min_count=1))
    if not special_other.empty:
        parts.append(special_other.groupby(["日期", "物料号"], as_index=False)[["销售金额", "销售净重"]].sum(min_count=1))

    if not special_target.empty:
        target = (
            special_target.groupby(["日期", "物料号", "SaTy_norm"], as_index=False)[["销售金额", "销售净重"]]
            .sum(min_count=1)
        )
        qty_pivot = (
            target.pivot_table(index=["日期", "物料号"], columns="SaTy_norm", values="销售净重", aggfunc="sum")
            .reindex(columns=["or", "re", "zcr", "zdr"], fill_value=0.0)
            .fillna(0.0)
        )
        amt_pivot = (
            target.pivot_table(index=["日期", "物料号"], columns="SaTy_norm", values="销售金额", aggfunc="sum")
            .reindex(columns=["or", "re", "zcr", "zdr"], fill_value=0.0)
            .fillna(0.0)
        )
        agg = qty_pivot.rename(columns=lambda c: f"{c}_qty").join(
            amt_pivot.rename(columns=lambda c: f"{c}_amt"),
            how="outer"
        ).fillna(0.0)
        a_qty = agg["or_qty"] + agg["re_qty"]
        b_qty = agg["zdr_qty"]
        use_all = a_qty >= b_qty
        qty_all = a_qty + agg["zcr_qty"] + agg["zdr_qty"]
        amt_all = agg["or_amt"] + agg["re_amt"] + agg["zcr_amt"] + agg["zdr_amt"]
        zdr_unit = np.where(agg["zdr_qty"] != 0, agg["zdr_amt"] / agg["zdr_qty"], np.nan)
        qty_pick = np.where(use_all, qty_all, a_qty)
        amt_pick = np.where(use_all, amt_all, zdr_unit * a_qty)
        special_agg = agg.reset_index()[["日期", "物料号"]].copy()
        special_agg["销售金额"] = amt_pick
        special_agg["销售净重"] = qty_pick
        parts.append(special_agg)

    if not parts:
        return pd.DataFrame(columns=["日期", "物料号", "销售金额", "销售净重"])

    return (
        pd.concat(parts, ignore_index=True)
        .groupby(["日期", "物料号"], as_index=False)[["销售金额", "销售净重"]]
        .sum(min_count=1)
    )


def _build_sales_detail_rows(xls):
    cols = ["日期", "物料号", "销售金额", "销售净重", "SaTy_norm", "售达方_norm"]
    sheets = _get_sheet_names(xls)
    if not sheets:
        return pd.DataFrame(columns=cols)
    frames = []
    for sh in sheets:
        if sh not in _SALES_SHEETS:
            continue
        df = _read_sheet_df(xls, sh)
        if df is None:
            continue
        tmp = _build_sales_base_rows(df)
        if not tmp.empty:
            frames.append(tmp)
    if not frames:
        return pd.DataFrame(columns=cols)
    out = pd.concat(frames, ignore_index=True)
    return out.groupby(["日期", "物料号", "SaTy_norm", "售达方_norm"], as_index=False)[["销售金额", "销售净重"]].sum(min_count=1)


def _build_transfer_detail_rows(xls):
    cols = ["日期", "物料号", "转调金额_含税", "转调数量"]
    sheets = _get_sheet_names(xls)
    if not sheets:
        return pd.DataFrame(columns=cols)
    frames = []
    for sh in sheets:
        if sh not in _TRANSFER_SHEETS:
            continue
        df = _read_sheet_df(xls, sh)
        if df is None:
            continue
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        if _is_bb_context(xls):
            df = _adjust_bb_20261209_price_rows(df, transfer=True)
        dcol = _pick_col(df.columns, _DATE_CANDS)
        ccol = _pick_code_col(df)
        ext = _pick_col(df.columns, _EXTAMT_CANDS)
        qty = _pick_col(df.columns, _QTY_CANDS2)
        if not (dcol and ccol and ext and qty):
            continue
        tmp = pd.DataFrame({
            "日期": pd.to_datetime(df[dcol], errors="coerce").dt.normalize(),
            "物料号": _normalize_key_text(df[ccol]),
            "转调金额_含税": pd.to_numeric(df[ext], errors="coerce").abs() * 1.09,
            "转调数量": pd.to_numeric(df[qty], errors="coerce").abs(),
        }).dropna(subset=["日期", "物料号"])
        if not tmp.empty:
            frames.append(tmp)
    if not frames:
        return pd.DataFrame(columns=cols)
    out = pd.concat(frames, ignore_index=True)
    return out.groupby(["日期", "物料号"], as_index=False)[["转调金额_含税", "转调数量"]].sum(min_count=1)


def _merge_asof_price_fill(need_key, fill_key, value_col, out_col=None):
    if out_col is None:
        out_col = value_col
    base_cols = ["日期", "物料号", "月", out_col]
    if need_key is None or need_key.empty:
        return pd.DataFrame(columns=base_cols)
    if fill_key is None or fill_key.empty:
        out = need_key[["日期", "物料号", "月"]].drop_duplicates().copy()
        out[out_col] = np.nan
        return out
    parts = []
    for (code, mon), lk in need_key.groupby(["物料号", "月"], sort=False):
        rk = fill_key[(fill_key["物料号"] == code) & (fill_key["月"] == mon)].copy()
        lk = lk.sort_values("日期")
        rk = rk.sort_values("日期")
        if rk.empty:
            lk[out_col] = np.nan
            parts.append(lk)
            continue
        mk = pd.merge_asof(
            lk,
            rk[["日期", value_col]],
            on="日期",
            direction="backward",
            allow_exact_matches=True,
        )
        if value_col != out_col:
            mk = mk.rename(columns={value_col: out_col})
        parts.append(mk)
    return pd.concat(parts, ignore_index=True) if parts else need_key.assign(**{out_col: np.nan})


def _build_bb_special_mtd_fill(xls, need_key):
    empty = pd.DataFrame(columns=["日期", "物料号", "月", "bb_special_price"])
    if xls is None or need_key is None or need_key.empty or (not _is_bb_context(xls)):
        return empty

    sales = _build_sales_detail_rows(xls)
    if sales.empty:
        return empty
    sales = sales.loc[
        (sales["售达方_norm"] == _BB_SPECIAL_SOLD_TO) &
        (sales["SaTy_norm"].isin(_BB_SPECIAL_SATY))
    ].copy()
    if sales.empty:
        return empty

    sales["月"] = sales["日期"].dt.to_period("M")
    sales_day = sales.groupby(["日期", "物料号", "月", "SaTy_norm"], as_index=False)[["销售金额", "销售净重"]].sum(min_count=1)

    qty_day = (
        sales_day.pivot_table(index=["日期", "物料号", "月"], columns="SaTy_norm", values="销售净重", aggfunc="sum")
        .reindex(columns=["or", "re", "zcr", "zdr"], fill_value=0.0)
        .fillna(0.0)
    )
    amt_day = (
        sales_day.pivot_table(index=["日期", "物料号", "月"], columns="SaTy_norm", values="销售金额", aggfunc="sum")
        .reindex(columns=["or", "re", "zcr", "zdr"], fill_value=0.0)
        .fillna(0.0)
    )
    daily = qty_day.rename(columns=lambda c: f"{c}_qty").join(
        amt_day.rename(columns=lambda c: f"{c}_amt"),
        how="outer"
    ).fillna(0.0).reset_index()

    trans = _build_transfer_detail_rows(xls)
    if not daily.empty and not trans.empty:
        trans = trans.loc[trans["物料号"].isin(daily["物料号"].astype(str).unique())].copy()
    if not trans.empty:
        trans["月"] = trans["日期"].dt.to_period("M")
        trans = trans.groupby(["日期", "物料号", "月"], as_index=False)[["转调金额_含税", "转调数量"]].sum(min_count=1)
        daily = daily.merge(trans, on=["日期", "物料号", "月"], how="outer")

    for col in [
        "or_qty", "re_qty", "zcr_qty", "zdr_qty",
        "or_amt", "re_amt", "zcr_amt", "zdr_amt",
        "转调金额_含税", "转调数量",
    ]:
        if col not in daily.columns:
            daily[col] = 0.0
        daily[col] = pd.to_numeric(daily[col], errors="coerce").fillna(0.0)

    daily = daily.sort_values(["物料号", "月", "日期"])
    cum_cols = [
        "or_qty", "re_qty", "zcr_qty", "zdr_qty",
        "or_amt", "re_amt", "zcr_amt", "zdr_amt",
        "转调金额_含税", "转调数量",
    ]
    for col in cum_cols:
        daily[f"{col}_cum"] = daily.groupby(["物料号", "月"])[col].cumsum()

    a_qty = daily["or_qty_cum"] + daily["re_qty_cum"]
    b_qty = daily["zdr_qty_cum"]
    use_all = a_qty >= b_qty
    sales_qty_cum = np.where(use_all, a_qty + daily["zcr_qty_cum"] + daily["zdr_qty_cum"], a_qty)
    sales_amt_all = daily["or_amt_cum"] + daily["re_amt_cum"] + daily["zcr_amt_cum"] + daily["zdr_amt_cum"]
    zdr_unit_cum = np.where(daily["zdr_qty_cum"] != 0, daily["zdr_amt_cum"] / daily["zdr_qty_cum"], np.nan)
    sales_amt_cum = np.where(use_all, sales_amt_all, zdr_unit_cum * a_qty)
    total_qty_cum = sales_qty_cum + daily["转调数量_cum"]
    total_amt_cum = sales_amt_cum + daily["转调金额_含税_cum"]
    daily["bb_special_price"] = np.where(total_qty_cum != 0, total_amt_cum / total_qty_cum, np.nan)

    fill_key = daily[["日期", "物料号", "月", "bb_special_price"]].copy()
    need_sub = need_key[["日期", "物料号", "月"]].drop_duplicates().copy()
    return _merge_asof_price_fill(need_sub, fill_key, "bb_special_price")


def _build_bb_special_month_price(xls, date_from, date_to):
    empty = pd.DataFrame(columns=["物料号", "月均价"])
    if xls is None or date_from is None or date_to is None or (not _is_bb_context(xls)):
        return empty

    sales = _build_sales_detail_rows(xls)
    if sales.empty:
        return empty
    sales["日期"] = pd.to_datetime(sales["日期"], errors="coerce").dt.normalize()
    sales = sales.loc[
        (sales["日期"] >= pd.to_datetime(date_from).normalize()) &
        (sales["日期"] <= pd.to_datetime(date_to).normalize()) &
        (sales["售达方_norm"] == _BB_SPECIAL_SOLD_TO) &
        (sales["SaTy_norm"].isin(_BB_SPECIAL_SATY))
    ].copy()
    if sales.empty:
        return empty

    sales_sum = sales.groupby(["物料号", "SaTy_norm"], as_index=False)[["销售金额", "销售净重"]].sum(min_count=1)
    qty_sum = (
        sales_sum.pivot_table(index="物料号", columns="SaTy_norm", values="销售净重", aggfunc="sum")
        .reindex(columns=["or", "re", "zcr", "zdr"], fill_value=0.0)
        .fillna(0.0)
    )
    amt_sum = (
        sales_sum.pivot_table(index="物料号", columns="SaTy_norm", values="销售金额", aggfunc="sum")
        .reindex(columns=["or", "re", "zcr", "zdr"], fill_value=0.0)
        .fillna(0.0)
    )
    agg = qty_sum.rename(columns=lambda c: f"{c}_qty").join(
        amt_sum.rename(columns=lambda c: f"{c}_amt"),
        how="outer"
    ).fillna(0.0)

    a_qty = agg["or_qty"] + agg["re_qty"]
    b_qty = agg["zdr_qty"]
    use_all = a_qty >= b_qty
    sales_qty = np.where(use_all, a_qty + agg["zcr_qty"] + agg["zdr_qty"], a_qty)
    sales_amt_all = agg["or_amt"] + agg["re_amt"] + agg["zcr_amt"] + agg["zdr_amt"]
    zdr_unit = np.where(agg["zdr_qty"] != 0, agg["zdr_amt"] / agg["zdr_qty"], np.nan)
    sales_amt = np.where(use_all, sales_amt_all, zdr_unit * a_qty)

    trans = _build_transfer_detail_rows(xls)
    if not trans.empty:
        trans["日期"] = pd.to_datetime(trans["日期"], errors="coerce").dt.normalize()
        trans = trans.loc[
            (trans["日期"] >= pd.to_datetime(date_from).normalize()) &
            (trans["日期"] <= pd.to_datetime(date_to).normalize()) &
            (trans["物料号"].isin(agg.index.astype(str)))
        ].copy()
    if not trans.empty:
        trans_sum = trans.groupby("物料号", as_index=False)[["转调金额_含税", "转调数量"]].sum(min_count=1)
        agg = agg.reset_index().merge(trans_sum, on="物料号", how="left").set_index("物料号")
    else:
        agg = agg.reset_index().set_index("物料号")
    if "转调金额_含税" not in agg.columns:
        agg["转调金额_含税"] = 0.0
    if "转调数量" not in agg.columns:
        agg["转调数量"] = 0.0
    agg["转调金额_含税"] = pd.to_numeric(agg["转调金额_含税"], errors="coerce").fillna(0.0)
    agg["转调数量"] = pd.to_numeric(agg["转调数量"], errors="coerce").fillna(0.0)

    total_qty = sales_qty + agg["转调数量"].to_numpy()
    total_amt = sales_amt + agg["转调金额_含税"].to_numpy()
    out = pd.DataFrame({
        "物料号": agg.index.astype(str),
        "月均价": np.where(total_qty != 0, total_amt / total_qty, np.nan),
    })
    return out


def _is_code_like_series(s: pd.Series) -> float:
    """Return ratio of values that look like material codes (e.g. ABO0100493658)."""
    if s is None:
        return 0.0
    try:
        t = s.astype(str).str.strip()
    except Exception:
        return 0.0
    t = t[(t != "") & t.notna()]
    if t.empty:
        return 0.0
    # 常见编码形态：字母+数字，长度较长；避免把中文描述误判成编码
    m = t.str.match(r"^[A-Za-z]{2,}\d{6,}$", na=False)
    return float(m.mean()) if len(m) else 0.0


def _pick_code_col(df: pd.DataFrame):
    """Pick best code column among candidates by 'code-like' score; fallback to first match."""
    cols = [str(c).strip() for c in df.columns]
    cands = [c for c in _CODE_CANDS if c in cols]
    if not cands:
        return None
    best = None
    best_score = -1.0
    for c in cands:
        score = _is_code_like_series(df[c].head(5000))
        if score > best_score:
            best = c
            best_score = score
    return best if best is not None else cands[0]

def parse_datecol(series):
    return pd.to_datetime(series, errors="coerce").dt.normalize()

def normalize_code(codes):
    try:
        # 可迭代（list/tuple/set/np.array/pd.Series）
        iterator = list(codes)
    except TypeError:
        # 单个值
        iterator = [codes]

    out = []
    for c in iterator:
        if c is None:
            continue
        s = str(c).strip()
        if not s:
            continue
        # 去掉 Excel 导致的形如 '123456.0' 的小数点尾巴
        if '.' in s:
            s = s.split('.')[0]
        out.append(s)
    return out


# ===== 文件 / Sheet 工具 =====
class SheetBundle:
    """轻量封装：用 dict 存 Sheet，兼容旧的 sheet_names 访问方式。"""
    def __init__(self, sheets, meta=None):
        self._sheets = sheets or {}
        self.meta = meta or {}
        self.sheet_names = list(self._sheets.keys())

    def get_sheet(self, name):
        return self._sheets.get(name)


def _get_sheet_names(xls):
    if xls is None:
        return []
    if isinstance(xls, SheetBundle):
        return list(xls.sheet_names)
    if isinstance(xls, dict):
        return list(xls.keys())
    names = getattr(xls, "sheet_names", None)
    return list(names) if names is not None else []


def _read_sheet_df(xls, sheet_name):
    """兼容 SheetBundle / ExcelFile / 路径，失败则返回 None。"""
    if xls is None:
        return None
    if isinstance(xls, SheetBundle):
        return xls.get_sheet(sheet_name)
    if isinstance(xls, dict):
        return xls.get(sheet_name)
    try:
        return pd.read_excel(xls, sheet_name)
    except Exception:
        try:
            return pd.read_excel(io.BytesIO(xls), sheet_name)
        except Exception:
            return None


def _load_raw(uploaded):
    """上传控件/Path/str → bytes；不存在时返回 None。"""
    if uploaded is None:
        return None
    if isinstance(uploaded, (str, Path)):
        path = Path(uploaded)
        return path.read_bytes() if path.exists() else None
    getter = getattr(uploaded, "getvalue", None)
    if callable(getter):
        try:
            return getter()
        except Exception:
            pass
    try:
        return uploaded.read()
    except Exception:
        return None


def _load_excel(uploaded):
    """返回 pd.ExcelFile 或 SheetBundle（若已是），失败返回 None。"""
    if uploaded is None:
        return None
    if isinstance(uploaded, SheetBundle):
        return uploaded
    try:
        return pd.ExcelFile(uploaded)
    except Exception:
        raw = _load_raw(uploaded)
        if raw is None:
            return None
        try:
            return pd.ExcelFile(io.BytesIO(raw))
        except Exception:
            return None


def _get_name(uploaded):
    if uploaded is None:
        return ""
    if isinstance(uploaded, (str, Path)):
        return str(uploaded)
    return getattr(uploaded, "name", "") or ""


# ===== 主数据加载（仅上传） =====
def build_main_sheet_bundle(prod_file, sale_file, trans_file, transfer_file):
    """
    将四类主数据文件合并成 SheetBundle：
    - 产量
    - 销量
    - 销量-转调理品原料（可选）
    - 销量-调拨宫产量（可选）
    若找不到指定 sheet，则取首个 sheet。
    """
    targets = [
        ("产量", prod_file, False),
        ("销量", sale_file, False),
        ("销量-转调理品原料", trans_file, True),   # 可选
        ("销量-调拨宫产量", transfer_file, True),  # 可选
    ]
    sheets = {}
    errors = []
    meta = {
        "prod_file": "",
        "sale_files": [],
        "trans_file": "",
        "transfer_file": "",
    }
    meta_key_map = {
        "产量": "prod_file",
        "销量-转调理品原料": "trans_file",
        "销量-调拨宫产量": "transfer_file",
    }

    for name, upload, optional in targets:
        if upload is None or (isinstance(upload, list) and len(upload) == 0):
            if not optional:
                errors.append(f"缺少文件：{name}")
            continue
        if name == "销量" and isinstance(upload, list):
            sale_frames = []
            for up in upload:
                file_name = _get_name(up)
                if file_name:
                    meta["sale_files"].append(file_name)
                xls = _load_excel(up)
                if xls is None:
                    errors.append(f"{_get_name(up) or name} 读取失败")
                    continue
                names = _get_sheet_names(xls)
                if not names:
                    errors.append(f"{_get_name(up) or name} 未发现可用工作表")
                    continue
                target_sheet = name if name in names else names[0]
                df = _read_sheet_df(xls, target_sheet)
                if df is None:
                    errors.append(f"{_get_name(up) or name} → {target_sheet} 读取失败")
                    continue
                try:
                    df.columns = [str(c).strip() for c in df.columns]
                except Exception:
                    pass
                df["__source_file__"] = file_name or ""
                sale_frames.append(df)
            if sale_frames:
                sheets[name] = pd.concat(sale_frames, ignore_index=True)
            else:
                errors.append("未读取到可用的销量文件")
            continue
        file_name = _get_name(upload)
        meta_key = meta_key_map.get(name)
        if meta_key and file_name:
            meta[meta_key] = file_name
        xls = _load_excel(upload)
        if xls is None:
            errors.append(f"{_get_name(upload) or name} 读取失败")
            continue
        names = _get_sheet_names(xls)
        if not names:
            errors.append(f"{_get_name(upload) or name} 未发现可用工作表")
            continue
        target_sheet = name if name in names else names[0]
        df = _read_sheet_df(xls, target_sheet)
        if df is None:
            errors.append(f"{_get_name(upload) or name} → {target_sheet} 读取失败")
            continue
        try:
            df.columns = [str(c).strip() for c in df.columns]
        except Exception:
            pass
        sheets[name] = df

    bundle = SheetBundle(sheets, meta=meta) if sheets else None
    return bundle, errors


def _attach_rate_display(df, df_lw):
    """
    只负责在展示前补回“产成率%”列：
    产成率(%) = 该部位(项目)的 产量(kg) / 当日 毛鸡净重(kg) * 100
    仅改显示层，不改内部计算。
    """
    try:
        import pandas as pd
        import numpy as np
        if df is None or len(df)==0: 
            return df
        out = df.copy()
        if "日期" not in out.columns or "产量(kg)" not in out.columns:
            return out
        # 标准化日期
        out["日期"] = pd.to_datetime(out["日期"], errors="coerce").dt.normalize()
        lw = df_lw.copy() if df_lw is not None else None
        if isinstance(lw, pd.DataFrame) and not lw.empty:
            # 容错列名
            cand = ["毛鸡净重(kg)","毛鸡净重","净重","净重(kg)"]
            vcol = next((c for c in cand if c in lw.columns), None)
            dcol = next((c for c in ["日期","交鸡日期","记帐日期","记账日期","凭证日期","过账日期"] if c in lw.columns), None)
            if vcol and dcol:
                lw2 = lw[[dcol, vcol]].copy()
                lw2.columns = ["日期","_lw"]
                lw2["日期"] = pd.to_datetime(lw2["日期"], errors="coerce").dt.normalize()
                lw_day = lw2.groupby("日期", as_index=False)["_lw"].sum()
                out = out.merge(lw_day, on="日期", how="left")
                out["_den"] = out["_lw"].where(out["_lw"].notna() & (out["_lw"]>0), np.nan)
                out["产成率%"] = (out["产量(kg)"] / out["_den"]) * 100.0
                out.drop(columns=[c for c in ["_lw","_den"] if c in out.columns], inplace=True)
        return out
    except Exception:
        return df


def format_thousands(df, cols):
    """Return a copy with selected numeric columns formatted as integer strings with thousands separators."""
    if df is None or not hasattr(df, "empty") or df.empty:
        return pd.DataFrame()
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce").apply(
            lambda v: "" if pd.isna(v) else f"{int(round(v)):,}"
        )
    return out


def format_two_decimals(df, cols):
    """Return a copy with selected numeric columns formatted to two decimals (string)."""
    if df is None or not hasattr(df, "empty") or df.empty:
        return pd.DataFrame()
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce").apply(
            lambda v: "" if pd.isna(v) else f"{v:.2f}"
        )
    return out


def add_sale_rate(df):
    """Append 产销率列=销量/产量；产量<=0或比值<=0则为 NaN。"""
    if df is None or not hasattr(df, "empty") or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if ("产量(kg)" not in out.columns) or ("销量(kg)" not in out.columns):
        return out
    qty = pd.to_numeric(out["产量(kg)"], errors="coerce")
    sale = pd.to_numeric(out["销量(kg)"], errors="coerce")
    rate = np.where((qty > 0) & (sale / qty > 0), sale / qty, np.nan)
    out["产销率"] = rate
    return out


# Excel 显示格式（仅影响显示，不改变单元格真实数值）
EXCEL_INT_COLS = {
    "产量(kg)", "销量(kg)", "含税金额", "原产量(kg)", "调整量(kg)", "调整后产量(kg)",
    "生肉产量(吨)", "屠宰加工产量(吨)", "外采加工产量(吨)", "销量(吨)", "宰鸡量(千只)",
}
EXCEL_TWO_DEC_COLS = {"含税单价", "月均价", "产值(元/kg)", "均重(kg/只)"}
EXCEL_PERCENT_INT_COLS = {"产销率", "产销率(%)"}
EXCEL_PERCENT_TWO_DEC_COLS = {"产成率%", "产成率(%)", "调整后产成率(%)"}
TREND_MAX_FILL_COLOR = "FFC6EFCE"
TREND_MIN_FILL_COLOR = "FFFFEB9C"


def _build_excel_col_format_map(columns):
    out = {}
    for c in columns:
        name = str(c).strip()
        if name in EXCEL_INT_COLS:
            out[name] = "#,##0"
        elif name in EXCEL_TWO_DEC_COLS or name.endswith("产值(元/kg)"):
            out[name] = "0.00"
        elif name in EXCEL_PERCENT_INT_COLS:
            # 注意：值已是“百分数口径”（如 25 表示 25%），不能用 0%
            out[name] = '0"%"'
        elif (name in EXCEL_PERCENT_TWO_DEC_COLS) or ("%" in name):
            # 注意：值已是“百分数口径”（如 25 表示 25%），不能用 0%
            out[name] = '0.00"%"'
    return out


def _apply_excel_formats_by_header(ws, header_row, data_start_row, data_end_row, col_format_map):
    if ws is None or data_end_row < data_start_row or not col_format_map:
        return
    header_index = {}
    for col_idx in range(1, ws.max_column + 1):
        hv = ws.cell(row=header_row, column=col_idx).value
        if hv is None:
            continue
        header_index[str(hv).strip()] = col_idx
    for col_name, fmt in col_format_map.items():
        col_idx = header_index.get(str(col_name).strip())
        if not col_idx:
            continue
        for r in range(data_start_row, data_end_row + 1):
            cell = ws.cell(row=r, column=col_idx)
            if cell.value is None or isinstance(cell.value, str):
                continue
            cell.number_format = fmt


def _apply_excel_format_by_col_idx(ws, col_start, col_end, data_start_row, data_end_row, fmt):
    if ws is None or data_end_row < data_start_row:
        return
    for c in range(col_start, col_end + 1):
        for r in range(data_start_row, data_end_row + 1):
            cell = ws.cell(row=r, column=c)
            if cell.value is None or isinstance(cell.value, str):
                continue
            cell.number_format = fmt


def _apply_row_min_max_highlight(ws, col_start, col_end, data_start_row, data_end_row):
    if ws is None or data_end_row < data_start_row or col_end < col_start:
        return

    max_fill = PatternFill("solid", fgColor=TREND_MAX_FILL_COLOR)
    min_fill = PatternFill("solid", fgColor=TREND_MIN_FILL_COLOR)

    for row_idx in range(data_start_row, data_end_row + 1):
        numeric_cells = []
        for col_idx in range(col_start, col_end + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            value = cell.value
            if value is None or isinstance(value, (str, bool)):
                continue
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(numeric_value):
                continue
            numeric_cells.append((cell, numeric_value))

        if len(numeric_cells) < 2:
            continue

        values = [v for _, v in numeric_cells]
        max_value = max(values)
        min_value = min(values)
        if np.isclose(max_value, min_value, rtol=0.0, atol=1e-12):
            continue

        for cell, numeric_value in numeric_cells:
            if np.isclose(numeric_value, max_value, rtol=0.0, atol=1e-12):
                cell.fill = max_fill
            elif np.isclose(numeric_value, min_value, rtol=0.0, atol=1e-12):
                cell.fill = min_fill


def _center_trend_dash_cells(ws, col_start, col_end, data_start_row, data_end_row):
    if ws is None or data_end_row < data_start_row or col_end < col_start:
        return

    center = Alignment(horizontal="center", vertical="center")
    for row_idx in range(data_start_row, data_end_row + 1):
        for col_idx in range(col_start, col_end + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            if str(cell.value).strip() in {"—", "-"}:
                cell.alignment = center


def _add_trend_month_cumulative(df, month_cumulative, value_col):
    if df is None or getattr(df, "empty", True):
        return df

    out = df.copy()
    out.insert(1, "月累计", np.nan)
    if (
        month_cumulative is None
        or getattr(month_cumulative, "empty", True)
        or "项目" not in month_cumulative.columns
        or value_col not in month_cumulative.columns
    ):
        return out

    project_col = out.columns[0]
    values = month_cumulative[["项目", value_col]].copy()
    values["项目"] = values["项目"].astype(str).str.strip()
    values[value_col] = pd.to_numeric(values[value_col], errors="coerce")
    value_map = values.drop_duplicates("项目", keep="last").set_index("项目")[value_col]
    out["月累计"] = out[project_col].astype(str).str.strip().map(value_map)
    return out


def _build_trend_slaughter(day_dates, df_lw):
    dates = pd.DatetimeIndex(day_dates).normalize()
    columns = ["屠宰情况", "月累计", *(f"{d.month}月{d.day}日" for d in dates)]
    labels = ["屠宰量（万只）", "均重（kg/只）"]
    # 导出行同时包含数值和缺失占位符，避免 pandas 推断为纯字符串列。
    rows = pd.DataFrame("—", index=range(len(labels)), columns=columns, dtype=object)
    rows.iloc[:, 0] = labels
    required = ["日期", "交鸡量", "毛鸡净重(kg)"]
    if df_lw is not None and set(required).issubset(df_lw.columns):
        weights = df_lw[required].copy()
        weights["日期"] = pd.to_datetime(weights["日期"], errors="coerce").dt.normalize()
        for col in required[1:]:
            weights[col] = pd.to_numeric(weights[col], errors="coerce")
        daily = weights.groupby("日期")[required[1:]].sum(min_count=1).reindex(dates)
        counts = daily["交鸡量"].where(daily["交鸡量"] > 0)
        net_weights = daily["毛鸡净重(kg)"].where(daily["毛鸡净重(kg)"] > 0)
        averages = net_weights.div(counts)
        for day, count, average in zip(dates, counts, averages):
            col = f"{day.month}月{day.day}日"
            if pd.notna(count):
                rows.at[0, col] = count / 10000
            if pd.notna(average):
                rows.at[1, col] = average
        month_count = counts.sum(min_count=1)
        if pd.notna(month_count):
            rows.at[0, "月累计"] = month_count / 10000
        # 有生产记录的日期需要同时具备有效只数和净重，累计均重才有可比口径。
        recorded = daily.notna().any(axis=1)
        if recorded.any() and averages.loc[recorded].notna().all():
            rows.at[1, "月累计"] = net_weights.sum() / month_count
    return rows


def _write_month_trend_sheet(writer, trend_slaughter, trend_price, trend_rate):
    sheet_name = "本月趋势"
    start_row = 0
    sections = (
        (trend_price, "0.00"),
        (trend_rate, '0.00"%"'),
    )
    for frame, number_format in sections:
        if frame.empty:
            continue
        metrics = trend_slaughter.rename(columns={"屠宰情况": frame.columns[0]})
        section = pd.concat([metrics, frame], ignore_index=True)
        section.to_excel(writer, sheet_name=sheet_name, index=False, startrow=start_row)
        ws = writer.sheets[sheet_name]
        ws.column_dimensions["A"].width = 21
        first_metric_row = start_row + 2
        first_data_row = first_metric_row + len(metrics)
        last_data_row = start_row + 1 + len(section)
        _apply_excel_format_by_col_idx(ws, 2, len(frame.columns), first_metric_row, first_data_row - 1, "0.00")
        _apply_excel_format_by_col_idx(ws, 2, len(frame.columns), first_data_row, last_data_row, number_format)
        _apply_row_min_max_highlight(ws, 3, len(frame.columns), first_data_row, last_data_row)
        _center_trend_dash_cells(ws, 2, len(frame.columns), first_metric_row, first_data_row - 1)
        _center_trend_dash_cells(ws, 3, len(frame.columns), first_data_row, last_data_row)
        start_row += len(section) + 2


def _write_month_trend_chart(writer, trend_slaughter, trend_price):
    ws = writer.book.create_sheet("本月趋势_折线图")
    if trend_slaughter.empty or trend_price.empty:
        ws["A1"] = "本期无可绘制的产值和均重数据"
        return

    totals = trend_price.loc[trend_price.iloc[:, 0].eq("总计")].reindex(columns=trend_slaughter.columns[2:])
    points = []
    for day in trend_slaughter.columns[2:]:
        count = pd.to_numeric(trend_slaughter.at[0, day], errors="coerce")
        if not np.isfinite(count) or count <= 0:
            continue
        price = pd.to_numeric(totals.iloc[0][day], errors="coerce") if not totals.empty else np.nan
        weight = pd.to_numeric(trend_slaughter.at[1, day], errors="coerce")
        points.append((day, float(price) if np.isfinite(price) else None, float(weight) if np.isfinite(weight) else None))
    if not any(price is not None or weight is not None for _, price, weight in points):
        ws["A1"] = "本期无可绘制的产值和均重数据"
        return

    # 图下使用 Excel 原生数据表，隐藏同页的图表源数据行。
    source_row = 36
    ws.cell(source_row, 1, "日期")
    ws.cell(source_row, 2, "产值（元/kg）")
    ws.cell(source_row, 3, "均重（kg/只）")
    for row, (day, price, weight) in enumerate(points, start=source_row + 1):
        ws.cell(row, 1, day)
        for col, value in enumerate((price, weight), start=2):
            ws.cell(row, col, value).number_format = "0.00"
    last_row = source_row + len(points)
    for row in range(source_row, last_row + 1):
        ws.row_dimensions[row].hidden = True

    category_ref = Reference(ws, min_col=1, min_row=source_row + 1, max_row=last_row)
    categories = AxDataSource(strRef=StrRef(
        f=str(category_ref),
        strCache=StrData(ptCount=len(points), pt=[StrVal(idx=i, v=day) for i, (day, _, _) in enumerate(points)]),
    ))
    price_chart = LineChart()
    weight_chart = LineChart()
    for col, chart, color in ((2, price_chart, "C44340"), (3, weight_chart, "4478B9")):
        chart.add_data(Reference(ws, min_col=col, min_row=source_row, max_row=last_row), titles_from_data=True)
        chart.series[0].cat = categories
        chart.series[0].smooth = False
        chart.series[0].graphicalProperties.line.solidFill = color
        chart.series[0].graphicalProperties.line.width = 28575
        chart.y_axis.delete = False
        chart.y_axis.numFmt = "0.00"
        chart.y_axis.tickLblPos = "nextTo"
        values = [point[col - 1] for point in points if point[col - 1] is not None]
        if len(values) < len(points) or len(points) == 1:
            chart.series[0].marker.symbol = "circle"
            chart.series[0].marker.size = 4
            chart.series[0].marker.graphicalProperties.solidFill = color
            chart.series[0].marker.graphicalProperties.line.solidFill = color
        if values:
            low, high = min(values), max(values)
            padding = max((high - low) * 0.15, 0.05)
            chart.y_axis.scaling.min = np.floor((low - padding) * 100) / 100
            chart.y_axis.scaling.max = np.ceil((high + padding) * 100) / 100
    price_chart.x_axis.axPos = "b"
    price_chart.x_axis.delete = False
    price_chart.y_axis.axPos = "l"
    price_chart.y_axis.crosses = "min"
    weight_chart.x_axis.axId = 20
    weight_chart.x_axis.crossAx = 200
    weight_chart.x_axis.axPos = "b"
    weight_chart.x_axis.delete = True
    weight_chart.y_axis.axId = 200
    weight_chart.y_axis.crossAx = 20
    weight_chart.y_axis.axPos = "r"
    weight_chart.y_axis.crosses = "max"
    weight_chart.y_axis.majorGridlines = None
    price_chart += weight_chart
    price_chart.legend = None
    price_chart.visible_cells_only = False
    price_chart.display_blanks = "gap"
    price_chart.width = max(29, 1.4 * len(points) + 8)
    price_chart.height = 15
    price_chart.plot_area.dTable = DataTable(
        showHorzBorder=True, showVertBorder=True, showOutline=True, showKeys=True,
    )
    ws.add_chart(price_chart, "A1")


def _get_valid_liveweight_days(df_lw):
    if df_lw is None or getattr(df_lw, "empty", True):
        return set()
    out = df_lw.copy()
    dcol = next((c for c in ["日期","交鸡日期","记帐日期","记账日期","凭证日期","过账日期"] if c in out.columns), None)
    wcol = next((c for c in ["毛鸡净重(kg)","毛鸡净重","净重","净重(kg)"] if c in out.columns), None)
    if not (dcol and wcol):
        return set()
    out = out[[dcol, wcol]].copy()
    out.columns = ["日期", "毛鸡净重(kg)"]
    out["日期"] = pd.to_datetime(out["日期"], errors="coerce").dt.normalize()
    out["毛鸡净重(kg)"] = pd.to_numeric(out["毛鸡净重(kg)"], errors="coerce")
    out = out.dropna(subset=["日期", "毛鸡净重(kg)"])
    if out.empty:
        return set()
    day_sum = out.groupby("日期", as_index=False)["毛鸡净重(kg)"].sum(min_count=1)
    return set(day_sum.loc[day_sum["毛鸡净重(kg)"] > 0, "日期"].tolist())


def _mark_trend_missing_liveweight_days(df, day_dates, df_lw):
    if df is None or getattr(df, "empty", True):
        return df
    out = df.copy()
    valid_days = _get_valid_liveweight_days(df_lw)
    if not valid_days:
        return out
    for idx, day in enumerate(day_dates, start=2):
        day_ts = pd.to_datetime(day, errors="coerce")
        if pd.isna(day_ts):
            continue
        if day_ts.normalize() in valid_days:
            continue
        if idx >= len(out.columns) + 1:
            continue
        col_name = out.columns[idx - 1]
        out[col_name] = out[col_name].astype(object)
        out.iloc[:, idx - 1] = "—"
    return out


def _get_or_create_writer_sheet(writer, sheet_name):
    ws = writer.sheets.get(sheet_name)
    if ws is not None:
        return ws
    book = writer.book
    if (
        len(book.sheetnames) == 1
        and book.sheetnames[0] == "Sheet"
        and book.active.max_row == 1
        and book.active.max_column == 1
        and book.active["A1"].value is None
    ):
        ws = book.active
        ws.title = sheet_name
    elif sheet_name in book.sheetnames:
        ws = book[sheet_name]
    else:
        ws = book.create_sheet(title=sheet_name)
    writer.sheets[sheet_name] = ws
    return ws


def _write_core_summary_excel_section(writer, sheet_name, start_row, df_sec, title):
    ws = _get_or_create_writer_sheet(writer, sheet_name)
    title_row = start_row + 1
    header_top_row = start_row + 2
    header_bottom_row = start_row + 3
    data_start_row = start_row + 4

    thin = Side(style="thin", color="000000")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_font = Font(bold=True)
    title_font = Font(bold=True, color="FFFFFF")
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    title_fill = PatternFill("solid", fgColor="4F81BD")

    last_col = 13
    ws.merge_cells(start_row=title_row, start_column=1, end_row=title_row, end_column=last_col)
    title_cell = ws.cell(row=title_row, column=1, value=title)
    title_cell.font = title_font
    title_cell.fill = title_fill
    title_cell.alignment = center
    title_cell.border = border
    for col_idx in range(2, last_col + 1):
        c = ws.cell(row=title_row, column=col_idx)
        c.fill = title_fill
        c.border = border

    header_cells = {
        (header_top_row, 1): "日期",
        (header_top_row, 2): "产成率(%)",
        (header_top_row, 5): "产值(元/kg)",
        (header_top_row, 8): "屠宰加工\n产量\n(吨)",
        (header_top_row, 9): "外采加工\n产量\n(吨)",
        (header_top_row, 10): "销量\n(吨)",
        (header_top_row, 11): "产销率\n(%)",
        (header_top_row, 12): "宰鸡量\n(千只)",
        (header_top_row, 13): "均重\n(kg/只)",
        (header_bottom_row, 2): "主产品",
        (header_bottom_row, 3): "副产品",
        (header_bottom_row, 4): "总计",
        (header_bottom_row, 5): "主产品",
        (header_bottom_row, 6): "副产品",
        (header_bottom_row, 7): "总计",
    }
    for (row_idx, col_idx), value in header_cells.items():
        cell = ws.cell(row=row_idx, column=col_idx, value=value)
        cell.font = header_font
        cell.alignment = center
        cell.border = border

    merges = [
        (header_top_row, 1, header_bottom_row, 1),
        (header_top_row, 2, header_top_row, 4),
        (header_top_row, 5, header_top_row, 7),
        (header_top_row, 8, header_bottom_row, 8),
        (header_top_row, 9, header_bottom_row, 9),
        (header_top_row, 10, header_bottom_row, 10),
        (header_top_row, 11, header_bottom_row, 11),
        (header_top_row, 12, header_bottom_row, 12),
        (header_top_row, 13, header_bottom_row, 13),
    ]
    for r1, c1, r2, c2 in merges:
        ws.merge_cells(start_row=r1, start_column=c1, end_row=r2, end_column=c2)
        merged_cell = ws.cell(row=r1, column=c1)
        merged_cell.font = header_font
        merged_cell.alignment = center
        merged_cell.border = border

    col_specs = [
        ("日期", 14, None),
        ("主产品产成率(%)", 10, '0.00"%"'),
        ("副产品产成率(%)", 10, '0.00"%"'),
        ("产成率(%)", 10, '0.00"%"'),
        ("主产品产值(元/kg)", 10, "0.00"),
        ("副产品产值(元/kg)", 10, "0.00"),
        ("产值(元/kg)", 10, "0.00"),
        ("屠宰加工产量(吨)", 12, "0.00"),
        ("外采加工产量(吨)", 12, "0.00"),
        ("销量(吨)", 12, "0.00"),
        ("产销率(%)", 10, '0.00"%"'),
        ("宰鸡量(千只)", 12, "0.00"),
        ("均重(kg/只)", 12, "0.00"),
    ]

    ws.row_dimensions[header_top_row].height = 22
    ws.row_dimensions[header_bottom_row].height = 22
    for col_idx, (_, width, _) in enumerate(col_specs, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    for row_offset, (_, row) in enumerate(df_sec.iterrows()):
        excel_row = data_start_row + row_offset
        for col_idx, (src_col, _, fmt) in enumerate(col_specs, start=1):
            value = row.get(src_col)
            if pd.isna(value):
                value = None
            cell = ws.cell(row=excel_row, column=col_idx, value=value)
            cell.alignment = center
            cell.border = border
            if fmt and value is not None and not isinstance(value, str):
                cell.number_format = fmt

    return len(df_sec) + 4


@st.cache_resource(show_spinner=False)
def read_all_sheets(uploaded):
    if uploaded is None:
        return None
    if isinstance(uploaded, SheetBundle):
        return uploaded
    return _load_excel(uploaded)
# ===== 读取产量（按日按物料号） =====
def read_qty_per_code_per_day(xls):
    empty = pd.DataFrame(columns=["日期","物料号","产量(kg)"])
    if xls is None:
        return empty

    target_sheet = None
    sheet_names = _get_sheet_names(xls)
    if "产量" in sheet_names:
        target_sheet = "产量"
    else:
        for name in sheet_names:
            name_str = str(name)
            if any(key in name_str for key in ("产量", "生产", "产出")):
                target_sheet = name
                break

    if target_sheet is None:
        try:
            sheets_preview = ", ".join(map(str, sheet_names[:5]))
        except Exception:
            sheets_preview = ""
        st.warning(f"主数据未找到名为“产量”的工作表（当前工作表：{sheets_preview}...），请确认上传的文件。")
        return empty

    df = _read_sheet_df(xls, target_sheet)
    if df is None:
        return empty
    df.columns = [str(c).strip() for c in df.columns]
    dcol = _pick_col(df.columns, ["日期","记帐日期","记账日期","凭证日期","过账日期","单据日期"])
    ccol = _pick_code_col(df)
    qcol = _pick_col(df.columns, ["数量(kg)","数量","净重","净重KG","净重 KG","重量","重量(kg)","KG","kg"])
    if not (dcol and ccol and qcol):
        st.warning("“产量”工作表缺少“日期/物料/数量(kg)”列，无法生成总览。")
        return empty
    out = pd.DataFrame({
        "日期": pd.to_datetime(df[dcol], errors="coerce").dt.normalize(),
        "物料号": df[ccol].astype(str).str.strip(),
        "产量(kg)": pd.to_numeric(df[qcol], errors="coerce")
    }).dropna(subset=["日期","物料号","产量(kg)"])
    return out.groupby(["日期","物料号"], as_index=False)["产量(kg)"].sum()


def _repair_mojibake_text(value):
    """兼容部分 SAP 导出表头被按 Latin-1/GBK 错读后的乱码列名。"""
    s = str(value).strip()
    if not s:
        return s
    try:
        repaired = s.encode("latin1").decode("gbk")
        if any("\u4e00" <= ch <= "\u9fff" for ch in repaired):
            return repaired.strip()
    except Exception:
        pass
    return s


def _pick_col_repaired(df, cands):
    """按原列名或修复乱码后的列名匹配候选列，返回原始列名。"""
    if df is None or not hasattr(df, "columns"):
        return None
    cand_set = {str(c).strip() for c in cands}
    for col in df.columns:
        raw = str(col).strip()
        fixed = _repair_mojibake_text(raw)
        if raw in cand_set or fixed in cand_set:
            return col
    return None


def _parse_any_date_series(series):
    s = series.astype(str).str.strip()
    s = s.replace({"0000.00.00": np.nan, "0000-00-00": np.nan, "nan": np.nan, "NaT": np.nan})
    s = s.str.replace(".", "-", regex=False)
    return pd.to_datetime(s, errors="coerce").dt.normalize()


@st.cache_data(show_spinner=False)
def read_external_processing_qty(uploaded):
    """
    读取“外采加工产量”文件，仅用于核心指标的产销率分母与“外采加工产量(吨)”展示。

    支持两类表：
    1) 外采成品量：物料号/短文本/收货日期/收货数量
    2) 产量同格式：物料/物料号 + 日期/记账日期 + 数量/产量
    """
    empty = pd.DataFrame(columns=["日期", "外采加工产量(kg)"])
    if uploaded is None or (isinstance(uploaded, list) and len(uploaded) == 0):
        return empty
    uploads = uploaded if isinstance(uploaded, list) else [uploaded]
    frames = []
    for up in uploads:
        xls = _load_excel(up)
        if xls is None:
            continue
        for sh in _get_sheet_names(xls):
            df = _read_sheet_df(xls, sh)
            if df is None or df.empty:
                continue
            df = df.copy()
            df.columns = [str(c).strip() for c in df.columns]

            # 优先识别“外采成品量”口径；否则按“产量”同格式读取。
            dcol = _pick_col_repaired(df, ["收货日期", "日期", "记帐日期", "记账日期", "凭证日期", "过账日期", "单据日期", "输入日期"])
            qcol = _pick_col_repaired(df, ["收货数量", "数量(kg)", "数量", "产量(kg)", "产量", "净重", "净重KG", "净重 KG", "重量", "重量(kg)", "KG", "kg"])
            ccol = _pick_col_repaired(df, ["物料号", "物料", "物料编码", "物料编号", "物料代码", "Material"])
            if not (dcol and qcol):
                continue

            tmp = pd.DataFrame({
                "日期": _parse_any_date_series(df[dcol]),
                "外采加工产量(kg)": pd.to_numeric(df[qcol], errors="coerce"),
            })
            if ccol:
                tmp["物料号"] = _normalize_key_text(df[ccol])
                tmp = tmp[tmp["物料号"].astype(str).str.strip().ne("")]
            tmp = tmp.dropna(subset=["日期", "外采加工产量(kg)"])
            if not tmp.empty:
                frames.append(tmp[["日期", "外采加工产量(kg)"]])

    if not frames:
        return empty
    out = pd.concat(frames, ignore_index=True)
    return out.groupby("日期", as_index=False)["外采加工产量(kg)"].sum(min_count=1)

# ===== BOM 映射（含胸类细分与别名宽匹配） =====
@st.cache_data(show_spinner=False)
def read_bom_mapping(uploaded):
    code2major = {}
    code2desc = {}
    if uploaded is None: 
        return {}, {}
    xls = _load_excel(uploaded)
    if xls is None: 
        return {}, {}
    def canon_major(text: str) -> str:
        if not isinstance(text, str): return ""
        t = text.strip().replace(" ", "")
        if "胸" in t: return "胸类"
        if "腿" in t: return "腿类"
        if ("里肌" in t) or ("里脊" in t) or ("里脇" in t): return "里肌类"
        if "翅" in t: return "翅类"
        if "整鸡" in t: return "整鸡类"
        if "骨架" in t: return "骨架类"
        if ("鸡爪" in t) or (t.endswith("爪")) or ("爪" in t): return "爪类"
        if ("鸡肝" in t) or ("肝" in t and "鸡" in t): return "鸡肝类"
        if ("鸡心" in t) or ("心" in t and "鸡" in t): return "鸡心类"
        if ("脖" in t) or ("鸡脖" in t): return "脖类"
        if ("鸡头" in t) or ("头" in t and "鸡" in t): return "鸡头类"
        if ("鸡胗" in t) or ("鸡肫" in t) or (t in ["胗","胗类"]) or ("胗" in t): return "鸡胗类"
        if "油" in t: return "油类"
        if "下料" in t: return "下料类"
        if "内脏" in t: return "其他内脏"
        return t
    def _parse(df):
        cols = [str(c).strip() for c in df.columns]
        code_cands = [c for c in cols if any(k in c for k in ["物料号","物料编码","物料编号","物料代码","编码","代码","Material","物料"])]
        code_col = None
        if code_cands:
            # 同名语义列并存时，优先选择“更像编码”的列
            best_score = -1.0
            for c in code_cands:
                score = _is_code_like_series(df[c].head(5000))
                if score > best_score:
                    code_col = c
                    best_score = score
        maj_col  = next((c for c in cols if any(k in c for k in ["外部物料组描述","物料组描述","部位","部位大类","类别","大类","分类"])), None)
        sub_col  = next((c for c in cols if any(k in c for k in ["子类","二级","小类","品类","部位描述"])), None)
        desc_col = next((c for c in cols if (c not in {maj_col, sub_col}) and any(k in c for k in ["物料描述","长文本","描述","物料名称","品名","名称"])), None)
        if (code_col is None) or (maj_col is None): return
        use_cols = [code_col, maj_col]
        if sub_col: use_cols.append(sub_col)
        if desc_col: use_cols.append(desc_col)
        tmp = df[use_cols].dropna(subset=[code_col, maj_col]).copy()
        tmp[code_col] = normalize_code(tmp[code_col])
        tmp[maj_col]  = tmp[maj_col].astype(str).map(canon_major)
        for _, r in tmp.iterrows():
            code = str(r[code_col]).strip(); maj = str(r[maj_col]).strip()
            if not code or not maj: continue
            final_major = "胸类-胸皮" if (maj=="胸类" and ("胸皮" in str(r.get(sub_col,"")).replace(" ", ""))) else ("胸类-胸" if maj=="胸类" else maj)
            code2major[code] = final_major
            if desc_col:
                desc = str(r.get(desc_col, "")).strip()
                if desc:
                    code2desc[code] = desc
    try:
        for s in _get_sheet_names(xls):
            df = _read_sheet_df(xls, s)
            if df is not None:
                _parse(df)
    except Exception:
        pass
    # 强制归类（你的固定清单）
    def _force_put(codes, major):
        for v in normalize_code(codes):
            code2major[v] = major
    _force_put(["ABF0100322058","ABF0100493650","ABF0600493638","ADF0100320110","ADF0100323640","ADF0600493600"], "油类")
    _force_put(["ABO0900945618","ABZ0600493658"], "下料类")
    # 胸类-胸皮 强制映射
    _force_put(["ABB0700210118","ADB0700212840","ABB0700380618","ABB0700493610","ABB0700493638","ABB0900493611",
        "ADB0700000008","ADB0700000018","ADB0700000048","ADB0700000058","ADB0700380610","ADB0900945610",
        "ADB0900493620","ABB0700491610"
    ], "胸类-胸皮")
    _force_put(["ABO0100493640","ABO0100493658","ABO0300210118","ABO0300211658","ABO0300493658",
                "ABO0800493648","ABZ0400723608","ADO0100210100","ADO0100380600","ADO0300210100",
                "ADO0300380600","ADO1500945610"], "其他内脏")
    return code2major, code2desc

# ===== 构建“原始”当日代码单价（销量 & 转调理/调拨宫） =====

def build_daily_code_price_raw(xls):
    sheets = _get_sheet_names(xls)
    if not sheets:
        return pd.DataFrame(columns=["日期","物料号","综合单价","金额","数量"])
    # --- 分别采集 销售 与 转调/调拨 两类来源 ---
    sale_frames = []
    trans_frames = []
    apply_bb_special = _is_bb_context(xls)

    for sh in sheets:
        df = _read_sheet_df(xls, sh)
        if df is None:
            continue
        df.columns = [str(c).strip() for c in df.columns]

        # 公共列定位
        dcol = _pick_col(df.columns, _DATE_CANDS)
        ccol = _pick_code_col(df)
        if not (dcol and ccol):
            continue

        if sh in _SALES_SHEETS:
            tmp = _aggregate_sales_rows(df, apply_bb_special=apply_bb_special)
            if not tmp.empty:
                sale_frames.append(tmp)

        elif sh in _TRANSFER_SHEETS:
            if apply_bb_special:
                df = _adjust_bb_20261209_price_rows(df, transfer=True)
            ext = _pick_col(df.columns, _EXTAMT_CANDS)  # 本币中的外部金额/本位币金额
            qty = _pick_col(df.columns, _QTY_CANDS2)    # 数量(kg)/净重
            if not (ext and qty): 
                continue
            tmp = pd.DataFrame({
                "日期": pd.to_datetime(df[dcol], errors="coerce").dt.normalize(),
                "物料号": df[ccol].astype(str).str.strip(),
                "转调金额_含税": pd.to_numeric(df[ext], errors="coerce") * 1.09,
                "转调数量": pd.to_numeric(df[qty], errors="coerce")
            }).dropna(subset=["日期","物料号"])
            if not tmp.empty:
                trans_frames.append(tmp.groupby(["日期","物料号"], as_index=False)[["转调金额_含税","转调数量"]].sum())

    # 合并销售与转调/调拨
    if not sale_frames and not trans_frames:
        return pd.DataFrame(columns=["日期","物料号","综合单价","金额","数量"])

    sale  = pd.concat(sale_frames,  ignore_index=True) if sale_frames  else pd.DataFrame(columns=["日期","物料号","销售金额","销售净重"])
    trans = pd.concat(trans_frames, ignore_index=True) if trans_frames else pd.DataFrame(columns=["日期","物料号","转调金额_含税","转调数量"])

    comb = sale.merge(trans, on=["日期","物料号"], how="outer")

    # 统一优先级：能加则加；两边都空则 NaN
    has_any = comb[["销售金额","销售净重","转调金额_含税","转调数量"]].notna().any(axis=1)

    # 转调金额/数量改为使用绝对值参与合计
    trans_amt_abs = comb["转调金额_含税"].abs()
    trans_qty_abs = comb["转调数量"].abs()

    comb["金额"] = np.where(
        has_any,
        comb["销售金额"].fillna(0) + trans_amt_abs.fillna(0),
        np.nan
    )
    comb["数量"] = np.where(
        has_any,
        comb["销售净重"].fillna(0) + trans_qty_abs.fillna(0),
        np.nan
    )

    comb = comb[["日期","物料号","金额","数量","销售金额","销售净重"]]
    comb = comb.groupby(["日期","物料号"], as_index=False)[["金额","数量","销售金额","销售净重"]].sum(min_count=1)
    # 对指定物料号的金额统一乘 1.09（数量不变）；销量口径金额同样乘以系数，便于负价回落时保持口径一致
    if 'tax_factor_for_code' in globals():
        comb["金额"] = comb["金额"] * comb["物料号"].apply(tax_factor_for_code)
        comb["销售金额"] = comb["销售金额"] * comb["物料号"].apply(tax_factor_for_code)

    # 数量允许为负；仅数量==0/NaN 时置 NaN 避免除零
    qty = comb["数量"].replace(0, np.nan)
    comb["综合单价"] = comb["金额"] / qty

    # 负价回落：若合并价为负，改用“销量表口径”的单价（销售金额/销售净重，不含转调）
    sale_qty = comb["销售净重"].replace(0, np.nan)
    comb["_销售单价_only"] = comb["销售金额"] / sale_qty
    neg_mask = comb["综合单价"] < 0
    comb.loc[neg_mask, "综合单价"] = comb.loc[neg_mask, "_销售单价_only"]

    return comb[["日期","物料号","金额","数量","综合单价"]]


def build_daily_total_qty(xls):
    """
    用于总计销量口径：销售净重按日汇总 + 转调数量按日汇总后取绝对值。
    蚌埠另保留带符号的转调理净量，供累计销量按统计期间抵消。
    """
    import pandas as pd, numpy as np
    sheets = _get_sheet_names(xls)
    if not sheets:
        return pd.DataFrame(columns=["日期","总销量(kg)"])
    sale_frames = []
    trans_frames = []
    apply_bb_special = _is_bb_context(xls)
    for sh in sheets:
        df = _read_sheet_df(xls, sh)
        if df is None:
            continue
        df.columns = [str(c).strip() for c in df.columns]
        dcol = _pick_col(df.columns, _DATE_CANDS)
        if not dcol:
            continue
        if sh in _SALES_SHEETS:
            tmp = _aggregate_sales_rows(df, apply_bb_special=apply_bb_special)
            if not tmp.empty:
                sale_frames.append(tmp.groupby(["日期"], as_index=False)["销售净重"].sum(min_count=1))
        elif sh in _TRANSFER_SHEETS:
            qty = _pick_col(df.columns, _QTY_CANDS2)
            if not qty:
                continue
            tmp = pd.DataFrame({
                "日期": pd.to_datetime(df[dcol], errors="coerce").dt.normalize(),
                "转调数量": pd.to_numeric(df[qty], errors="coerce")
            }).dropna(subset=["日期"])
            if not tmp.empty:
                daily_trans = tmp.groupby(["日期"], as_index=False)["转调数量"].sum()
                if apply_bb_special and sh in ("销量-转调理品原料", "销量-生肉转调理品原料"):
                    daily_trans["转调理净量(kg)"] = daily_trans["转调数量"]
                trans_frames.append(daily_trans)
    sale = pd.concat(sale_frames, ignore_index=True) if sale_frames else pd.DataFrame(columns=["日期","销售净重"])
    trans = pd.concat(trans_frames, ignore_index=True) if trans_frames else pd.DataFrame(columns=["日期","转调数量"])
    out = sale.merge(trans, on="日期", how="outer")
    out["销售净重"] = pd.to_numeric(out["销售净重"], errors="coerce")
    out["转调数量"] = pd.to_numeric(out["转调数量"], errors="coerce")
    out["总销量(kg)"] = out["销售净重"].fillna(0) + out["转调数量"].abs().fillna(0)
    columns = ["日期", "总销量(kg)"]
    if "转调理净量(kg)" in out.columns:
        columns.append("转调理净量(kg)")
    return out[columns]


def _total_sales_for_period(daily_totals, start, end):
    if daily_totals is None or daily_totals.empty:
        return np.nan
    period = daily_totals.loc[daily_totals["日期"].between(start, end)]
    total = pd.to_numeric(period["总销量(kg)"], errors="coerce").sum(min_count=1)
    if start != end and "转调理净量(kg)" in period.columns:
        transfer = period["转调理净量(kg)"]
        # 仅替换蚌埠转调理的累计贡献，单日仍按原口径。
        total += abs(transfer.sum()) - transfer.abs().sum()
    return total


def fill_price_code_month_avg(pr_raw, qty, code2major, manual_month=None, xls=None):
    """

    """
    import pandas as _pd
    import numpy as _np

    if pr_raw is None or pr_raw.empty or qty is None or qty.empty:
        return _pd.DataFrame(columns=["日期","物料号","综合单价_filled"])

    # 标准化
    pr = pr_raw.copy()
    pr["日期"] = _pd.to_datetime(pr["日期"], errors="coerce").dt.normalize()
    qty2 = qty.copy()
    qty2["日期"] = _pd.to_datetime(qty2["日期"], errors="coerce").dt.normalize()

    # 需要产出价格的 (日期, 物料号)
    need = qty2[["日期","物料号"]].drop_duplicates()
    need["月"] = need["日期"].dt.to_period("M")

    # 当日已有价（综合单价）
    pr["月"] = pr["日期"].dt.to_period("M")
    pr_day = pr[["日期","物料号","月","综合单价","金额","数量"]].copy()

    # 先左连当日实价
    out0 = need.merge(pr_day[["日期","物料号","月","综合单价"]], on=["日期","物料号","月"], how="left")

    # 已取消前瞻定价：缺价不再看 D+1/D+2，直接走历史加权，若仍无价则保持缺价

    # === 本月月均价回填（MTD）：月初到“当日”累计金额/累计数量 ===
    daily = (pr_day.groupby(["物料号", "月", "日期"], as_index=False)
                  .agg(金额=("金额", "sum"), 数量=("数量", "sum")))
    daily["金额"] = _pd.to_numeric(daily["金额"], errors="coerce").fillna(0.0)
    daily["数量"] = _pd.to_numeric(daily["数量"], errors="coerce").fillna(0.0)
    daily = daily.sort_values(["物料号", "月", "日期"])
    daily["金额累计"] = daily.groupby(["物料号", "月"])["金额"].cumsum()
    daily["数量累计"] = daily.groupby(["物料号", "月"])["数量"].cumsum()
    daily["综合单价_filled"] = _np.where(
        daily["数量累计"] != 0,
        daily["金额累计"] / daily["数量累计"],
        _np.nan
    )
    # 将“有价格日”的累计均价，向后匹配到该物料该月的每个需求日（<=当日最近一条）
    need_key = need[["日期", "物料号", "月"]].drop_duplicates().copy()
    fill_key = daily[["日期", "物料号", "月", "综合单价_filled"]].copy()
    if not fill_key.empty:
        parts = []
        for (code, mon), lk in need_key.groupby(["物料号", "月"], sort=False):
            rk = fill_key[(fill_key["物料号"] == code) & (fill_key["月"] == mon)].copy()
            lk = lk.sort_values("日期")
            rk = rk.sort_values("日期")
            if rk.empty:
                lk["综合单价_filled"] = _np.nan
                parts.append(lk)
                continue
            mk = _pd.merge_asof(
                lk,
                rk[["日期", "综合单价_filled"]],
                on="日期",
                direction="backward",
                allow_exact_matches=True,
            )
            parts.append(mk)
        code_filled = _pd.concat(parts, ignore_index=True) if parts else need_key.assign(综合单价_filled=_np.nan)
    else:
        code_filled = need_key.copy()
        code_filled["综合单价_filled"] = _np.nan

    if xls is not None and _is_bb_context(xls):
        bb_special_fill = _build_bb_special_mtd_fill(xls, need_key)
        if bb_special_fill is not None and not getattr(bb_special_fill, "empty", True):
            code_filled = code_filled.merge(
                bb_special_fill.rename(columns={"bb_special_price": "_bb_special_price"}),
                on=["日期", "物料号", "月"],
                how="left"
            )
            code_filled["综合单价_filled"] = code_filled["_bb_special_price"].where(
                code_filled["_bb_special_price"].notna(),
                code_filled["综合单价_filled"]
            )
            code_filled.drop(columns=["_bb_special_price"], inplace=True, errors="ignore")

    out = out0.merge(code_filled, on=["日期", "物料号", "月"], how="left")
    out["综合单价_filled"] = out["综合单价"].where(out["综合单价"].notna(), out["综合单价_filled"])

    if manual_month is not None and not getattr(manual_month, 'empty', True):
        mm = manual_month.copy()
        mm['物料号'] = mm['物料号'].astype(str).str.strip()
        out = out.merge(mm.rename(columns={'手工单价':'_手工单价'}), on='物料号', how='left')
        out['综合单价_filled'] = out['综合单价_filled'].where(out['综合单价_filled'].notna(), out['_手工单价'])
        if '_手工单价' in out.columns:
            out.drop(columns=['_手工单价'], inplace=True)

    return out[["日期","物料号","综合单价_filled"]]


def build_chest_cartilage_price_by_date(pr_raw, dates, manual_month=None, xls=None, chest_codes=None):
    import pandas as _pd
    import numpy as _np

    if dates is None:
        return _pd.DataFrame(columns=["日期", "物料号", "胸软骨单价"])
    date_s = _pd.to_datetime(_pd.Series(list(dates)), errors="coerce").dt.normalize().dropna().drop_duplicates()
    if date_s.empty:
        return _pd.DataFrame(columns=["日期", "物料号", "胸软骨单价"])

    code_s = _pd.Series(chest_codes if chest_codes is not None else [CHEST_CARTILAGE_CODE], dtype="object").astype(str).str.strip()
    code_s = code_s[code_s != ""].drop_duplicates()
    if code_s.empty:
        code_s = _pd.Series([CHEST_CARTILAGE_CODE])
    need = (
        _pd.MultiIndex.from_product([date_s, code_s], names=["日期", "物料号"])
        .to_frame(index=False)
    )
    price = need.copy()
    price["胸软骨单价"] = _np.nan

    if pr_raw is not None and not getattr(pr_raw, "empty", True):
        filled = fill_price_code_month_avg(pr_raw, need, {}, manual_month, xls=xls)
        if filled is not None and not getattr(filled, "empty", True):
            filled = filled.rename(columns={"综合单价_filled": "胸软骨单价"})
            price = price.drop(columns=["胸软骨单价"], errors="ignore").merge(
                filled[["日期", "物料号", "胸软骨单价"]],
                on=["日期", "物料号"],
                how="left",
            )

    if manual_month is not None and not getattr(manual_month, "empty", True):
        mm = manual_month.copy()
        if "物料号" in mm.columns and "手工单价" in mm.columns:
            mm["物料号"] = mm["物料号"].astype(str).str.strip()
            manual_price = mm[["物料号", "手工单价"]].copy()
            manual_price["手工单价"] = _pd.to_numeric(manual_price["手工单价"], errors="coerce")
            manual_price = manual_price.dropna(subset=["物料号", "手工单价"]).drop_duplicates("物料号", keep="last")
            if not manual_price.empty:
                price = price.merge(
                    manual_price.rename(columns={"手工单价": "_手工单价"}),
                    on="物料号",
                    how="left",
                )
                price["胸软骨单价"] = price["胸软骨单价"].where(
                    price["胸软骨单价"].notna(),
                    price["_手工单价"],
                )
                price = price.drop(columns=["_手工单价"], errors="ignore")

    return price[["日期", "物料号", "胸软骨单价"]]


def _liveweight_by_date(df_lw):
    import pandas as _pd
    if df_lw is None or getattr(df_lw, "empty", True):
        return _pd.DataFrame(columns=["日期", "毛鸡净重(kg)"])
    dcol = next((c for c in ["日期", "交鸡日期", "记帐日期", "记账日期", "凭证日期", "过账日期"] if c in df_lw.columns), None)
    vcol = next((c for c in ["毛鸡净重(kg)", "毛鸡净重", "净重", "净重(kg)"] if c in df_lw.columns), None)
    if not dcol or not vcol:
        return _pd.DataFrame(columns=["日期", "毛鸡净重(kg)"])
    out = df_lw[[dcol, vcol]].copy()
    out.columns = ["日期", "毛鸡净重(kg)"]
    out["日期"] = _pd.to_datetime(out["日期"], errors="coerce").dt.normalize()
    out["毛鸡净重(kg)"] = _pd.to_numeric(out["毛鸡净重(kg)"], errors="coerce")
    out = out.dropna(subset=["日期", "毛鸡净重(kg)"])
    if out.empty:
        return _pd.DataFrame(columns=["日期", "毛鸡净重(kg)"])
    return out.groupby("日期", as_index=False)["毛鸡净重(kg)"].sum()


def apply_chest_cartilage_structure_restoration(
    m_split,
    m_code_daily,
    chest_cartilage_rules,
    df_lw,
    chest_price_daily,
):
    import pandas as _pd
    import numpy as _np

    base_cols = ["日期", "项目", "物料号", "产量(kg)", "含税金额"]
    cols = base_cols + CHEST_RESTORE_META_COLS
    if m_split is None or getattr(m_split, "empty", True):
        return _pd.DataFrame(columns=cols)
    if chest_cartilage_rules is None or getattr(chest_cartilage_rules, "empty", True):
        return m_split.copy()
    if m_code_daily is None or getattr(m_code_daily, "empty", True):
        return m_split.copy()

    rules = chest_cartilage_rules.copy()
    ratio_col = "胸软骨占比" if "胸软骨占比" in rules.columns else "胸软骨标准产成率"
    if "物料号" not in rules.columns or ratio_col not in rules.columns:
        return m_split.copy()
    rules["物料号"] = rules["物料号"].astype(str).str.strip()
    for col in ["脖子占比", "里肌占比", "胸软骨占比", "骨架占比", ratio_col]:
        if col not in rules.columns:
            rules[col] = 0.0
        rules[col] = _pd.to_numeric(rules[col], errors="coerce").fillna(0.0)
    if ratio_col != "胸软骨占比":
        rules["胸软骨占比"] = rules[ratio_col]
    if "来源" not in rules.columns:
        rules["来源"] = ""
    rules["胸软骨物料号"] = rules["来源"].apply(chest_cartilage_code_for_source)
    rules = rules.dropna(subset=["物料号", ratio_col])
    rules = rules[rules["胸软骨占比"] > 0]
    missing_bone = (rules["骨架占比"] <= 0) & (
        rules["脖子占比"] + rules["里肌占比"] + rules["胸软骨占比"] < 1.0
    )
    rules.loc[missing_bone, "骨架占比"] = (
        1.0
        - rules.loc[missing_bone, "脖子占比"]
        - rules.loc[missing_bone, "里肌占比"]
        - rules.loc[missing_bone, "胸软骨占比"]
    )
    if rules.empty:
        return m_split.copy()

    base = m_code_daily.copy()
    for c in ["日期", "物料号", "产量(kg)"]:
        if c not in base.columns:
            return m_split.copy()
    base["日期"] = _pd.to_datetime(base["日期"], errors="coerce").dt.normalize()
    base["物料号"] = base["物料号"].astype(str).str.strip()
    base["产量(kg)"] = _pd.to_numeric(base["产量(kg)"], errors="coerce").fillna(0.0)
    if "含税金额" in base.columns:
        base["含税金额"] = _pd.to_numeric(base["含税金额"], errors="coerce")
    else:
        unit = _pd.to_numeric(base.get("综合单价_filled"), errors="coerce")
        base["含税金额"] = base["产量(kg)"] * unit
    base["含税金额"] = base["含税金额"].fillna(0.0)

    prices = chest_price_daily.copy() if chest_price_daily is not None else _pd.DataFrame(columns=["日期", "胸软骨单价"])
    if not prices.empty:
        prices["日期"] = _pd.to_datetime(prices["日期"], errors="coerce").dt.normalize()
        if "物料号" not in prices.columns:
            prices["物料号"] = CHEST_CARTILAGE_CODE
        prices["物料号"] = prices["物料号"].astype(str).str.strip()
        prices["胸软骨单价"] = _pd.to_numeric(prices["胸软骨单价"], errors="coerce")

    source_codes = set(rules["物料号"].astype(str))
    project_price = m_split.copy()
    if not project_price.empty and {"日期", "项目", "物料号", "产量(kg)", "含税金额"}.issubset(project_price.columns):
        project_price["日期"] = _pd.to_datetime(project_price["日期"], errors="coerce").dt.normalize()
        project_price["物料号"] = project_price["物料号"].astype(str).str.strip()
        project_price["产量(kg)"] = _pd.to_numeric(project_price["产量(kg)"], errors="coerce").fillna(0.0)
        project_price["含税金额"] = _pd.to_numeric(project_price["含税金额"], errors="coerce").fillna(0.0)
        project_price = project_price.loc[~project_price["物料号"].isin(source_codes)].copy()
        project_price = (
            project_price[project_price["项目"].isin(["脖类", "里肌类"])]
            .groupby(["日期", "项目"], as_index=False)[["产量(kg)", "含税金额"]]
            .sum()
        )
        project_price["含税单价"] = _np.where(
            project_price["产量(kg)"] != 0,
            project_price["含税金额"] / project_price["产量(kg)"],
            _np.nan,
        )
        project_price_map = {
            (r["日期"], r["项目"]): r["含税单价"]
            for _, r in project_price.dropna(subset=["含税单价"]).iterrows()
        }
    else:
        project_price_map = {}

    source_daily = base[base["物料号"].isin(source_codes)].copy()
    if source_daily.empty:
        return m_split.copy()
    source_daily = (
        source_daily.groupby(["日期", "物料号"], as_index=False)
        .agg({"产量(kg)": "sum", "含税金额": "sum"})
    )
    ratio_cols = ["来源", "胸软骨物料号", "脖子占比", "里肌占比", "胸软骨占比", "骨架占比"]
    source_daily = source_daily.merge(rules[["物料号"] + ratio_cols], on="物料号", how="left")
    source_daily = source_daily.dropna(subset=["胸软骨占比"])
    if source_daily.empty:
        return m_split.copy()

    price_map = {
        (r["日期"], str(r["物料号"]).strip()): r["胸软骨单价"]
        for _, r in prices.dropna(subset=["日期", "物料号", "胸软骨单价"]).iterrows()
    }

    new_rows = []
    restored_pairs = set()
    missing_price_days = []

    for d, g in source_daily.groupby("日期"):
        if pd.isna(d):
            continue
        source_qty = _pd.to_numeric(g["产量(kg)"], errors="coerce").fillna(0.0)
        source_amt = _pd.to_numeric(g["含税金额"], errors="coerce").fillna(0.0)
        source_total_qty = float(source_qty.sum())
        if source_total_qty <= 0:
            continue
        for _, row in g.iterrows():
            row_qty = float(row["产量(kg)"])
            chest_code = str(row.get("胸软骨物料号") or CHEST_CARTILAGE_CODE).strip()
            price = price_map.get((d, chest_code), _np.nan)
            if pd.isna(price):
                missing_price_days.append((d, chest_code))
                continue
            neck_ratio = max(float(row.get("脖子占比", 0.0) or 0.0), 0.0)
            tender_ratio = max(float(row.get("里肌占比", 0.0) or 0.0), 0.0)
            chest_ratio = max(float(row.get("胸软骨占比", 0.0) or 0.0), 0.0)
            bone_ratio = max(float(row.get("骨架占比", 0.0) or 0.0), 0.0)
            non_chest_total = neck_ratio + tender_ratio + bone_ratio
            if non_chest_total <= 0:
                bone_ratio = max(1.0 - chest_ratio, 0.0)
                non_chest_total = bone_ratio
            chest_qty = row_qty * chest_ratio
            chest_amt = chest_qty * float(price) * CHEST_CARTILAGE_TAX_FACTOR
            remaining_amt = float(row["含税金额"]) - chest_amt
            code = str(row["物料号"]).strip()
            restore_meta = {
                "胸软骨还原来源物料号": code,
                "胸软骨还原胸软骨物料号": chest_code,
                "胸软骨还原胸软骨占比": chest_ratio,
                "胸软骨还原非胸占比": non_chest_total,
            }
            restored_pairs.add((d, code))
            row_new_rows = []
            split_parts = [
                ("脖类", neck_ratio),
                ("里肌类", tender_ratio),
                ("骨架类", bone_ratio),
            ]
            known_amount = 0.0
            pending_parts = []
            for project, part_ratio in split_parts:
                if part_ratio <= 0:
                    continue
                part_qty = row_qty * part_ratio
                unit = project_price_map.get((d, project), _np.nan)
                if project in {"脖类", "里肌类"} and _pd.notna(unit):
                    part_amt = part_qty * float(unit)
                    known_amount += part_amt
                    row_new_rows.append({
                        "日期": d,
                        "项目": project,
                        "物料号": code,
                        "产量(kg)": part_qty,
                        "含税金额": part_amt,
                        **restore_meta,
                    })
                else:
                    pending_parts.append((project, part_ratio, part_qty))
            remaining_for_pending = remaining_amt - known_amount
            pending_ratio_total = sum(part_ratio for _, part_ratio, _ in pending_parts)
            for project, part_ratio, part_qty in pending_parts:
                share = part_ratio / pending_ratio_total if pending_ratio_total > 0 else 0.0
                row_new_rows.append({
                    "日期": d,
                    "项目": project,
                    "物料号": code,
                    "产量(kg)": part_qty,
                    "含税金额": remaining_for_pending * share,
                    **restore_meta,
                })
            row_new_rows.append({
                "日期": d,
                "项目": "胸类-胸",
                "物料号": chest_code,
                "产量(kg)": chest_qty,
                "含税金额": chest_amt,
                **restore_meta,
            })
            new_rows.extend(row_new_rows)

    if missing_price_days:
        try:
            missing_text = "、".join(sorted({
                f"{pd.Timestamp(d).strftime('%Y-%m-%d')}({code})"
                for d, code in missing_price_days
            }))
            st.warning(f"胸软骨物料缺少价格，以下日期/物料未执行胸软骨占比还原：{missing_text}")
        except Exception:
            pass

    if not new_rows:
        return m_split.copy()

    out = m_split.copy()
    out["日期"] = _pd.to_datetime(out["日期"], errors="coerce").dt.normalize()
    out["物料号"] = out["物料号"].astype(str).str.strip()
    for col in CHEST_RESTORE_META_COLS:
        if col not in out.columns:
            out[col] = _np.nan
    if restored_pairs:
        key = _pd.MultiIndex.from_tuples(restored_pairs, names=["日期", "物料号"])
        row_key = _pd.MultiIndex.from_frame(out[["日期", "物料号"]])
        out = out.loc[~row_key.isin(key)].copy()
    return _pd.concat([out[cols], _pd.DataFrame(new_rows, columns=cols)], ignore_index=True)


def build_month_code_detail_with_restoration_value_conservation(
    minor_month,
    price_code_mtd,
    chest_cartilage_rules=None,
    part_col="项目",
):
    import pandas as _pd
    import numpy as _np

    out_cols = [part_col, "物料号", "产量(kg)", "月均价", "含税金额"]
    if minor_month is None or getattr(minor_month, "empty", True):
        detail = _pd.DataFrame(columns=out_cols)
        detail.attrs["chest_restoration_negative_value_warnings"] = []
        detail.attrs["chest_restoration_missing_part_price_warnings"] = []
        detail.attrs["chest_restoration_conservation_adjustments"] = []
        detail.attrs["chest_restoration_total_target_amount"] = 0.0
        return detail

    work = minor_month.copy()
    if part_col not in work.columns or "物料号" not in work.columns or "产量(kg)" not in work.columns:
        detail = _pd.DataFrame(columns=out_cols)
        detail.attrs["chest_restoration_negative_value_warnings"] = []
        detail.attrs["chest_restoration_missing_part_price_warnings"] = []
        detail.attrs["chest_restoration_conservation_adjustments"] = []
        detail.attrs["chest_restoration_total_target_amount"] = 0.0
        return detail

    work[part_col] = work[part_col].astype(str).str.strip()
    work["物料号"] = work["物料号"].astype(str).str.strip()
    work["产量(kg)"] = _pd.to_numeric(work["产量(kg)"], errors="coerce").fillna(0.0)
    detail = work.groupby([part_col, "物料号"], as_index=False)[["产量(kg)"]].sum(min_count=1)

    price = price_code_mtd.copy() if price_code_mtd is not None else _pd.DataFrame(columns=["物料号", "月均价"])
    if "物料号" not in price.columns:
        price["物料号"] = _pd.Series(dtype="object")
    if "月均价" not in price.columns:
        price["月均价"] = _np.nan
    price["物料号"] = price["物料号"].astype(str).str.strip()
    price["月均价"] = _pd.to_numeric(price["月均价"], errors="coerce")
    price = price.dropna(subset=["物料号"]).drop_duplicates("物料号", keep="last")
    detail = detail.merge(price[["物料号", "月均价"]], on="物料号", how="left")
    detail["含税金额"] = detail["月均价"] * detail["产量(kg)"]
    export_mask = detail["物料号"].isin(BONELESS_YIELDS)
    if export_mask.any():
        export_rows = detail.loc[export_mask]
        export_qty = export_rows.groupby("物料号")["产量(kg)"].sum()
        source_mask = export_mask & detail[part_col].eq("整鸡类")
        detail.loc[export_mask & ~source_mask, "含税金额"] = 0.0
        detail.loc[source_mask, "含税金额"] = (
            detail.loc[source_mask, "物料号"].map(export_qty) * detail.loc[source_mask, "月均价"]
        )
    initial_total_amount = float(_pd.to_numeric(detail["含税金额"], errors="coerce").fillna(0.0).sum())
    target_total_delta = 0.0

    warnings = []
    price_map = {
        str(r["物料号"]).strip(): r["月均价"]
        for _, r in price.dropna(subset=["物料号", "月均价"]).iterrows()
    }
    missing_part_price_warnings = []
    missing_part_price_keys = set()
    conservation_adjustments = []
    meta_source_col = "胸软骨还原来源物料号"

    if meta_source_col in work.columns:
        is_restore_row = work[meta_source_col].fillna("").astype(str).str.strip() != ""
    else:
        is_restore_row = _pd.Series(False, index=work.index)
    normal_work = work.loc[~is_restore_row & ~work["物料号"].isin(BONELESS_YIELDS)].copy()
    if not normal_work.empty:
        normal_detail = normal_work.groupby([part_col, "物料号"], as_index=False)[["产量(kg)"]].sum(min_count=1)
        normal_detail = normal_detail.merge(price[["物料号", "月均价"]], on="物料号", how="left")
        normal_detail["含税金额"] = normal_detail["月均价"] * normal_detail["产量(kg)"]
        part_price = normal_detail.groupby(part_col, as_index=False).agg({"产量(kg)": "sum", "含税金额": "sum"})
        part_price["部位月均价"] = _np.where(
            _pd.to_numeric(part_price["产量(kg)"], errors="coerce") != 0,
            _pd.to_numeric(part_price["含税金额"], errors="coerce") / _pd.to_numeric(part_price["产量(kg)"], errors="coerce"),
            _np.nan,
        )
        part_price_map = {
            str(r[part_col]).strip(): r["部位月均价"]
            for _, r in part_price.dropna(subset=["部位月均价"]).iterrows()
        }
    else:
        part_price_map = {}

    def _record_missing_part_price(part, source_code, fallback_code):
        key = (str(part), str(source_code), str(fallback_code))
        if key in missing_part_price_keys:
            return
        missing_part_price_keys.add(key)
        missing_part_price_warnings.append({
            "部位": str(part),
            "物料号": str(source_code),
            "兜底物料号": str(fallback_code),
        })

    def _price_for_restored_part(part, source_code, chest_code):
        part = str(part).strip()
        if part in {"胸类", "胸类-胸", "胸类-胸皮"}:
            chest_code = str(chest_code or CHEST_CARTILAGE_CODE).strip()
            chest_price_value = price_map.get(chest_code, _np.nan)
            if _pd.notna(chest_price_value):
                return float(chest_price_value)
            _record_missing_part_price(part, source_code, chest_code)
            return _np.nan
        part_price_value = part_price_map.get(part, _np.nan)
        if _pd.notna(part_price_value):
            return float(part_price_value)
        fallback_code = source_code
        _record_missing_part_price(part, source_code, fallback_code)
        return price_map.get(fallback_code, _np.nan)

    def _add_restored_delta(part, code, restored_qty, desired_amount):
        mask = detail[part_col].astype(str).str.strip().eq(str(part).strip()) & detail["物料号"].astype(str).str.strip().eq(str(code).strip())
        if not mask.any():
            return False
        code_price = price_map.get(str(code).strip(), _np.nan)
        current_amount = 0.0 if _pd.isna(code_price) else restored_qty * float(code_price)
        delta = float(desired_amount) - current_amount
        target_idx = detail.index[mask][0]
        target_amount_before = _pd.to_numeric(_pd.Series([detail.loc[target_idx, "含税金额"]]), errors="coerce").fillna(0.0).iloc[0]
        detail.loc[target_idx, "含税金额"] = float(target_amount_before) + delta
        return True

    def _apply_value_adjustment(source_code, chest_code, chest_ratio, non_chest_ratio, non_chest_qty, restored_chest_qty, restored_rows=None):
        nonlocal target_total_delta
        if non_chest_ratio <= 0 or non_chest_qty <= 0:
            return False
        source_mask = detail["物料号"].astype(str).str.strip().eq(source_code)
        if not source_mask.any():
            return False
        source_price = price_map.get(source_code, _np.nan)
        if _pd.isna(source_price):
            return False
        original_qty = non_chest_qty / non_chest_ratio
        source_original_amount = original_qty * float(source_price)
        assigned_amount = 0.0
        bone_qty = 0.0
        initial_restored_amount = 0.0

        if restored_rows is None or getattr(restored_rows, "empty", True):
            restored_rows = detail.loc[source_mask, [part_col, "物料号", "产量(kg)"]].copy()
            if restored_chest_qty <= 0:
                restored_chest_qty = original_qty * chest_ratio
            if restored_chest_qty > 0:
                restored_rows = _pd.concat([
                    restored_rows,
                    _pd.DataFrame([{part_col: "胸类-胸", "物料号": chest_code, "产量(kg)": restored_chest_qty}]),
                ], ignore_index=True)

        for _, restored_row in restored_rows.iterrows():
            part = str(restored_row.get(part_col) or "").strip()
            code = str(restored_row.get("物料号") or "").strip()
            qty = float(_pd.to_numeric(_pd.Series([restored_row.get("产量(kg)")]), errors="coerce").fillna(0.0).iloc[0])
            if qty == 0 or not part or not code:
                continue
            row_price = price_map.get(code, _np.nan)
            if code in {source_code, chest_code} and _pd.notna(row_price):
                initial_restored_amount += qty * float(row_price)
            if code == source_code and part == "骨架类":
                bone_qty += qty
                continue
            if code not in {source_code, chest_code}:
                continue
            part_month_price = _price_for_restored_part(part, source_code, chest_code)
            if _pd.isna(part_month_price):
                continue
            desired_amount = qty * float(part_month_price)
            if _add_restored_delta(part, code, qty, desired_amount):
                assigned_amount += desired_amount

        residual_bone_amount = source_original_amount - assigned_amount
        target_total_delta += source_original_amount - initial_restored_amount
        if bone_qty > 0:
            target_mask = source_mask & detail[part_col].astype(str).str.strip().eq("骨架类")
            current_bone_amount = bone_qty * float(source_price)
            adjustment = residual_bone_amount - current_bone_amount
        else:
            target_mask = source_mask & detail[part_col].astype(str).str.strip().eq("骨架类")
            adjustment = residual_bone_amount - float(_pd.to_numeric(detail.loc[source_mask, "含税金额"], errors="coerce").fillna(0.0).sum())
        if not target_mask.any():
            max_idx = _pd.to_numeric(detail.loc[source_mask, "产量(kg)"], errors="coerce").fillna(0.0).idxmax()
            target_mask = detail.index == max_idx
        target_idx = detail.index[target_mask][0]
        target_amount_before = _pd.to_numeric(_pd.Series([detail.loc[target_idx, "含税金额"]]), errors="coerce").fillna(0.0).iloc[0]
        detail.loc[target_idx, "含税金额"] = float(target_amount_before) + adjustment
        final_delta = source_original_amount - (assigned_amount + residual_bone_amount)
        if abs(final_delta) > 1e-6:
            detail.loc[target_idx, "含税金额"] = float(detail.loc[target_idx, "含税金额"]) + final_delta
            residual_bone_amount += final_delta
        adjusted_amount = float(detail.loc[target_idx, "含税金额"])
        target_qty = float(_pd.to_numeric(_pd.Series([detail.loc[target_idx, "产量(kg)"]]), errors="coerce").fillna(0.0).iloc[0])
        conservation_adjustments.append({
            "物料号": source_code,
            "胸软骨物料号": chest_code,
            "承接部位": str(detail.loc[target_idx, part_col]),
            "来源原金额": source_original_amount,
            "已分配金额": assigned_amount,
            "骨架承接金额": residual_bone_amount,
            "还原后合计金额": assigned_amount + residual_bone_amount,
            "最终校正差额": final_delta,
        })
        if adjusted_amount < -1e-6:
            warnings.append({
                "物料号": source_code,
                "承接部位": str(detail.loc[target_idx, part_col]),
                "承接产量(kg)": target_qty,
                "调整后金额": adjusted_amount,
                "来源原金额": source_original_amount,
                "已分配金额": assigned_amount,
            })
        return True

    meta_adjusted_sources = set()
    if meta_source_col in work.columns:
        meta_work = work.copy()
        meta_work[meta_source_col] = meta_work[meta_source_col].fillna("").astype(str).str.strip()
        meta_work = meta_work[meta_work[meta_source_col] != ""].copy()
        if not meta_work.empty:
            for col in ["胸软骨还原胸软骨占比", "胸软骨还原非胸占比"]:
                if col not in meta_work.columns:
                    meta_work[col] = 0.0
                meta_work[col] = _pd.to_numeric(meta_work[col], errors="coerce").fillna(0.0)
            if "胸软骨还原胸软骨物料号" not in meta_work.columns:
                meta_work["胸软骨还原胸软骨物料号"] = CHEST_CARTILAGE_CODE
            meta_work["胸软骨还原胸软骨物料号"] = meta_work["胸软骨还原胸软骨物料号"].fillna("").astype(str).str.strip()
            meta_group_cols = [
                "胸软骨还原来源物料号",
                "胸软骨还原胸软骨物料号",
                "胸软骨还原胸软骨占比",
                "胸软骨还原非胸占比",
            ]
            for meta_key, meta_group in meta_work.groupby(meta_group_cols, dropna=False):
                source_code, chest_code, chest_ratio, non_chest_ratio = meta_key
                source_code = str(source_code).strip()
                chest_code = str(chest_code or CHEST_CARTILAGE_CODE).strip()
                if not source_code:
                    continue
                non_chest_qty = float(_pd.to_numeric(
                    meta_group.loc[meta_group["物料号"].astype(str).str.strip().eq(source_code), "产量(kg)"],
                    errors="coerce",
                ).fillna(0.0).sum())
                restored_chest_qty = float(_pd.to_numeric(
                    meta_group.loc[meta_group["物料号"].astype(str).str.strip().eq(chest_code), "产量(kg)"],
                    errors="coerce",
                ).fillna(0.0).sum())
                if _apply_value_adjustment(
                    source_code,
                    chest_code,
                    float(chest_ratio or 0.0),
                    float(non_chest_ratio or 0.0),
                    non_chest_qty,
                    restored_chest_qty,
                    restored_rows=meta_group[[part_col, "物料号", "产量(kg)"]].copy(),
                ):
                    meta_adjusted_sources.add(source_code)

    rules = chest_cartilage_rules.copy() if chest_cartilage_rules is not None else _pd.DataFrame()
    if not getattr(rules, "empty", True) and "物料号" in rules.columns:
        ratio_col = "胸软骨占比" if "胸软骨占比" in rules.columns else "胸软骨标准产成率"
        if ratio_col in rules.columns:
            if "来源" not in rules.columns:
                rules["来源"] = ""
            rules["物料号"] = rules["物料号"].astype(str).str.strip()
            for col in ["脖子占比", "里肌占比", "胸软骨占比", "骨架占比", ratio_col]:
                if col not in rules.columns:
                    rules[col] = 0.0
                rules[col] = _pd.to_numeric(rules[col], errors="coerce").fillna(0.0)
            if ratio_col != "胸软骨占比":
                rules["胸软骨占比"] = rules[ratio_col]
            if "胸软骨物料号" not in rules.columns:
                rules["胸软骨物料号"] = rules["来源"].apply(chest_cartilage_code_for_source)
            else:
                rules["胸软骨物料号"] = rules["胸软骨物料号"].astype(str).str.strip()
            missing_bone = (rules["骨架占比"] <= 0) & (
                rules["脖子占比"] + rules["里肌占比"] + rules["胸软骨占比"] < 1.0
            )
            rules.loc[missing_bone, "骨架占比"] = (
                1.0
                - rules.loc[missing_bone, "脖子占比"]
                - rules.loc[missing_bone, "里肌占比"]
                - rules.loc[missing_bone, "胸软骨占比"]
            )
            for _, rule in rules.iterrows():
                source_code = str(rule.get("物料号") or "").strip()
                if not source_code or source_code in BONELESS_YIELDS:
                    continue
                if source_code in meta_adjusted_sources:
                    continue
                chest_ratio = max(float(rule.get("胸软骨占比", 0.0) or 0.0), 0.0)
                if chest_ratio <= 0:
                    continue
                neck_ratio = max(float(rule.get("脖子占比", 0.0) or 0.0), 0.0)
                tender_ratio = max(float(rule.get("里肌占比", 0.0) or 0.0), 0.0)
                bone_ratio = max(float(rule.get("骨架占比", 0.0) or 0.0), 0.0)
                non_chest_ratio = neck_ratio + tender_ratio + bone_ratio
                if non_chest_ratio <= 0:
                    non_chest_ratio = max(1.0 - chest_ratio, 0.0)
                if non_chest_ratio <= 0:
                    continue
                source_mask = detail["物料号"].astype(str).str.strip().eq(source_code)
                if not source_mask.any():
                    continue
                chest_code = str(rule.get("胸软骨物料号") or CHEST_CARTILAGE_CODE).strip()
                non_chest_qty = float(_pd.to_numeric(detail.loc[source_mask, "产量(kg)"], errors="coerce").fillna(0.0).sum())
                if non_chest_qty <= 0:
                    continue
                _apply_value_adjustment(
                    source_code,
                    chest_code,
                    chest_ratio,
                    non_chest_ratio,
                    non_chest_qty,
                    0.0,
                )

    detail["月均价"] = _np.where(
        detail["物料号"].isin(BONELESS_YIELDS) & detail[part_col].eq("整鸡类"),
        detail["月均价"],
        _np.where(detail["产量(kg)"] != 0, detail["含税金额"] / detail["产量(kg)"], _np.nan),
    )
    result = detail[out_cols].copy()
    result.attrs["chest_restoration_negative_value_warnings"] = warnings
    result.attrs["chest_restoration_missing_part_price_warnings"] = missing_part_price_warnings
    result.attrs["chest_restoration_conservation_adjustments"] = conservation_adjustments
    result.attrs["chest_restoration_total_target_amount"] = initial_total_amount + target_total_delta
    return result


def warn_chest_restoration_month_value_issues(detail):
    warnings = getattr(detail, "attrs", {}).get("chest_restoration_negative_value_warnings", []) if detail is not None else []
    missing_part_warnings = getattr(detail, "attrs", {}).get("chest_restoration_missing_part_price_warnings", []) if detail is not None else []
    try:
        if missing_part_warnings:
            rows = []
            for item in missing_part_warnings[:10]:
                rows.append(
                    f"{item.get('物料号')}->{item.get('部位')}: 兜底物料 {item.get('兜底物料号')}"
                )
            more = f"；另有 {len(missing_part_warnings) - 10} 条" if len(missing_part_warnings) > 10 else ""
            st.warning("胸软骨月累计还原缺少对应部位月均价，已使用兜底物料月均价：" + "；".join(rows) + more)
        if warnings:
            rows = []
            for item in warnings[:10]:
                rows.append(
                    f"{item.get('物料号')}({item.get('承接部位')}): "
                    f"调整后金额 {float(item.get('调整后金额', 0.0)):.2f}, "
                    f"来源原金额 {float(item.get('来源原金额', 0.0)):.2f}, "
                    f"已分配金额 {float(item.get('已分配金额', 0.0)):.2f}"
                )
            more = f"；另有 {len(warnings) - 10} 条" if len(warnings) > 10 else ""
            st.warning("胸软骨还原后存在来源骨架剩余金额为负的情况，请检查标准产成率或胸软骨价格：" + "；".join(rows) + more)
    except Exception:
        pass


def _project_unit_prices(projects, material_detail, *, daily=False):
    # 去骨整鸡的金额留在整鸡类报表行，但不参与剩余整鸡的单价计算。
    amount = projects["含税金额"]
    qty = projects["产量(kg)"]
    keys = ["日期", "项目"] if daily else ["项目"]
    source = material_detail.loc[
        material_detail["物料号"].isin(BONELESS_YIELDS)
        & material_detail["项目"].eq("整鸡类")
    ]
    if source.empty:
        return amount.div(qty.where(qty.ne(0)))
    excluded = source.groupby(keys)["含税金额"].sum()
    if daily:
        deductions = pd.MultiIndex.from_frame(projects[keys]).map(excluded)
    else:
        deductions = projects["项目"].map(excluded)
    return (amount - deductions.fillna(0.0)).div(qty.where(qty.ne(0)))


def _show_export_chicken_before_restoration(summary, material_detail):
    fixed = material_detail.loc[
        material_detail["物料号"].isin(BONELESS_YIELDS)
        & material_detail["项目"].isin(BONELESS_PARTS)
    ]
    if fixed.empty:
        return summary

    qty_by_part = fixed.groupby("项目")["产量(kg)"].sum()
    total_qty = qty_by_part.sum()
    chest_qty = qty_by_part.get("胸类-胸", 0.0) + qty_by_part.get("胸类-胸皮", 0.0)
    qty_delta = {part: -qty for part, qty in qty_by_part.items()}
    qty_delta.update({"胸类": -chest_qty, "整鸡类": total_qty})
    out = summary.copy()
    out["产量(kg)"] += out["项目"].map(qty_delta).fillna(0.0)

    part_mask = out["项目"].isin(qty_delta)
    qty = out.loc[part_mask, "产量(kg)"]
    out.loc[part_mask, "含税单价"] = out.loc[part_mask, "含税金额"].div(qty.where(qty.ne(0)))

    # 汇总行按主产品归类，整鸡明细按物料归类；金额只在主副产品之间转移。
    export_amount = material_detail.loc[
        material_detail["物料号"].isin(BONELESS_YIELDS)
        & material_detail["项目"].eq("整鸡类"),
        "含税金额",
    ].sum()
    totals = out.loc[out["项目"].eq("总计"), "产量(kg)"]
    if not totals.empty:
        for project, delta in (("主产品", export_amount), ("副产品", -export_amount)):
            mask = out["项目"].eq(project)
            out.loc[mask, "含税金额"] += delta
            out.loc[mask, "含税单价"] = out.loc[mask, "含税金额"].map(
                lambda amount: _component_value_unit(totals.iloc[0], amount)
            )
    return out


def build_overview(xls, code2major, df_lw=None, manual_month_df=None, alloc_long=None, chest_cartilage_rules=None):
    # 产量
    qty = read_qty_per_code_per_day(xls)
    if qty.empty: return pd.DataFrame(), pd.DataFrame()
    # 销售价原始
    pr_raw = build_daily_code_price_raw(xls)
    # 价格断档填充：本月月初至当日（MTD）平均价
    pr_fill = fill_price_code_month_avg(pr_raw, qty, code2major, manual_month_df, xls=xls)

    m = qty.merge(pr_fill, on=["日期","物料号"], how="left")

    # << 部位分摊：若命中分摊规则则按比例拆分，否则回落到一对一映射 >>
    export_mask = m["物料号"].isin(BONELESS_YIELDS)
    normal_production = m.loc[~export_mask]
    m_split = apply_part_allocation(normal_production, alloc_long, code2major)
    if chest_cartilage_rules is not None and not getattr(chest_cartilage_rules, "empty", True):
        chest_price_daily = build_chest_cartilage_price_by_date(
            pr_raw,
            qty["日期"].drop_duplicates(),
            manual_month_df,
            xls=xls,
            chest_codes=chest_cartilage_codes_for_rules(chest_cartilage_rules),
        )
        m_split = apply_chest_cartilage_structure_restoration(
            m_split,
            normal_production,
            chest_cartilage_rules,
            df_lw,
            chest_price_daily,
        )

    if export_mask.any():
        export_production = m.loc[export_mask, ["日期", "物料号", "产量(kg)", "综合单价_filled"]]
        m_split = pd.concat([m_split, restore_export_boneless_chicken_yield(export_production)], ignore_index=True)

    # 销量（按项目拆分）
    sales_proj = pd.DataFrame(columns=["日期","项目","销量(kg)"])
    try:
        if pr_raw is not None and not pr_raw.empty:
            sales_base = pr_raw.copy()
            sales_base["日期"] = pd.to_datetime(sales_base["日期"], errors="coerce").dt.normalize()
            if "数量" not in sales_base.columns:
                sales_base["数量"] = np.nan
            if "综合单价" not in sales_base.columns:
                sales_base["综合单价"] = np.nan
            sales_base = sales_base.rename(columns={"数量":"产量(kg)","综合单价":"综合单价_filled"})
            sales_split = apply_part_allocation(sales_base, alloc_long, code2major)
            if sales_split is not None and not sales_split.empty:
                sales_proj = sales_split.groupby(["日期","项目"], as_index=False)["产量(kg)"].sum()
                sales_proj.rename(columns={"产量(kg)":"销量(kg)"}, inplace=True)
                frames = []
                for d, g in sales_proj.groupby("日期"):
                    g2 = g.copy(); add = []
                    chest = g2[g2["项目"].isin(["胸类-胸","胸类-胸皮"])]
                    if not chest.empty:
                        add.append({"日期": d, "项目": "胸类", "销量(kg)": chest["销量(kg)"].sum()})
                    comb = g2[g2["项目"].isin(["鸡头类","脖类","骨架类"])]
                    if not comb.empty:
                        add.append({"日期": d, "项目": "鸡头+鸡脖+骨架", "销量(kg)": comb["销量(kg)"].sum()})
                    if add:
                        g2 = pd.concat([g2, pd.DataFrame(add)], ignore_index=True)
                    frames.append(g2)
            sales_proj = pd.concat(frames, ignore_index=True) if frames else sales_proj
    except Exception:
        sales_proj = pd.DataFrame(columns=["日期","项目","销量(kg)"])

    over = m_split.groupby(["日期","项目"], as_index=False).agg({"产量(kg)":"sum","含税金额":"sum"})
    over["含税单价"] = _project_unit_prices(over, m_split, daily=True)
    over["项目"] = pd.Categorical(over["项目"], categories=ORDER, ordered=True)
    over = over.sort_values("项目")

    # 胸类（汇总）与组合行
    frames=[]
    for d,g in over.groupby("日期"):
        g2=g.copy(); add=[]
        chest=g2[g2["项目"].isin(["胸类-胸","胸类-胸皮"])]
        if not chest.empty:
            s=chest[["产量(kg)","含税金额"]].sum(); qtyc=s["产量(kg)"]; amtc=s["含税金额"]
            add.append({"日期":d,"项目":"胸类","产量(kg)":qtyc,"含税金额":amtc,"含税单价":(amtc/qtyc if qtyc>0 else 0)})
        comb=g2[g2["项目"].isin(["鸡头类","脖类","骨架类"])]
        if not comb.empty:
            s=comb[["产量(kg)","含税金额"]].sum(); q=s["产量(kg)"]; a=s["含税金额"]
            add.append({"日期":d,"项目":"鸡头+鸡脖+骨架","产量(kg)":q,"含税金额":a,"含税单价":(a/q if q>0 else 0)})
        if add:
            g2=pd.concat([g2,pd.DataFrame(add)],ignore_index=True)
        frames.append(g2)
    over=pd.concat(frames,ignore_index=True)

    if sales_proj is not None and not sales_proj.empty:
        over = over.merge(sales_proj, on=["日期","项目"], how="left")
    if "销量(kg)" not in over.columns:
        over["销量(kg)"] = np.nan

    # 子类（分摊后下钻）：按“部位大类 + 物料号”
    minors = m_split.rename(columns={"项目":"部位大类","物料号":"子类"})
    minor_group_cols = ["日期","部位大类","子类"]
    present_restore_meta_cols = [c for c in CHEST_RESTORE_META_COLS if c in minors.columns]
    if present_restore_meta_cols:
        for c in present_restore_meta_cols:
            if c.endswith("物料号"):
                minors[c] = minors[c].fillna("").astype(str).str.strip()
            else:
                minors[c] = pd.to_numeric(minors[c], errors="coerce")
        minor_group_cols += present_restore_meta_cols
    minors = minors.groupby(minor_group_cols, as_index=False, dropna=False).agg({"产量(kg)":"sum","含税金额":"sum"})
    _num = pd.to_numeric(minors["含税金额"], errors="coerce")
    _den = pd.to_numeric(minors["产量(kg)"], errors="coerce")
    minors["含税单价"] = np.divide(_num, _den, out=np.full(len(minors), np.nan), where=_den!=0)
    return over, minors

# ===== 读取净重台账（与 v5 相同） =====
@st.cache_data(show_spinner=False)
def read_liveweight(uploaded):
    """
    读取净重台账，支持：
    - Excel/CSV
    - 日期为文本/日期/Excel 数值序列
    - 同时提取交鸡量列（若存在），便于均重计算
    输出列：日期、毛鸡净重(kg)，可选：交鸡量
    """
    empty = pd.DataFrame(columns=["日期","毛鸡净重(kg)"])
    if uploaded is None:
        return empty

    def _maybe_scale_ton(df, wcol):
        """
        若净重数据疑似以“吨”为单位（数值普遍<5000），自动乘以1000转为 kg。
        """
        try:
            series = pd.to_numeric(df[wcol], errors="coerce")
            if series.dropna().empty:
                return df
            max_v = series.max()
            med_v = series.median()
            if pd.notna(max_v) and pd.notna(med_v) and (max_v <= 5000) and (med_v > 10):
                df[wcol] = series * 1000.0
                st.info("已自动将净重数据从“吨”换算为 kg（检测到数值普遍小于5000）。")
            else:
                df[wcol] = series
        except Exception:
            pass
        return df

    def _safe_day(x):
        if x is None or (isinstance(x, float) and pd.isna(x)) or (isinstance(x, str) and x.strip()==""):
            return pd.NaT
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            try:
                return (pd.Timestamp("1899-12-30") + pd.to_timedelta(float(x), unit="D")).normalize()
            except Exception:
                pass
        t = pd.to_datetime(x, errors="coerce")
        return t.normalize() if pd.notna(t) else pd.NaT

    raw = _load_raw(uploaded)
    name = _get_name(uploaded).lower()
    try:
        if name.endswith(".csv"):
            if raw is None:
                return empty
            df = pd.read_csv(io.BytesIO(raw))
            dcol = _find_col(df.columns, ["日期","交鸡日期","记帐日期","记账日期","凭证日期","过账日期"])
            wcol = _find_col(df.columns, ["毛鸡净重(kg)","毛鸡净重","净重","净重(kg)"])
            ccol = _find_col(df.columns, ["交鸡量","交鸡只数","交鸡数量","鸡只数","只数","数量(只)","数量（只）","数量"])
            if dcol and wcol:
                out = pd.DataFrame({
                    "日期": df[dcol].apply(_safe_day),
                    "毛鸡净重(kg)": pd.to_numeric(df[wcol], errors="coerce")
                })
                out = _maybe_scale_ton(out, "毛鸡净重(kg)")
                if ccol:
                    out["交鸡量"] = pd.to_numeric(df[ccol], errors="coerce")
                out = out[out["日期"].notna() & out["毛鸡净重(kg)"].notna()]
                if not out.empty:
                    agg_cols = {"毛鸡净重(kg)":"sum"}
                    if "交鸡量" in out.columns:
                        agg_cols["交鸡量"] = "sum"
                    return out.groupby("日期", as_index=False).agg(agg_cols)
        else:
            xls = _load_excel(uploaded)
            if xls is None:
                return empty
            parts = []
            for s in _get_sheet_names(xls):
                df = _read_sheet_df(xls, s)
                if df is None:
                    continue
                df.columns = [str(c).strip() for c in df.columns]
                dcol = _find_col(df.columns, ["日期","交鸡日期","记帐日期","记账日期","凭证日期","过账日期"])
                wcol = _find_col(df.columns, ["毛鸡净重(kg)","毛鸡净重","净重","净重(kg)"])
                ccol = _find_col(df.columns, ["交鸡量","交鸡只数","交鸡数量","鸡只数","只数","数量(只)","数量（只）","数量"])
                if dcol and wcol:
                    out = pd.DataFrame({
                        "日期": df[dcol].apply(_safe_day),
                        "毛鸡净重(kg)": pd.to_numeric(df[wcol], errors="coerce")
                    })
                    out = _maybe_scale_ton(out, "毛鸡净重(kg)")
                    if ccol:
                        out["交鸡量"] = pd.to_numeric(df[ccol], errors="coerce")
                    out = out[out["日期"].notna() & out["毛鸡净重(kg)"].notna()]
                    if not out.empty:
                        parts.append(out)
            if parts:
                full = pd.concat(parts, ignore_index=True)
                agg_cols = {"毛鸡净重(kg)":"sum"}
                if "交鸡量" in full.columns:
                    agg_cols["交鸡量"] = "sum"
                return full.groupby("日期", as_index=False).agg(agg_cols)
    except Exception:
        pass
    return empty


@st.cache_data(show_spinner=False)
def read_shed_arrival(uploaded):
    """
    读取“棚前-到场”表（Excel/CSV），输出列：日期、棚前-到场。
    """
    empty = pd.DataFrame(columns=["日期","棚前-到场"])
    if uploaded is None:
        return empty

    def _safe_day(x):
        if x is None or (isinstance(x, float) and pd.isna(x)) or (isinstance(x, str) and x.strip()==""):
            return pd.NaT
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            try:
                return (pd.Timestamp("1899-12-30") + pd.to_timedelta(float(x), unit="D")).normalize()
            except Exception:
                pass
        t = pd.to_datetime(x, errors="coerce")
        return t.normalize() if pd.notna(t) else pd.NaT

    raw = _load_raw(uploaded)
    name = _get_name(uploaded).lower()
    try:
        if name.endswith(".csv"):
            if raw is None:
                return empty
            df = pd.read_csv(io.BytesIO(raw))
            df.columns = [str(c).strip() for c in df.columns]
            dcol = _find_col(df.columns, _DATE_CANDS)
            vcol = _find_col(df.columns, _ARRIVE_CANDS)
            if dcol and vcol:
                out = pd.DataFrame({
                    "日期": df[dcol].apply(_safe_day),
                    "棚前-到场": pd.to_numeric(df[vcol], errors="coerce")
                })
                out = out.dropna(subset=["日期","棚前-到场"])
                if not out.empty:
                    return out.groupby("日期", as_index=False)["棚前-到场"].sum()
        else:
            xls = _load_excel(uploaded)
            if xls is None:
                return empty
            parts = []
            for s in _get_sheet_names(xls):
                df = _read_sheet_df(xls, s)
                if df is None:
                    continue
                df.columns = [str(c).strip() for c in df.columns]
                dcol = _find_col(df.columns, _DATE_CANDS)
                vcol = _find_col(df.columns, _ARRIVE_CANDS)
                if dcol and vcol:
                    out = pd.DataFrame({
                        "日期": df[dcol].apply(_safe_day),
                        "棚前-到场": pd.to_numeric(df[vcol], errors="coerce")
                    })
                    out = out.dropna(subset=["日期","棚前-到场"])
                    if not out.empty:
                        parts.append(out)
            if parts:
                full = pd.concat(parts, ignore_index=True)
                return full.groupby("日期", as_index=False)["棚前-到场"].sum()
    except Exception:
        pass
    return empty


def merge_liveweight_with_arrival(df_lw, df_arrival):
    """
    将“棚前-到场”按日加总后从净重中扣除，返回合并后的净重表。
    """
    try:
        import pandas as pd
        base_empty = (df_lw is None) or (not isinstance(df_lw, pd.DataFrame)) or df_lw.empty
        if df_arrival is None or not isinstance(df_arrival, pd.DataFrame) or df_arrival.empty:
            return df_lw

        base = df_lw.copy() if not base_empty else pd.DataFrame()
        wcol = next((c for c in ["毛鸡净重(kg)","毛鸡净重","净重","净重(kg)"] if c in base.columns), None)
        dcol = next((c for c in _DATE_CANDS if c in base.columns), None)
        ccol = next((c for c in ["交鸡量","交鸡只数","交鸡数量","鸡只数","只数","数量(只)","数量（只）","数量"] if c in base.columns), None)
        if dcol is None:
            dcol = "日期"
            base[dcol] = pd.NaT
        if wcol is None:
            wcol = "毛鸡净重(kg)"
            base[wcol] = np.nan
        cols = [dcol, wcol] + ([ccol] if ccol else [])
        base = base[cols]
        base[dcol] = pd.to_datetime(base[dcol], errors="coerce").dt.normalize()
        base[wcol] = pd.to_numeric(base[wcol], errors="coerce")
        if ccol:
            base[ccol] = pd.to_numeric(base[ccol], errors="coerce")
        base = base[base[dcol].notna() & base[wcol].notna()]
        agg = {wcol: "sum"}
        if ccol:
            agg[ccol] = "sum"
        base = base.groupby(dcol, as_index=False).agg(agg)

        arrival = df_arrival.copy()
        if "日期" not in arrival.columns or "棚前-到场" not in arrival.columns:
            return df_lw if not base_empty else base
        arrival["日期"] = pd.to_datetime(arrival["日期"], errors="coerce").dt.normalize()
        arrival["棚前-到场"] = pd.to_numeric(arrival["棚前-到场"], errors="coerce")
        arrival = arrival.dropna(subset=["日期","棚前-到场"])
        if arrival.empty:
            return df_lw if not base_empty else base
        arrival = arrival.groupby("日期", as_index=False)["棚前-到场"].sum()

        merged = base.merge(arrival, on="日期", how="outer")
        merged[wcol] = merged[wcol].fillna(0) - merged["棚前-到场"].fillna(0)
        merged.drop(columns=["棚前-到场"], inplace=True, errors="ignore")
        return merged
    except Exception:
        return df_lw


# ===== 读取补价表（按月，物料号→含税单价） =====
@st.cache_data(show_spinner=False)
def read_manual_month_price(uploaded):
    """
    读取手工补价表（Excel 或 CSV）。支持列名同义：
      - 物料列：物料号/物料编码/物料
      - 价格列：含税单价/综合单价/单价/售价/价格/PRICE
    """
    import pandas as _pd
    if uploaded is None:
        return _pd.DataFrame(columns=['物料号','手工单价'])
    try:
        raw = _load_raw(uploaded)
        name = _get_name(uploaded).lower()
        if raw is None:
            return _pd.DataFrame(columns=['物料号','手工单价'])
        if name.endswith(".csv"):
            df = _pd.read_csv(io.BytesIO(raw))
        else:
            df = _pd.read_excel(io.BytesIO(raw))
        df.columns = [str(c).strip() for c in df.columns]
        ccol = next((c for c in ['物料号','物料编码','物料','Material'] if c in df.columns), None)
        pcol = next((c for c in ['含税单价','综合单价','单价','售价','价格','PRICE','price'] if c in df.columns), None)
        if not (ccol and pcol):
            return _pd.DataFrame(columns=['物料号','手工单价'])
        out = _pd.DataFrame({
            '物料号': df[ccol].astype(str).str.strip(),
            '手工单价': _pd.to_numeric(df[pcol], errors='coerce')
        })
        out = out.dropna(subset=['物料号','手工单价'])
        out = out[out['物料号']!='']
        out = out.groupby('物料号', as_index=False)['手工单价'].mean()
        return out
    except Exception:
        return _pd.DataFrame(columns=['物料号','手工单价'])
# ===== 读取“部位分摊表”并标准化为长表 =====

@st.cache_data(show_spinner=False)
def read_part_allocation(uploaded):
    """
    输入：分摊表（Excel/CSV）。推荐列：日期(可选)、物料号(必填)、部位列(若干)、合计(可选)；部位列可为百分比或0~1。
    输出：长表：['日期','物料号','项目','权重']；其中“项目”为模型的大类名。
    匹配优先级：按日(日期+物料号) > 通用(仅物料号)。
    规则：填写“日期”→仅该日生效；未填写→默认通用（当月所有日期生效）。
    """
    import pandas as pd, io as _io

    if uploaded is None:
        return pd.DataFrame(columns=["日期","物料号","项目","权重"])

    raw = _load_raw(uploaded)
    name = _get_name(uploaded).lower()
    if raw is None:
        return pd.DataFrame(columns=["日期","物料号","项目","权重"])
    try:
        if name.endswith(".csv"):
            df = pd.read_csv(_io.BytesIO(raw))
        else:
            df = pd.read_excel(_io.BytesIO(raw), sheet_name=0)
    except Exception:
        return pd.DataFrame(columns=["日期","物料号","项目","权重"])

    df.columns = [str(c).strip() for c in df.columns]

    # 键列
    dcol = next((c for c in ["日期","单据日期","记帐日期","记账日期","凭证日期","过账日期"] if c in df.columns), None)
    ccol = next((c for c in ["物料号","物料","物料编码","物料编号","物料代码","Material"] if c in df.columns), None)
    if not ccol:
        return pd.DataFrame(columns=["日期","物料号","项目","权重"])
    rcol = next((c for c in ["比例","权重","占比","比重","ratio","Ratio","RATE"] if c in df.columns), None)

    # 识别分摊列（排除键列/描述列）
    exclude = {dcol, ccol, rcol, "公司","工厂","物料描述","品类","序号","部位","合计", None}
    part_cols = [c for c in df.columns if c not in exclude]

    # 列名映射到模型大类（含“鸡骨架/腿骨泥/半架”统一到 骨架类；“下料/地脚料”统一到 下料类）
    part2major = {
        "全腿":"腿类", "腿":"腿类",
        "胸肉块":"胸类-胸","胸":"胸类-胸","胸类-胸":"胸类-胸","胸类-胸皮":"胸类-胸皮",
        "带筋里":"里肌类","里肌":"里肌类",
        "全翅":"翅类","翅":"翅类",
        "爪":"爪类","鸡爪":"爪类",
        "鸡肝":"鸡肝类","肝":"鸡肝类",
        "鸡心":"鸡心类","心":"鸡心类",
        "去皮脖":"脖类","脖":"脖类","鸡脖":"脖类",
        "鸡头":"鸡头类","头":"鸡头类",
        "半架":"骨架类","鸡骨架":"骨架类","腿骨泥":"骨架类","腿骨":"骨架类","骨架":"骨架类",
        "胃":"鸡胗类","鸡胗":"鸡胗类","胗":"鸡胗类",
        "下料":"下料类","地脚料":"下料类","下料类":"下料类",
        "其他内脏":"其他内脏"
    }

    keep_pairs = []
    for c in part_cols:
        std = part2major.get(c, c)  # 未在词典中的，按原名尝试（若已是模型标准名会保留）
        keep_pairs.append((c, std))
    if not keep_pairs:
        return pd.DataFrame(columns=["日期","物料号","项目","权重"])

    # —— 关键：安全解析日期（含 Excel 数值日期），避免对 NaT 调 .normalize() ——
    def _safe_day(x):
        if x is None or (isinstance(x, float) and pd.isna(x)) or (isinstance(x, str) and x.strip()==""):
            return pd.NaT
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            # Excel 序列日期：1899-12-30 起算
            try:
                return (pd.Timestamp("1899-12-30") + pd.to_timedelta(float(x), unit="D")).normalize()
            except Exception:
                pass
        t = pd.to_datetime(x, errors="coerce")
        return t.normalize() if pd.notna(t) else pd.NaT

    rows = []
    bad_rows = []
    for _, r in df.iterrows():
        code = str(r[ccol]).strip() if ccol in df.columns else ""
        if not code or code.lower()=="nan":
            continue
        day = _safe_day(r.get(dcol, None)) if dcol else pd.NaT

        # 行比例（可选）：用于“部分产量走不同方案”
        ratio = 1.0
        if rcol and rcol in df.columns:
            try:
                ratio = float(r.get(rcol, 1.0))
                if ratio > 1.0 and ratio <= 100.0:
                    ratio = ratio / 100.0
            except Exception:
                ratio = 1.0
        if ratio <= 0:
            continue

        weights = []
        for raw_name, std_name in keep_pairs:
            val = r.get(raw_name, None)
            if val is None or (isinstance(val, float) and pd.isna(val)):
                continue
            s = str(val).strip()
            if not s:
                continue
            try:
                v = float(s.replace("%",""))
                if ("%" in s) or v>1.001:  # 兼容百分比/100制
                    v = v/100.0
            except Exception:
                continue
            if v>0:
                weights.append((std_name, v))

        if not weights:
            continue
        tot = sum(v for _, v in weights)
        if tot<=0:
            continue
        # 严格校验：行内合计必须为 1（允许极小误差）
        if abs(tot - 1.0) > 1e-6:
            bad_rows.append({
                "物料号": code,
                "日期": day,
                "合计": tot,
            })
            continue

        for name, v in weights:
            rows.append({"日期": day, "物料号": code, "项目": name, "权重": float(v) * ratio})

    out = pd.DataFrame(rows, columns=["日期","物料号","项目","权重"])
    if not out.empty:
        out["日期"] = pd.to_datetime(out["日期"], errors="coerce")  # 不再 .dt.normalize()，已在 _safe_day 处理
    if bad_rows:
        try:
            st.error(f"部位分摊表存在 {len(bad_rows)} 行部位比例合计≠1，已忽略这些行。")
            st.dataframe(pd.DataFrame(bad_rows), use_container_width=True)
        except Exception:
            pass
    return out


@st.cache_data(show_spinner=False)
def read_chest_cartilage_structure_ratio(uploaded):
    """
    读取胸软骨占比表：
    ['来源','物料号','脖子占比','里肌占比','胸软骨占比','骨架占比']。
    胸软骨占比表示带胸软骨骨架 SKU 内部的胸软骨结构占比。
    """
    import pandas as pd, io as _io

    ratio_out_cols = ["脖子占比", "里肌占比", "胸软骨占比", "骨架占比"]
    cols_out = ["来源", "物料号"] + ratio_out_cols
    if uploaded is None:
        return pd.DataFrame(columns=cols_out)

    raw = _load_raw(uploaded)
    name = _get_name(uploaded).lower()
    if raw is None:
        return pd.DataFrame(columns=cols_out)

    def _ratio_value(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return None
        s = str(v).strip()
        if not s:
            return None
        try:
            out = float(s.replace("%", ""))
        except Exception:
            return None
        if ("%" in s) or out > 1.001:
            out = out / 100.0
        return out if out > 0 else None

    def _find_header(raw_df):
        for i in range(len(raw_df)):
            vals = [str(v).strip() for v in raw_df.iloc[i].tolist()]
            if any(v in {"物料号", "物料号码", "物料编码", "物料"} for v in vals):
                return i
        return None

    def _normalize_sheet(raw_df):
        header_idx = _find_header(raw_df)
        if header_idx is None:
            return pd.DataFrame()
        cols = [str(c).strip() if not pd.isna(c) else "" for c in raw_df.iloc[header_idx].tolist()]
        df = raw_df.iloc[header_idx + 1:].copy()
        df.columns = cols
        df = df.loc[:, [c for c in df.columns if c]]
        df.columns = [str(c).strip() for c in df.columns]
        return df

    frames = []
    try:
        if name.endswith(".csv"):
            frames.append((_get_name(uploaded), _normalize_sheet(pd.read_csv(_io.BytesIO(raw), header=None))))
        else:
            xls = pd.ExcelFile(_io.BytesIO(raw))
            for sh in xls.sheet_names:
                df_raw = pd.read_excel(xls, sheet_name=sh, header=None)
                if df_raw is not None and not df_raw.empty:
                    frames.append((str(sh).strip(), _normalize_sheet(df_raw)))
    except Exception:
        return pd.DataFrame(columns=cols_out)

    ratio_col_map = {
        "脖子占比": ["脖子占比", "脖占比"],
        "里肌占比": ["里肌占比", "里脊占比"],
        "胸软骨占比": ["胸软骨占比", "胸软骨标准产成率", "标准产成率", "胸软骨产成率", "胸软骨标准率"],
        "骨架占比": ["骨架占比"],
    }
    code_cols = ["物料号", "物料号码", "物料编码", "物料编号", "物料代码", "Material", "物料"]

    rows = []
    for source, df in frames:
        if df is None or df.empty:
            continue
        ccol = next((c for c in code_cols if c in df.columns), None)
        if not ccol:
            continue
        found_cols = {
            out_col: next((c for c in aliases if c in df.columns), None)
            for out_col, aliases in ratio_col_map.items()
        }
        if not any(found_cols.values()):
            continue
        for _, r in df.iterrows():
            code_values = normalize_code([r.get(ccol)])
            if not code_values:
                continue
            ratios = {}
            for out_col, raw_col in found_cols.items():
                ratios[out_col] = _ratio_value(r.get(raw_col)) if raw_col else 0.0
                if ratios[out_col] is None:
                    ratios[out_col] = 0.0
            if ratios["胸软骨占比"] <= 0:
                continue
            if ratios["骨架占比"] <= 0 and (ratios["脖子占比"] + ratios["里肌占比"] + ratios["胸软骨占比"]) < 1.0:
                ratios["骨架占比"] = 1.0 - ratios["脖子占比"] - ratios["里肌占比"] - ratios["胸软骨占比"]
            rows.append({"来源": source, "物料号": code_values[0], **{k: float(v) for k, v in ratios.items()}})

    out = pd.DataFrame(rows, columns=cols_out)
    if out.empty:
        return out
    return (
        out.groupby(["来源", "物料号"], as_index=False)[ratio_out_cols]
        .mean()
        .sort_values(["来源", "物料号"])
        .reset_index(drop=True)
    )


def read_chest_cartilage_standard_yield(uploaded):
    """兼容旧调用名；当前按胸软骨结构占比读取。"""
    return read_chest_cartilage_structure_ratio(uploaded)


def merge_allocation_rules(primary_alloc, fallback_alloc):
    """原部位分摊表优先；fallback 分摊表仅补充未覆盖物料。"""
    import pandas as pd
    cols = ["日期", "物料号", "项目", "权重"]
    primary = primary_alloc if primary_alloc is not None else pd.DataFrame(columns=cols)
    fallback = fallback_alloc if fallback_alloc is not None else pd.DataFrame(columns=cols)
    if getattr(primary, "empty", True):
        return fallback.copy() if fallback is not None else pd.DataFrame(columns=cols)
    if getattr(fallback, "empty", True):
        return primary.copy()
    covered = set(primary["物料号"].dropna().astype(str).str.strip())
    fallback_use = fallback.loc[~fallback["物料号"].astype(str).str.strip().isin(covered)].copy()
    return pd.concat([primary.copy(), fallback_use], ignore_index=True)


@st.cache_data(show_spinner=False)
def read_restore_config(_xls):
    import pandas as _pd
    if _xls is None:
        return _pd.DataFrame(columns=["需要还原的部位","品项","原部位","权重值","原部位_标准"])
    try:
        if "部位还原配置" not in _get_sheet_names(_xls):
            return _pd.DataFrame(columns=["需要还原的部位","品项","原部位","权重值","原部位_标准"])
        df = _read_sheet_df(_xls, "部位还原配置")
        if df is None:
            return _pd.DataFrame(columns=["需要还原的部位","品项","原部位","权重值","原部位_标准"])
        df.columns = [str(c).strip() for c in df.columns]
        # 允许列名的宽松匹配
        col_map = {}
        for k in ["需要还原的部位","品项","原部位","权重值","原部位_标准"]:
            for c in df.columns:
                if str(c).strip() == k:
                    col_map[k] = c
                    break
        # 必须列
        need = ["需要还原的部位","品项","原部位","权重值"]
        if not all(k in col_map for k in need):
            return _pd.DataFrame(columns=["需要还原的部位","品项","原部位","权重值","原部位_标准"])
        out = _pd.DataFrame({
            "需要还原的部位": df[col_map["需要还原的部位"]].astype(str).str.strip(),
            "品项": df[col_map["品项"]].astype(str).str.strip(),
            "原部位": df[col_map["原部位"]].astype(str).str.strip(),
            "权重值": _pd.to_numeric(df[col_map["权重值"]], errors="coerce"),
        })
        if "原部位_标准" in col_map:
            out["原部位_标准"] = df[col_map["原部位_标准"]].astype(str).str.strip().where(df[col_map["原部位_标准"]].notna(), None)
        else:
            out["原部位_标准"] = None
        out = out.dropna(subset=["需要还原的部位","品项","原部位","权重值"])
        out = out[out["权重值"]!=0]
        # 别名：将“其中：胸部/胸皮”规范为胸类-胸/胸类-胸皮（若未提供标准列）
        alias = {"其中：胸部":"胸类-胸","其中：胸皮":"胸类-胸皮"}
        out["原部位_标准"] = out["原部位_标准"].where(out["原部位_标准"].notna() & (out["原部位_标准"]!=""), out["原部位"].map(alias))
        return out
    except Exception:
        return _pd.DataFrame(columns=["需要还原的部位","品项","原部位","权重值","原部位_标准"])




def read_restore_mapping_upload(uploaded):
    """Read uploaded restore mapping workbook/csv into code -> target parts."""
    mapping = {}
    if uploaded is None:
        return mapping
    try:
        frames = []
        name = _get_name(uploaded).lower()
        if name.endswith(".csv"):
            raw = _load_raw(uploaded)
            if raw is None:
                return mapping
            frames = [pd.read_csv(io.BytesIO(raw))]
        else:
            xls = _load_excel(uploaded)
            if xls is None:
                return mapping
            for s in _get_sheet_names(xls):
                df = _read_sheet_df(xls, s)
                if df is not None:
                    frames.append(df)

        for df in frames:
            cols = [str(c).strip() for c in df.columns]
            code_col = next((c for c in cols if any(k in c for k in ["\u7269\u6599\u53f7", "\u7269\u6599\u7f16\u7801", "\u7269\u6599\u7f16\u53f7", "\u7269\u6599\u4ee3\u7801", "\u7f16\u7801", "Material", "\u54c1\u9879", "\u7269\u6599"])), None)
            tgt_col = next((c for c in cols if any(k in c for k in ["\u76ee\u6807", "\u8fd8\u539f", "\u53bb\u5411", "\u5206\u914d\u5230", "\u90e8\u4f4d"])), None)
            if not (code_col and tgt_col):
                continue
            subset = df[[code_col, tgt_col]].dropna(subset=[code_col, tgt_col]).copy()
            for _, row in subset.iterrows():
                codes = normalize_code([row[code_col]])
                if not codes:
                    continue
                code = codes[0]
                tgt_raw = str(row[tgt_col]).strip()
                if not tgt_raw:
                    continue
                for sep in ["\uFF0C", "\uFF1B", "/", "\u3001", "|", ";"]:
                    tgt_raw = tgt_raw.replace(sep, ",")
                pieces = [t.strip() for t in tgt_raw.split(",") if t.strip()]
                if not pieces:
                    continue
                existing = mapping.get(code, [])
                for part in pieces:
                    if part not in existing:
                        existing.append(part)
                mapping[code] = existing
        return mapping
    except Exception:
        return {}


def _unify_restore_part(name: str) -> str:
    alias_extra = {
        "\u817f": "\u817f\u7c7b",
        "\u80f8": "\u80f8\u7c7b",
        "\u80f8\u90e8": "\u80f8\u7c7b-\u80f8",
        "\u80f8\u76ae": "\u80f8\u7c7b-\u80f8\u76ae",
        "\u5176\u4e2d\uFF1A\u80f8\u90e8": "\u80f8\u7c7b-\u80f8",
        "\u5176\u4e2d\uFF1A\u80f8\u76ae": "\u80f8\u7c7b-\u80f8\u76ae",
        "\u91cc\u808c": "\u91cc\u808c\u7c7b",
        "\u7fc5": "\u7fc5\u7c7b",
        "\u9e21\u9aa8\u67b6": "\u9aa8\u67b6\u7c7b",
        "\u9aa8\u67b6": "\u9aa8\u67b6\u7c7b",
        "\u9e21\u5934": "\u9e21\u5934\u7c7b",
        "\u9e21\u809d": "\u9e21\u809d\u7c7b",
        "\u9e21\u5fc3": "\u9e21\u5fc3\u7c7b",
        "\u8116": "\u8116\u7c7b",
        "\u9e21\u8116": "\u8116\u7c7b",
        "\u6574\u9e21": "\u6574\u9e21\u7c7b",
        "\u5176\u4ed6\u5185\u810f": "\u5176\u4ed6\u5185\u810f",
        "\u4e0b\u6599": "\u4e0b\u6599\u7c7b",
        "\u4e0b\u6599\u7c7b": "\u4e0b\u6599\u7c7b",
    }
    x = str(name).strip()
    try:
        if 'ALIAS' in globals() and x in ALIAS:
            return ALIAS[x]
    except Exception:
        pass
    return alias_extra.get(x, x)


def _restore_lw_on(df_lw, day_value):
    val = float("nan")
    try:
        if df_lw is not None and not df_lw.empty:
            dcol = next((c for c in ["\u65e5\u671f", "\u4ea4\u9e21\u65e5\u671f", "\u8bb0\u5e10\u65e5\u671f", "\u8bb0\u8d26\u65e5\u671f", "\u51ed\u8bc1\u65e5\u671f", "\u8fc7\u8d26\u65e5\u671f"] if c in df_lw.columns), None)
            vcol = next((c for c in ["\u6bdb\u9e21\u51c0\u91cd(kg)", "\u6bdb\u9e21\u51c0\u91cd", "\u51c0\u91cd", "\u51c0\u91cd(kg)"] if c in df_lw.columns), None)
            if dcol and vcol:
                _lw = df_lw[[dcol, vcol]].copy()
                _lw.columns = ["\u65e5\u671f", "_lw"]
                _lw["\u65e5\u671f"] = pd.to_datetime(_lw["\u65e5\u671f"], errors="coerce").dt.normalize()
                val = _lw.loc[_lw["\u65e5\u671f"] == day_value, "_lw"].sum()
    except Exception:
        val = float("nan")
    return val


def _build_restore_rate_dict(ov_slice, lw_value):
    rate_df = ov_slice.groupby("\u9879\u76ee", as_index=False)["\u4ea7\u91cf(kg)"].sum()
    if rate_df.empty or not (pd.notna(lw_value) and lw_value > 0):
        return {}
    rate_df["_rate"] = rate_df["\u4ea7\u91cf(kg)"] / lw_value
    return {
        row["\u9879\u76ee"]: row["_rate"]
        for _, row in rate_df.iterrows()
        if pd.notna(row["_rate"]) and row["_rate"] > 0
    }


def _build_restore_period_weight_dict(overview, start, end):
    if overview is None or getattr(overview, "empty", True):
        return {}
    try:
        dates = pd.to_datetime(overview["\u65e5\u671f"], errors="coerce").dt.normalize()
        scope = overview.loc[(dates >= start) & (dates <= end), ["\u9879\u76ee", "\u4ea7\u91cf(kg)"]].copy()
        if scope.empty:
            return {}
        scope["\u9879\u76ee"] = scope["\u9879\u76ee"].map(_unify_restore_part)
        scope["\u4ea7\u91cf(kg)"] = pd.to_numeric(scope["\u4ea7\u91cf(kg)"], errors="coerce")
        weights = scope.groupby("\u9879\u76ee", as_index=False)["\u4ea7\u91cf(kg)"].sum(min_count=1)
        return {
            str(row["\u9879\u76ee"]).strip(): float(row["\u4ea7\u91cf(kg)"])
            for _, row in weights.iterrows()
            if pd.notna(row["\u4ea7\u91cf(kg)"]) and float(row["\u4ea7\u91cf(kg)"]) > 0
        }
    except Exception:
        return {}


def _exclude_fixed_yield_from_restore_weights(overview, minors):
    if minors is None or not {"日期", "子类", "部位大类", "产量(kg)"}.issubset(minors.columns):
        return overview
    fixed = minors.loc[
        minors["子类"].isin(BONELESS_YIELDS)
        & minors["部位大类"].isin(BONELESS_PARTS),
        ["日期", "部位大类", "产量(kg)"],
    ].rename(columns={"部位大类": "项目"})
    if fixed.empty:
        return overview
    chest = fixed.loc[fixed["项目"].isin(["胸类-胸", "胸类-胸皮"])].assign(项目="胸类")
    deductions = pd.concat([fixed, chest]).groupby(["日期", "项目"])["产量(kg)"].sum()
    weight_base = overview.copy()
    deduction = pd.MultiIndex.from_frame(weight_base[["日期", "项目"]]).map(deductions)
    weight_base["产量(kg)"] -= deduction.fillna(0.0)
    return weight_base


def _build_nearest_valid_restore_weight_dict(overview, df_lw, day_value, start, end):
    if overview is None or getattr(overview, "empty", True):
        return {}
    try:
        dates = pd.to_datetime(overview["\u65e5\u671f"], errors="coerce").dropna().dt.normalize().unique()
        candidates = [
            pd.Timestamp(d).normalize()
            for d in dates
            if pd.Timestamp(d).normalize() >= start and pd.Timestamp(d).normalize() <= end
            and pd.notna(_restore_lw_on(df_lw, pd.Timestamp(d).normalize()))
            and float(_restore_lw_on(df_lw, pd.Timestamp(d).normalize())) > 0
        ]
        candidates.sort(key=lambda d: (abs((d - day_value).days), d > day_value, d))
        if not candidates:
            return {}
        nearest = candidates[0]
        return _build_restore_period_weight_dict(overview, nearest, nearest)
    except Exception:
        return {}


def _select_restore_weight_dict(targets, *weight_candidates):
    for weights in weight_candidates:
        if not weights:
            continue
        valid_targets = [t for t in targets if float(weights.get(t, 0.0)) > 0]
        if valid_targets:
            return weights, valid_targets
    return {}, []


def _calc_restore_maps_for_day(
    overview,
    minors,
    df_lw,
    day_value,
    restore_mapping,
    missing_lw_whole_chicken_weights=None,
    nearest_valid_weights=None,
    weight_overview=None,
):
    ov_day = overview[overview["\u65e5\u671f"] == day_value][["\u9879\u76ee", "\u4ea7\u91cf(kg)", "\u542b\u7a0e\u91d1\u989d", "\u542b\u7a0e\u5355\u4ef7"]].copy()
    if ov_day.empty:
        return {}, {}, float("nan"), ov_day
    ov_day["\u9879\u76ee"] = ov_day["\u9879\u76ee"].map(_unify_restore_part)

    lw_day = _restore_lw_on(df_lw, day_value)
    has_valid_lw = pd.notna(lw_day) and float(lw_day) > 0
    if not has_valid_lw and not (missing_lw_whole_chicken_weights or nearest_valid_weights):
        return {}, {}, lw_day, ov_day

    if weight_overview is None:
        weight_overview = _exclude_fixed_yield_from_restore_weights(overview, minors)
    weight_day = weight_overview.loc[weight_overview["日期"].eq(day_value), ["项目", "产量(kg)"]].copy()
    weight_day["项目"] = weight_day["项目"].map(_unify_restore_part)
    rate_dict = _build_restore_rate_dict(weight_day, lw_day) if has_valid_lw else {}
    if has_valid_lw and not rate_dict:
        return {}, {}, lw_day, ov_day
    if minors is None or minors.empty or not restore_mapping:
        return {}, {}, lw_day, ov_day

    try:
        day_norm = pd.to_datetime(minors["\u65e5\u671f"], errors="coerce").dt.normalize()
        minors_day = minors.loc[day_norm == day_value].copy()
    except Exception:
        minors_day = pd.DataFrame()
    if minors_day.empty:
        return {}, {}, lw_day, ov_day

    code_col = "\u5b50\u7c7b" if "\u5b50\u7c7b" in minors_day.columns else None
    if code_col is None:
        for cand in ["\u54c1\u9879", "\u7269\u6599\u53f7", "\u540d\u79f0", "\u7269\u6599"]:
            if cand in minors_day.columns:
                code_col = cand
                break
    if code_col is None or "\u90e8\u4f4d\u5927\u7c7b" not in minors_day.columns:
        return {}, {}, lw_day, ov_day

    minors_day[code_col] = minors_day[code_col].astype(str).str.strip()
    minors_day = minors_day.loc[~minors_day[code_col].isin(BONELESS_YIELDS)].copy()
    minors_day["\u90e8\u4f4d\u5927\u7c7b"] = minors_day["\u90e8\u4f4d\u5927\u7c7b"].map(_unify_restore_part)
    grouped = minors_day.groupby(["\u90e8\u4f4d\u5927\u7c7b", code_col], as_index=False)["\u4ea7\u91cf(kg)"].sum()

    code_qty = {}
    code_part = {}
    for _, row in grouped.iterrows():
        code_raw = row[code_col]
        restore_part = row["\u90e8\u4f4d\u5927\u7c7b"]
        qty = float(row["\u4ea7\u91cf(kg)"]) if pd.notna(row["\u4ea7\u91cf(kg)"]) else 0.0
        if qty == 0:
            continue
        if not has_valid_lw and restore_part != "\u6574\u9e21\u7c7b":
            continue
        normed_code = normalize_code([code_raw])
        canon_code = normed_code[0] if normed_code else str(code_raw).strip()
        targets_raw = restore_mapping.get(canon_code, [])
        if not targets_raw:
            continue
        targets = [_unify_restore_part(t) for t in targets_raw if t]
        weights, valid_targets = _select_restore_weight_dict(
            targets,
            rate_dict if has_valid_lw else missing_lw_whole_chicken_weights,
            nearest_valid_weights if not has_valid_lw else None,
        )
        if not valid_targets:
            continue
        code_qty[canon_code] = code_qty.get(canon_code, 0.0) + qty
        code_part[canon_code] = restore_part

    bone_rate_total = 0.0
    for code_k, qty_k in code_qty.items():
        if has_valid_lw and code_part.get(code_k) == "\u9aa8\u67b6\u7c7b" and qty_k:
            bone_rate_total += qty_k / lw_day

    inc_map = {}
    removed_map = {}
    for _, row in grouped.iterrows():
        restore_part = row["\u90e8\u4f4d\u5927\u7c7b"]
        code_raw = row[code_col]
        qty = float(row["\u4ea7\u91cf(kg)"]) if pd.notna(row["\u4ea7\u91cf(kg)"]) else 0.0
        if qty == 0:
            continue
        if not has_valid_lw and restore_part != "\u6574\u9e21\u7c7b":
            continue
        normed_code = normalize_code([code_raw])
        canon_code = normed_code[0] if normed_code else str(code_raw).strip()
        targets_raw = restore_mapping.get(canon_code, [])
        if not targets_raw:
            continue
        targets = [_unify_restore_part(t) for t in targets_raw if t]
        weights, valid_targets = _select_restore_weight_dict(
            targets,
            rate_dict if has_valid_lw else missing_lw_whole_chicken_weights,
            nearest_valid_weights if not has_valid_lw else None,
        )
        if not valid_targets:
            continue

        use_bone_rule = (restore_part == "\u9aa8\u67b6\u7c7b")
        sum_target_rates = sum(weights[t] for t in valid_targets)
        if use_bone_rule:
            adj_rates = {}
            for t in valid_targets:
                adj_rate = weights[t]
                if t == "\u9aa8\u67b6\u7c7b":
                    adj_rate = adj_rate - bone_rate_total
                if adj_rate > 0:
                    adj_rates[t] = adj_rate
            denom = sum(adj_rates.values())
            if denom <= 0:
                continue
            removed_map[restore_part] = removed_map.get(restore_part, 0.0) + qty
            for t, adj_rate in adj_rates.items():
                share = adj_rate / denom
                inc = qty * share
                inc_map[t] = inc_map.get(t, 0.0) + inc
            continue

        if sum_target_rates <= 0:
            continue
        removed_map[restore_part] = removed_map.get(restore_part, 0.0) + qty
        base_qty = qty / sum_target_rates
        for t in valid_targets:
            rate_val = weights[t]
            inc = base_qty * rate_val
            inc_map[t] = inc_map.get(t, 0.0) + inc

    return inc_map, removed_map, lw_day, ov_day


def _combine_restored_qty_map(qty_map):
    out = {str(k).strip(): float(v) for k, v in (qty_map or {}).items() if pd.notna(v)}
    chest_parts = ["\u80f8\u7c7b-\u80f8", "\u80f8\u7c7b-\u80f8\u76ae"]
    if "\u80f8\u7c7b" not in out and any(p in out for p in chest_parts):
        out["\u80f8\u7c7b"] = sum(out.get(p, 0.0) for p in chest_parts)
    combo_parts = ["\u9e21\u5934\u7c7b", "\u8116\u7c7b", "\u9aa8\u67b6\u7c7b"]
    if "\u9e21\u5934+\u9e21\u8116+\u9aa8\u67b6" not in out and any(p in out for p in combo_parts):
        out["\u9e21\u5934+\u9e21\u8116+\u9aa8\u67b6"] = sum(out.get(p, 0.0) for p in combo_parts)
    bone_neck_parts = ["\u9aa8\u67b6\u7c7b", "\u8116\u7c7b"]
    if "\u9aa8\u67b6+\u9e21\u8116" not in out and any(p in out for p in bone_neck_parts):
        out["\u9aa8\u67b6+\u9e21\u8116"] = sum(out.get(p, 0.0) for p in bone_neck_parts)
    return out


def _compute_restored_main_side_qty_amt_for_period(
    overview,
    minors,
    df_lw,
    restore_mapping,
    start,
    end,
    allow_missing_lw_whole_chicken=False,
):
    if overview is None or overview.empty:
        return np.nan, np.nan, np.nan, np.nan

    mask = (overview["日期"] >= start) & (overview["日期"] <= end)
    seg = overview.loc[mask, ["日期", "项目", "产量(kg)", "含税金额"]].copy()
    if seg.empty:
        return np.nan, np.nan, np.nan, np.nan

    seg["项目"] = seg["项目"].map(_unify_restore_part)
    seg["日期"] = pd.to_datetime(seg["日期"], errors="coerce").dt.normalize()
    seg["产量(kg)"] = pd.to_numeric(seg["产量(kg)"], errors="coerce")
    seg["含税金额"] = pd.to_numeric(seg["含税金额"], errors="coerce")
    seg = seg.dropna(subset=["日期"])
    if seg.empty:
        return np.nan, np.nan, np.nan, np.nan

    dynamic_base = _dynamic_base_projects(seg["项目"])
    base_scope = seg[seg["项目"].isin(dynamic_base)].copy()
    if base_scope.empty:
        return np.nan, np.nan, np.nan, np.nan

    period_proj = base_scope.groupby("项目", as_index=False)[["产量(kg)", "含税金额"]].sum(min_count=1)
    export_qty_by_part = {}
    if minors is not None and {"日期", "子类", "部位大类", "产量(kg)"}.issubset(minors.columns):
        export_rows = minors.loc[
            minors["子类"].isin(BONELESS_YIELDS)
            & minors["日期"].between(start, end)
        ]
        export_qty_by_part = export_rows.groupby("部位大类")["产量(kg)"].sum().to_dict()
        export_qty_by_part = _combine_restored_qty_map(export_qty_by_part)
    qty_map = {}
    amt_map = {}
    unit_map = {}
    for _, row in period_proj.iterrows():
        proj = str(row["项目"]).strip()
        qty = float(row["产量(kg)"]) if pd.notna(row["产量(kg)"]) else 0.0
        amt = float(row["含税金额"]) if pd.notna(row["含税金额"]) else 0.0
        qty_map[proj] = qty
        amt_map[proj] = amt
        priced_qty = qty - export_qty_by_part.get(proj, 0.0)
        unit_map[proj] = amt / priced_qty if priced_qty != 0 else np.nan

    weight_overview = _exclude_fixed_yield_from_restore_weights(overview, minors)
    period_weights = (
        _build_restore_period_weight_dict(weight_overview, start, end)
        if allow_missing_lw_whole_chicken
        else {}
    )
    delta_acc = {}
    for day_value in sorted(base_scope["日期"].dropna().unique()):
        day_ts = pd.Timestamp(day_value).normalize()
        nearest_weights = (
            _build_nearest_valid_restore_weight_dict(weight_overview, df_lw, day_ts, start, end)
            if allow_missing_lw_whole_chicken
            else {}
        )
        inc_map, removed_map, _, ov_day = _calc_restore_maps_for_day(
            overview,
            minors,
            df_lw,
            day_ts,
            restore_mapping,
            missing_lw_whole_chicken_weights=period_weights,
            nearest_valid_weights=nearest_weights,
            weight_overview=weight_overview,
        )
        if ov_day is None or ov_day.empty:
            continue
        for proj in (set(inc_map) | set(removed_map)):
            delta_acc[proj] = delta_acc.get(proj, 0.0) + float(inc_map.get(proj, 0.0)) - float(removed_map.get(proj, 0.0))

    restored_qty_map = {}
    for proj in (set(qty_map) | set(delta_acc)):
        restored_qty_map[proj] = float(qty_map.get(proj, 0.0)) + float(delta_acc.get(proj, 0.0))
    if "\u80f8\u7c7b" in qty_map:
        chest_delta = sum(float(delta_acc.get(proj, 0.0)) for proj in ("\u80f8\u7c7b-\u80f8", "\u80f8\u7c7b-\u80f8\u76ae"))
        restored_qty_map["\u80f8\u7c7b"] = float(qty_map.get("\u80f8\u7c7b", 0.0)) + chest_delta
    restored_qty_map = _combine_restored_qty_map(restored_qty_map)

    main_projects = _dynamic_main_projects(base_scope["项目"]) & dynamic_base
    total_qty = sum(float(qty_map.get(proj, 0.0)) for proj in dynamic_base)
    restored_total_qty = sum(float(restored_qty_map.get(proj, qty_map.get(proj, 0.0))) for proj in dynamic_base)
    total_qty_for_value = restored_total_qty if restored_total_qty > 0 else total_qty

    main_qty_total = sum(float(restored_qty_map.get(proj, qty_map.get(proj, 0.0))) for proj in main_projects)
    side_qty_total = (float(total_qty_for_value) - float(main_qty_total)) if pd.notna(total_qty_for_value) and pd.notna(main_qty_total) else np.nan

    main_amt_total = 0.0
    have_main_amt = False
    for proj in sorted(main_projects):
        unit = unit_map.get(proj, np.nan)
        qty_val = float(restored_qty_map.get(proj, qty_map.get(proj, 0.0)))
        if pd.notna(unit) or proj in export_qty_by_part:
            have_main_amt = True
            main_amt_total += amt_map.get(proj, 0.0)
            if pd.notna(unit):
                main_amt_total += float(unit) * (qty_val - qty_map.get(proj, 0.0))
    if not have_main_amt:
        main_amt_total = np.nan

    total_amt = sum(float(amt_map.get(proj, 0.0)) for proj in dynamic_base)
    side_amt_total = (float(total_amt) - float(main_amt_total)) if (pd.notna(total_amt) and pd.notna(main_amt_total)) else np.nan

    return (
        float(main_qty_total) if pd.notna(main_qty_total) else np.nan,
        float(main_amt_total) if pd.notna(main_amt_total) else np.nan,
        float(side_qty_total) if pd.notna(side_qty_total) else np.nan,
        float(side_amt_total) if pd.notna(side_amt_total) else np.nan,
    )


def _build_main_side_rows(
    seg,
    total_qty,
    total_amt,
    total_sale,
    overview_all=None,
    minors=None,
    df_lw=None,
    restore_mapping=None,
    start=None,
    end=None,
    allow_missing_lw_whole_chicken=False,
):
    columns = ["项目", "产量(kg)", "销量(kg)", "产成率%", "含税金额", "含税单价"]
    if seg is None or seg.empty:
        return pd.DataFrame(columns=columns)

    base_projects = _dynamic_base_projects(seg["项目"])
    main_projects = _dynamic_main_projects(seg["项目"])
    base_scope = seg[seg["项目"].isin(base_projects)].copy()
    if base_scope.empty:
        return pd.DataFrame(columns=columns)

    main_scope = base_scope[base_scope["项目"].isin(main_projects)].copy()
    side_scope = base_scope[~base_scope["项目"].isin(main_projects)].copy()

    def _sum_col(frame, col):
        if col not in frame.columns:
            return np.nan
        val = pd.to_numeric(frame[col], errors="coerce").sum(min_count=1)
        return float(val) if pd.notna(val) else np.nan

    main_qty = _sum_col(main_scope, "产量(kg)")
    main_amt = _sum_col(main_scope, "含税金额")
    main_sale = _sum_col(main_scope, "销量(kg)")
    side_qty = _sum_col(side_scope, "产量(kg)")
    side_amt = _sum_col(side_scope, "含税金额")
    side_sale_direct = _sum_col(side_scope, "销量(kg)")

    restored_main_qty = restored_main_amt = restored_side_qty = restored_side_amt = np.nan
    if (
        overview_all is not None
        and not getattr(overview_all, "empty", True)
        and start is not None
        and end is not None
    ):
        restored_main_qty, restored_main_amt, restored_side_qty, restored_side_amt = (
            _compute_restored_main_side_qty_amt_for_period(
                overview_all,
                minors,
                df_lw,
                restore_mapping,
                start,
                end,
                allow_missing_lw_whole_chicken=allow_missing_lw_whole_chicken,
            )
        )

    if pd.notna(restored_main_qty):
        main_qty = float(restored_main_qty)
    if pd.notna(restored_main_amt):
        main_amt = float(restored_main_amt)
    if pd.notna(restored_side_qty):
        side_qty = float(restored_side_qty)
    if pd.notna(restored_side_amt):
        side_amt = float(restored_side_amt)

    if pd.notna(total_qty) and pd.notna(main_qty):
        side_qty = float(total_qty) - float(main_qty)
    if pd.notna(total_amt) and pd.notna(main_amt):
        side_amt = float(total_amt) - float(main_amt)

    if pd.notna(total_sale) and pd.notna(main_sale):
        side_sale = float(total_sale) - float(main_sale)
        if side_sale < -1e-9:
            side_sale = side_sale_direct
    else:
        side_sale = side_sale_direct

    total_qty_for_value = total_qty
    if not (pd.notna(total_qty_for_value) and total_qty_for_value > 0):
        parts = [float(v) for v in (main_qty, side_qty) if pd.notna(v)]
        total_qty_for_value = sum(parts) if parts else np.nan

    total_unit = (
        float(total_amt) / float(total_qty)
        if (pd.notna(total_amt) and pd.notna(total_qty) and float(total_qty) != 0.0)
        else np.nan
    )
    main_unit = _component_value_unit(total_qty_for_value, main_amt)
    side_unit = _side_component_value_unit(total_unit, main_unit, total_qty_for_value, side_amt)

    rows = pd.DataFrame(
        [
            {
                "项目": "主产品",
                "产量(kg)": main_qty,
                "销量(kg)": main_sale,
                "产成率%": np.nan,
                "含税金额": main_amt,
                "含税单价": main_unit,
            },
            {
                "项目": "副产品",
                "产量(kg)": side_qty,
                "销量(kg)": side_sale,
                "产成率%": np.nan,
                "含税金额": side_amt,
                "含税单价": side_unit,
            },
        ]
    )
    if "日期" in seg.columns:
        row_date = pd.to_datetime(start if start is not None else seg["日期"].iloc[0], errors="coerce")
        rows.insert(0, "日期", row_date)
    return rows


def _sku_display_rows(minors):
    """仅在 SKU 展示副本中将整鸡金额转到部位行，避免重复汇总。"""
    out = minors.copy()
    fixed = out["子类"].isin(BONELESS_YIELDS)
    if not fixed.any():
        return out
    rows = out.loc[fixed]
    source = rows["部位大类"].eq("整鸡类")
    parts = rows["部位大类"].isin(BONELESS_PARTS)
    keys = [rows["日期"], rows["子类"]]
    qty = rows["产量(kg)"].where(parts).groupby(keys).transform("sum")
    amount = rows["含税金额"].where(source).groupby(keys).transform("sum", min_count=1)
    valid = qty.ne(0) & amount.notna()
    idx = rows.index[parts & valid]
    price = amount.loc[idx] / qty.loc[idx]
    out.loc[idx, "含税单价"] = price
    out.loc[idx, "含税金额"] = rows.loc[idx, "产量(kg)"] * price
    return out.drop(index=rows.index[source & valid & rows["产量(kg)"].eq(0)])


def restore_export_boneless_chicken_yield(production):
    columns = ["日期", "项目", "物料号", "产量(kg)", "含税金额"]
    source = production.assign(
        项目="整鸡类",
        **{"含税金额": production["产量(kg)"] * production["综合单价_filled"], "产量(kg)": 0.0},
    )
    parts = [
        rows.assign(项目=part, **{"产量(kg)": rows["产量(kg)"] * ratio, "含税金额": 0.0})
        for code, rows in production.groupby("物料号", sort=False)
        for part, ratio in BONELESS_YIELDS[code].items()
    ]
    return pd.concat([frame[columns] for frame in [source, *parts]], ignore_index=True)


def apply_part_allocation(m_code_daily, alloc_long, code2major):
    """
    有‘日期’→只在该日生效；‘日期’空→默认通用（整月）。
    层级：按日 > 默认(通用) > 一对一映射。
    修复点：通用规则合并时去掉分摊表的“日期”列，避免合并后出现 日期_x/日期_y 导致 KeyError。
    """
    import pandas as pd, numpy as np
    if m_code_daily is None or m_code_daily.empty:
        return pd.DataFrame(columns=["日期","项目","物料号","产量(kg)","含税金额"])

    base = m_code_daily.copy()
    base["含税金额"] = base["产量(kg)"] * base["综合单价_filled"]

    if alloc_long is None or alloc_long.empty:
        base["项目"] = base["物料号"].map(code2major)
        return base[["日期","项目","物料号","产量(kg)","含税金额"]]

    day_alloc = alloc_long[alloc_long["日期"].notna()].copy()
    mon_alloc = alloc_long[alloc_long["日期"].isna()].copy()

    parts = []

    # 1) 按日分摊（精确匹配 日期+物料号）
    if not day_alloc.empty:
        a = base.merge(day_alloc, on=["日期","物料号"], how="inner")
        if not a.empty:
            a["产量(kg)"] = a["产量(kg)"] * a["权重"]
            a["含税金额"] = a["含税金额"] * a["权重"]
            parts.append(a[["日期","项目","物料号","产量(kg)","含税金额"]])

    # 2) 默认通用（对未覆盖的行，按 物料号 套用）
    if not mon_alloc.empty:
        # 关键：去掉 mon_alloc 的“日期”列，避免 merge 后出现 日期_x/日期_y
        mon_alloc_nodate = mon_alloc.drop(columns=["日期"], errors="ignore").copy()

        if parts:
            used = pd.concat(parts, ignore_index=True)[["日期","物料号"]].drop_duplicates()
            rem = base.merge(used, on=["日期","物料号"], how="left", indicator=True)
            rem = rem[rem["_merge"]=="left_only"].drop(columns="_merge")
        else:
            rem = base

        b = rem.merge(mon_alloc_nodate, on=["物料号"], how="inner")

        if "日期_x" in b.columns and "日期" not in b.columns:
            b = b.rename(columns={"日期_x":"日期"})
        if "日期_y" in b.columns:
            b = b.drop(columns=["日期_y"])

        if not b.empty:
            b["产量(kg)"] = b["产量(kg)"] * b["权重"]
            b["含税金额"] = b["含税金额"] * b["权重"]
            parts.append(b[["日期","项目","物料号","产量(kg)","含税金额"]])

    # 3) 仍未命中 → 回落到一对一映射
    if parts:
        covered = pd.concat(parts, ignore_index=True)[["日期","物料号"]].drop_duplicates()
        rest = base.merge(covered, on=["日期","物料号"], how="left", indicator=True)
        rest = rest[rest["_merge"]=="left_only"].drop(columns="_merge")
    else:
        rest = base

    if not rest.empty:
        rest["项目"] = rest["物料号"].map(code2major)
        parts.append(rest[["日期","项目","物料号","产量(kg)","含税金额"]])

    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["日期","项目","物料号","产量(kg)","含税金额"]
    )


def build_overview_table_for_day(
    overview,
    sel,
    df_lw,
    total_qty_df=None,
    pr_raw=None,
    percent_as_text=True,
    round_values=True,
    minors=None,
    restore_mapping=None,
    show_export_chicken_before_restoration=False,
):
    """构造指定日期的“总览”展示表（含胸类合并、总计、产成率显示）。"""
    import pandas as pd, numpy as np
    if overview is None or overview.empty or sel is None:
        return pd.DataFrame()
    try:
        sel_dt = pd.to_datetime(sel, errors="coerce").normalize()
    except Exception:
        return pd.DataFrame()
    if pd.isna(sel_dt):
        return pd.DataFrame()

    ov_all = overview.copy()
    ov_all["_日期_norm"] = pd.to_datetime(ov_all["日期"], errors="coerce").dt.normalize()
    ov = ov_all[ov_all["_日期_norm"] == sel_dt].drop(columns="_日期_norm", errors="ignore")
    if ov.empty:
        return pd.DataFrame()

    must = pd.DataFrame({"日期": sel_dt, "项目": SPECIFIED})
    ov = must.merge(ov, on=["日期","项目"], how="left")
    for c in ["产量(kg)","销量(kg)","产成率%","含税金额","含税单价"]:
        if c not in ov.columns:
            ov[c] = np.nan
    ov["产量(kg)"] = ov["产量(kg)"].fillna(0.0)
    ov["销量(kg)"] = ov["销量(kg)"].fillna(0.0)
    ov["含税金额"] = ov["含税金额"].fillna(0.0)
    ov["含税单价"] = ov["含税单价"].fillna(0.0)

    others = overview[(pd.to_datetime(overview["日期"], errors="coerce").dt.normalize() == sel_dt) & (~overview["项目"].isin(SPECIFIED))].copy()
    try:
        others["项目"] = pd.Categorical(others["项目"], categories=[x for x in ORDER if x not in SPECIFIED], ordered=True)
        others = others.sort_values("项目")
    except Exception:
        pass
    if "销量(kg)" in others.columns:
        others["销量(kg)"] = others["销量(kg)"].fillna(0.0)

    base_today = pd.concat([ov, others], ignore_index=True)
    dynamic_base = set(BASE_FOR_TOTAL)
    present = set(base_today["项目"].dropna().astype(str).unique())
    if "胸类" in present:
        dynamic_base.discard("胸类-胸")
        dynamic_base.discard("胸类-胸皮")
        dynamic_base.add("胸类")
    else:
        dynamic_base.discard("胸类")
    base_today_no_combo = base_today[base_today["项目"].isin(dynamic_base)]
    tot_qty = base_today_no_combo["产量(kg)"].sum(min_count=1)
    # 总计-销量：按全量销量口径（销售净重 + 调理品数量取绝对值后汇总）
    # 总计-销量：全量销量口径（销售净重 + 调理品数量取绝对值），不依赖部位映射
    if total_qty_df is not None and not getattr(total_qty_df, "empty", True):
        tq = total_qty_df.copy()
        tq["日期"] = pd.to_datetime(tq["日期"], errors="coerce").dt.normalize()
        tot_sale = pd.to_numeric(tq.loc[tq["日期"] == sel_dt, "总销量(kg)"], errors="coerce").sum(min_count=1)
    else:
        tot_sale = base_today["销量(kg)"].sum(min_count=1) if "销量(kg)" in base_today.columns else np.nan
    tot_amt = base_today_no_combo["含税金额"].sum(min_count=1)
    tot_unit = (tot_amt / tot_qty) if (pd.notna(tot_qty) and tot_qty > 0) else 0.0

    main_side_rows = _build_main_side_rows(
        base_today,
        tot_qty,
        tot_amt,
        tot_sale,
        overview_all=overview,
        minors=minors,
        df_lw=df_lw,
        restore_mapping=restore_mapping,
        start=sel_dt,
        end=sel_dt,
    )

    total_row = pd.DataFrame({
        "日期": [sel_dt],
        "项目": ["总计"],
        "产量(kg)": [float(tot_qty) if pd.notna(tot_qty) else 0.0],
        "销量(kg)": [float(tot_sale) if pd.notna(tot_sale) else 0.0],
        "含税金额": [float(tot_amt) if pd.notna(tot_amt) else 0.0],
        "含税单价": [float(tot_unit)],
        "产成率%": [np.nan],
    })
    final_ov = pd.concat([base_today, main_side_rows, total_row], ignore_index=True)
    if show_export_chicken_before_restoration and minors is not None and not minors.empty:
        daily_detail = minors.loc[minors["日期"].eq(sel_dt)].rename(
            columns={"子类": "物料号", "部位大类": "项目"}
        )
        final_ov = _show_export_chicken_before_restoration(final_ov, daily_detail)
    disp = _attach_rate_display(final_ov, df_lw).copy()
    for _c in ["产量(kg)","销量(kg)","产成率%","含税金额","含税单价"]:
        if _c in disp.columns:
            disp[_c] = pd.to_numeric(disp[_c], errors="coerce")
            if round_values:
                disp[_c] = disp[_c].round(2)
    if "日期" in disp.columns:
        disp["日期"] = pd.to_datetime(disp["日期"], errors="coerce").dt.strftime("%Y-%m-%d")
    _order_cols = ["日期", "项目", "产量(kg)", "销量(kg)", "产成率%", "含税金额", "含税单价"]
    disp = disp[[c for c in _order_cols if c in disp.columns]]
    if percent_as_text and "产成率%" in disp.columns:
        disp["产成率%"] = disp["产成率%"].apply(lambda v: "" if pd.isna(v) else f"{float(v):.2f}%")
    return disp

# ===== UI =====
st.sidebar.header("数据源（请上传）")
st.sidebar.markdown("上传文件")
prod_upload = st.sidebar.file_uploader("产量", type=["xlsx","xls"])
external_proc_upload = st.sidebar.file_uploader("外采加工产量（仅产销率）", type=["xlsx","xls"], accept_multiple_files=True)
sale_upload = st.sidebar.file_uploader("销量", type=["xlsx","xls"], accept_multiple_files=True)
trans_upload = st.sidebar.file_uploader("转调理品原料（可选）", type=["xlsx","xls"])
transfer_upload = st.sidebar.file_uploader("转调拨/调拨宫产量", type=["xlsx","xls"])
lw_upload    = st.sidebar.file_uploader("净重", type=["xlsx","xls","csv"])
shed_arrival_upload = st.sidebar.file_uploader("棚前到场（可选）", type=["xlsx","xls","csv"])
bom_upload   = st.sidebar.file_uploader("物料清单", type=["xlsx","xls","csv"])
manual_price = st.sidebar.file_uploader("补价表（可选上传）", type=["xlsx","xls","csv"])
alloc_file  = st.sidebar.file_uploader("部位分摊表（可选上传）", type=["xlsx","xls","csv"])
chest_cartilage_ratio_file = st.sidebar.file_uploader("胸软骨占比表（可选上传）", type=["xlsx","xls","csv"])

required_main = [("产量", prod_upload), ("销量", sale_upload), ("净重", lw_upload), ("物料清单", bom_upload)]
missing_main = [name for name, up in required_main if (up is None or (isinstance(up, list) and len(up) == 0))]
if missing_main:
    st.error(f"请上传：{', '.join(missing_main)} 文件。")
    st.stop()

xls, load_errors = build_main_sheet_bundle(prod_upload, sale_upload, trans_upload, transfer_upload)
manual_month_df = read_manual_month_price(manual_price)
df_lw      = read_liveweight(lw_upload)
external_proc_qty_df = read_external_processing_qty(external_proc_upload)
if external_proc_upload and (external_proc_qty_df is None or external_proc_qty_df.empty):
    st.warning("已上传“外采加工产量”文件，但未识别到日期/数量列（支持：收货日期+收货数量，或产量表同格式）。")
shed_arrival_df = read_shed_arrival(shed_arrival_upload)
df_lw = merge_liveweight_with_arrival(df_lw, shed_arrival_df)
if shed_arrival_upload is not None and (shed_arrival_df is None or shed_arrival_df.empty):
    st.warning("已上传“棚前到场”文件，但未识别到“日期”或“棚前-到场”列，数据未生效。")
code2major, code2desc = read_bom_mapping(bom_upload)

alloc_long = read_part_allocation(alloc_file)
chest_cartilage_rules = read_chest_cartilage_structure_ratio(chest_cartilage_ratio_file)

if load_errors:
    for msg in load_errors:
        st.warning(msg)
if xls is None:
    st.error("请上传完整的主数据文件（产量/销量）。")
    st.stop()
if df_lw is None or df_lw.empty:
    st.error("未上传或未读取到净重文件，无法继续。")
    st.stop()
if not code2major:
    st.error("未上传或未读取到物料清单，无法继续。")
    st.stop()

overview, minors = build_overview(xls, code2major, df_lw, manual_month_df, alloc_long, chest_cartilage_rules)

# 导出所需表的占位
export_core_summary = pd.DataFrame()
export_daily_overview = pd.DataFrame()
export_month_cum = pd.DataFrame()
export_restore_day = pd.DataFrame()
export_restore_month = pd.DataFrame()
export_minors = pd.DataFrame()
export_month_code_detail = pd.DataFrame()
summary_disp = pd.DataFrame()
core_summary_placeholder = None

st.subheader("总览")
if overview is None or overview.empty:
    st.error("主数据中未读取到任何有效的产量记录，请检查“产量”工作表及列名（日期/物料/数量）。")
    st.stop()
else:
    # 选择日期优先使用销量口径日期；并按月展开为完整日历日（支持选择当月末）
    days = []
    try:
        _sale_days_df = build_daily_total_qty(xls)
        if _sale_days_df is not None and not getattr(_sale_days_df, "empty", True):
            _anchor_days = pd.to_datetime(_sale_days_df["日期"], errors="coerce").dropna().dt.normalize()
        else:
            _anchor_days = pd.to_datetime(overview["日期"], errors="coerce").dropna().dt.normalize()
    except Exception:
        _anchor_days = pd.to_datetime(overview["日期"], errors="coerce").dropna().dt.normalize()

    if len(_anchor_days) > 0:
        _months = sorted(_anchor_days.dt.to_period("M").unique())
        _all_days = []
        for _m in _months:
            _m_start = _m.to_timestamp(how="start").normalize()
            _m_end = _m.to_timestamp(how="end").normalize()
            _all_days.extend(list(pd.date_range(_m_start, _m_end, freq="D")))
        days = sorted(pd.to_datetime(pd.Series(_all_days), errors="coerce").dropna().dt.normalize().unique())
    else:
        days = sorted(pd.to_datetime(overview["日期"].dropna().unique()))
    sel  = st.selectbox("选择日期", days, index=len(days)-1 if days else 0, format_func=lambda d: pd.to_datetime(d).strftime("%Y-%m-%d"))

    # === 顶部关键指标汇总（当日 / 本月累计 / 上月全月） ===
    try:
        sel_dt = pd.to_datetime(sel).normalize()
        month_start = sel_dt.replace(day=1)
        prev_month_end = month_start - pd.Timedelta(days=1)
        prev_month_start = prev_month_end.replace(day=1)

        # 标准化净重表，便于区间聚合
        lw_dcol = next((c for c in ["日期","交鸡日期","记帐日期","记账日期","凭证日期","过账日期"] if c in df_lw.columns), None)
        lw_wcol = next((c for c in ["毛鸡净重(kg)","毛鸡净重","净重","净重(kg)"] if c in df_lw.columns), None)
        lw_ccol = next((c for c in ["交鸡量","交鸡只数","交鸡数量","鸡只数","只数","数量(只)","数量（只）","数量"] if c in df_lw.columns), None)
        lw_norm = None
        if lw_dcol and lw_wcol:
            lw_norm = df_lw[[lw_dcol, lw_wcol] + ([lw_ccol] if lw_ccol else [])].copy()
            lw_norm.columns = ["日期", "毛鸡净重(kg)"] + (["交鸡量"] if lw_ccol else [])
            lw_norm["日期"] = pd.to_datetime(lw_norm["日期"], errors="coerce").dt.normalize()
            lw_norm["毛鸡净重(kg)"] = pd.to_numeric(lw_norm["毛鸡净重(kg)"], errors="coerce")
            if lw_ccol:
                lw_norm["交鸡量"] = pd.to_numeric(lw_norm["交鸡量"], errors="coerce")
            lw_norm = lw_norm.dropna(subset=["日期","毛鸡净重(kg)"])

        def _lw_stats(start, end):
            if lw_norm is None or lw_norm.empty:
                return np.nan, np.nan, np.nan
            mask = (lw_norm["日期"] >= start) & (lw_norm["日期"] <= end)
            if not mask.any():
                return np.nan, np.nan, np.nan
            w_sum = lw_norm.loc[mask, "毛鸡净重(kg)"].sum(min_count=1)
            c_sum = lw_norm.loc[mask, "交鸡量"].sum(min_count=1) if "交鸡量" in lw_norm.columns else np.nan
            avg_w = (w_sum / c_sum) if (pd.notna(w_sum) and pd.notna(c_sum) and c_sum!=0) else np.nan
            return w_sum, c_sum, avg_w

        # 供核心指标概览使用的全量销量（按日汇总后取绝对值）
        total_qty_df = None
        try:
            total_qty_df = build_daily_total_qty(xls)
        except Exception:
            total_qty_df = None

        restore_mapping_state = read_restore_mapping_upload(st.session_state.get("restore_mapping_file"))

        def _summary_row(label, start, end, allow_missing_lw_whole_chicken=False):
            empty_row = {
                "\u65e5\u671f": label,
                "\u4ea7\u6210\u7387(%)": np.nan,
                "\u4ea7\u503c(\u5143/kg)": np.nan,
                "\u4e3b\u4ea7\u54c1\u4ea7\u6210\u7387(%)": np.nan,
                "\u4e3b\u4ea7\u54c1\u4ea7\u503c(\u5143/kg)": np.nan,
                "\u526f\u4ea7\u54c1\u4ea7\u6210\u7387(%)": np.nan,
                "\u526f\u4ea7\u54c1\u4ea7\u503c(\u5143/kg)": np.nan,
                "\u5c60\u5bb0\u52a0\u5de5\u4ea7\u91cf(\u5428)": np.nan,
                "\u5916\u91c7\u52a0\u5de5\u4ea7\u91cf(\u5428)": np.nan,
                "\u9500\u91cf(\u5428)": np.nan,
                "\u4ea7\u9500\u7387(%)": np.nan,
                "\u5bb0\u9e21\u91cf(\u5343\u53ea)": np.nan,
                "\u5747\u91cd(kg/\u53ea)": np.nan,
            }
            mask = (overview["\u65e5\u671f"] >= start) & (overview["\u65e5\u671f"] <= end)
            seg = overview.loc[mask].copy()
            if seg.empty:
                return empty_row

            lw_sum, c_sum, avg_w = _lw_stats(start, end)
            dynamic_base = _dynamic_base_projects(seg["\u9879\u76ee"])
            tot_qty, tot_amt, rate, unit = _segment_metrics(seg, dynamic_base, lw_sum)

            tot_sale = _total_sales_for_period(total_qty_df, start, end)
            ext_qty = np.nan
            try:
                if external_proc_qty_df is not None and not external_proc_qty_df.empty:
                    _ext = external_proc_qty_df.copy()
                    _ext["\u65e5\u671f"] = pd.to_datetime(_ext["\u65e5\u671f"], errors="coerce").dt.normalize()
                    _ext_mask = (_ext["\u65e5\u671f"] >= start) & (_ext["\u65e5\u671f"] <= end)
                    ext_qty = pd.to_numeric(_ext.loc[_ext_mask, "\u5916\u91c7\u52a0\u5de5\u4ea7\u91cf(kg)"], errors="coerce").sum(min_count=1)
            except Exception:
                ext_qty = np.nan
            sale_rate_qty = (float(tot_qty) if pd.notna(tot_qty) else 0.0) + (float(ext_qty) if pd.notna(ext_qty) else 0.0)
            sale_rate = (tot_sale / sale_rate_qty * 100.0) if (sale_rate_qty != 0 and pd.notna(tot_sale)) else np.nan

            main_side_rows = _build_main_side_rows(
                seg,
                tot_qty,
                tot_amt,
                tot_sale,
                overview_all=overview,
                minors=minors,
                df_lw=df_lw,
                restore_mapping=restore_mapping_state,
                start=start,
                end=end,
                allow_missing_lw_whole_chicken=allow_missing_lw_whole_chicken,
            )

            def _row_value(item_name, col_name):
                row = main_side_rows.loc[main_side_rows["\u9879\u76ee"] == item_name, col_name]
                return row.iloc[0] if not row.empty else np.nan

            main_qty = _row_value("\u4e3b\u4ea7\u54c1", "\u4ea7\u91cf(kg)")
            side_qty = _row_value("\u526f\u4ea7\u54c1", "\u4ea7\u91cf(kg)")
            main_unit = _row_value("\u4e3b\u4ea7\u54c1", "\u542b\u7a0e\u5355\u4ef7")
            side_unit = _row_value("\u526f\u4ea7\u54c1", "\u542b\u7a0e\u5355\u4ef7")
            is_current_month_cum = (pd.Timestamp(start) == pd.Timestamp(month_start) and pd.Timestamp(end) == pd.Timestamp(sel_dt))
            if pd.notna(tot_qty) and pd.notna(main_qty):
                side_qty = float(tot_qty) - float(main_qty)
            if is_current_month_cum and pd.notna(unit) and pd.notna(main_unit):
                side_unit = float(unit) - float(main_unit)
            main_rate = (main_qty / lw_sum * 100.0) if (pd.notna(lw_sum) and lw_sum > 0 and pd.notna(main_qty)) else np.nan
            side_rate = (side_qty / lw_sum * 100.0) if (pd.notna(lw_sum) and lw_sum > 0 and pd.notna(side_qty)) else np.nan

            return {
                "\u65e5\u671f": label,
                "\u4ea7\u6210\u7387(%)": rate,
                "\u4ea7\u503c(\u5143/kg)": unit,
                "\u4e3b\u4ea7\u54c1\u4ea7\u6210\u7387(%)": main_rate,
                "\u4e3b\u4ea7\u54c1\u4ea7\u503c(\u5143/kg)": main_unit,
                "\u526f\u4ea7\u54c1\u4ea7\u6210\u7387(%)": side_rate,
                "\u526f\u4ea7\u54c1\u4ea7\u503c(\u5143/kg)": side_unit,
                "\u5c60\u5bb0\u52a0\u5de5\u4ea7\u91cf(\u5428)": (tot_qty / 1000.0) if pd.notna(tot_qty) else np.nan,
                "\u5916\u91c7\u52a0\u5de5\u4ea7\u91cf(\u5428)": (ext_qty / 1000.0) if pd.notna(ext_qty) else np.nan,
                "\u9500\u91cf(\u5428)": (tot_sale / 1000.0) if pd.notna(tot_sale) else np.nan,
                "\u4ea7\u9500\u7387(%)": sale_rate,
                "\u5bb0\u9e21\u91cf(\u5343\u53ea)": (c_sum / 1000.0) if pd.notna(c_sum) else np.nan,
                "\u5747\u91cd(kg/\u53ea)": avg_w,
            }

        summary_rows = [
            _summary_row(f"{sel_dt.month}月{sel_dt.day}日", sel_dt, sel_dt),
            _summary_row(
                f"{sel_dt.month}月累计",
                month_start,
                sel_dt,
                allow_missing_lw_whole_chicken=True,
            ),
            _summary_row(
                f"{prev_month_start.month}月全月累计",
                prev_month_start,
                prev_month_end,
                allow_missing_lw_whole_chicken=True,
            )
        ]
        summary_df = pd.DataFrame(summary_rows)
        summary_order = [
            "日期",
            "主产品产成率(%)", "副产品产成率(%)", "产成率(%)",
            "主产品产值(元/kg)", "副产品产值(元/kg)", "产值(元/kg)",
            "屠宰加工产量(吨)", "外采加工产量(吨)", "销量(吨)", "产销率(%)",
            "宰鸡量(千只)", "均重(kg/只)",
        ]
        summary_df = summary_df[[c for c in summary_order if c in summary_df.columns]]
        summary_num_cols = [c for c in summary_df.columns if c != "日期"]
        for col in summary_num_cols:
            if col in summary_df.columns:
                summary_df[col] = pd.to_numeric(summary_df[col], errors="coerce")

        export_core_summary = summary_df.copy()
        summary_disp = summary_df.copy()
        for col in summary_num_cols:
            if col in summary_disp.columns:
                summary_disp[col] = pd.to_numeric(summary_disp[col], errors="coerce").round(2)
        for col in [c for c in summary_disp.columns if "%" in str(c)]:
            if col in summary_disp.columns:
                summary_disp[col] = summary_disp[col].apply(lambda v: "" if pd.isna(v) else f"{float(v):.2f}%")
        st.markdown("### 核心指标概览")
        core_summary_placeholder = st.empty()
        core_summary_placeholder.dataframe(summary_disp, use_container_width=True)
    except Exception as _e:
        st.warning(f"关键指标概览生成失败：{_e}")

    # 供当日总览使用的全量销量口径（按日汇总后取绝对值）
    total_qty_df = None
    try:
        total_qty_df = build_daily_total_qty(xls)
    except Exception:
        total_qty_df = None
    disp = build_overview_table_for_day(
        overview,
        sel,
        df_lw,
        total_qty_df=total_qty_df,
        percent_as_text=True,
        round_values=True,
        minors=minors,
        restore_mapping=restore_mapping_state,
        show_export_chicken_before_restoration=True,
    )
    export_daily_src = build_overview_table_for_day(
        overview,
        sel,
        df_lw,
        total_qty_df=total_qty_df,
        percent_as_text=False,
        round_values=False,
        minors=minors,
        restore_mapping=restore_mapping_state,
        show_export_chicken_before_restoration=True,
    )
    export_daily_overview = add_sale_rate(export_daily_src) if export_daily_src is not None else pd.DataFrame()
    if export_daily_overview is not None and not export_daily_overview.empty:
        export_daily_overview = export_daily_overview.drop(columns=["日期"], errors="ignore")
        if "产成率%" in export_daily_overview.columns:
            export_daily_overview["产成率%"] = pd.to_numeric(export_daily_overview["产成率%"], errors="coerce")
        if "产销率" in export_daily_overview.columns:
            export_daily_overview["产销率"] = pd.to_numeric(export_daily_overview["产销率"], errors="coerce") * 100.0
    st.dataframe(disp, use_container_width=True)

    # === 毛鸡净重 / 毛鸡均重（当日 & 当月） ===
    with st.expander("毛鸡净重 / 毛鸡均重", expanded=True):
        dcol = next((c for c in ["日期","交鸡日期","记帐日期","记账日期","凭证日期","过账日期"] if c in df_lw.columns), None)
        wcol = next((c for c in ["毛鸡净重(kg)","毛鸡净重","净重","净重(kg)"] if c in df_lw.columns), None)
        ccol = next((c for c in ["交鸡量","交鸡只数","交鸡数量","鸡只数","只数","数量(只)","数量（只）","数量"] if c in df_lw.columns), None)
        if not (dcol and wcol):
            st.warning("净重表缺少“日期”或“净重”列，无法展示毛鸡净重。")
        else:
            lw_calc = df_lw[[dcol, wcol] + ([ccol] if ccol else [])].copy()
            lw_calc[dcol] = pd.to_datetime(lw_calc[dcol], errors="coerce").dt.normalize()
            lw_calc[wcol] = pd.to_numeric(lw_calc[wcol], errors="coerce")
            if ccol:
                lw_calc[ccol] = pd.to_numeric(lw_calc[ccol], errors="coerce")
            lw_calc = lw_calc[lw_calc[dcol].notna() & lw_calc[wcol].notna()]

            sel_day = pd.to_datetime(sel).normalize()
            month_start = sel_day.replace(day=1)

            day_mask = lw_calc[dcol] == sel_day
            month_mask = (lw_calc[dcol] >= month_start) & (lw_calc[dcol] <= sel_day)

            day_weight = lw_calc.loc[day_mask, wcol].sum(min_count=1)
            month_weight = lw_calc.loc[month_mask, wcol].sum(min_count=1)

            day_count = lw_calc.loc[day_mask, ccol].sum(min_count=1) if ccol else np.nan
            month_count = lw_calc.loc[month_mask, ccol].sum(min_count=1) if ccol else np.nan

            day_avg = (day_weight / day_count) if (ccol and pd.notna(day_count) and day_count>0) else np.nan
            month_avg = (month_weight / month_count) if (ccol and pd.notna(month_count) and month_count>0) else np.nan

            display_rows = [
                {"口径": "当日", "毛鸡净重(kg)": day_weight, "交鸡量": day_count, "毛鸡均重(kg/只)": day_avg},
                {"口径": "当月", "毛鸡净重(kg)": month_weight, "交鸡量": month_count, "毛鸡均重(kg/只)": month_avg},
            ]
            disp_lw = pd.DataFrame(display_rows)
            for col in ["毛鸡净重(kg)", "交鸡量", "毛鸡均重(kg/只)"]:
                if col in disp_lw.columns:
                    disp_lw[col] = disp_lw[col].apply(lambda v: np.nan if pd.isna(v) else round(float(v), 2))

            show_cols = ["口径","毛鸡净重(kg)"]
            if ccol:
                show_cols += ["交鸡量","毛鸡均重(kg/只)"]
            else:
                st.info("净重表未提供“交鸡量”，仅显示净重，均重无法计算。")
                disp_lw = disp_lw.drop(columns=["交鸡量","毛鸡均重(kg/只)"], errors="ignore")
            st.dataframe(disp_lw[show_cols], use_container_width=True)

    # === 累计（本月至所选日） ===
    with st.expander("累计（本月至所选日）", expanded=True):
        sel_dt = pd.to_datetime(sel).normalize()
        month_start = sel_dt.replace(day=1)

        # 选取本月从1号到所选日（含）的区间
        rng = (overview["日期"] >= month_start) & (overview["日期"] <= sel_dt)

        # 当月销量（仅保留展示用）
        sales_cum = pd.DataFrame()
        if "销量(kg)" in overview.columns:
            try:
                sales_cum = (overview.loc[rng]
                                    .groupby("项目", as_index=False)["销量(kg)"]
                                    .sum(min_count=1))
            except Exception:
                sales_cum = pd.DataFrame()

        # —— 物料月均价：当月收入 / 当月数量（含转调1.09） ——
        price_code_mtd = pd.DataFrame(columns=["物料号","月均价"])
        try:
            pr_daily = build_daily_code_price_raw(xls)
            if pr_daily is not None and not getattr(pr_daily, "empty", True):
                pr_use = pr_daily.copy()
                pr_use["日期"] = pd.to_datetime(pr_use["日期"], errors="coerce").dt.normalize()
                pr_use = pr_use[(pr_use["日期"] >= month_start) & (pr_use["日期"] <= sel_dt)]
                pr_use["金额"] = pd.to_numeric(pr_use["金额"], errors="coerce")
                pr_use["数量"] = pd.to_numeric(pr_use["数量"], errors="coerce")
                pr_use = pr_use[pr_use["数量"].notna() & (pr_use["数量"] != 0)]
                if not pr_use.empty:
                    pr_month = pr_use.groupby("物料号", as_index=False)[["金额","数量"]].sum(min_count=1)
                    pr_month["月均价"] = np.where(pr_month["数量"] != 0, pr_month["金额"]/pr_month["数量"], np.nan)
                    price_code_mtd = pr_month[["物料号","月均价"]]
            if xls is not None and _is_bb_context(xls):
                try:
                    bb_price_code_mtd = _build_bb_special_month_price(xls, month_start, sel_dt)
                except Exception:
                    bb_price_code_mtd = pd.DataFrame(columns=["物料号","月均价"])
                if bb_price_code_mtd is not None and not getattr(bb_price_code_mtd, "empty", True):
                    price_code_mtd = price_code_mtd.merge(
                        bb_price_code_mtd.rename(columns={"月均价": "_bb_special_month_price"}),
                        on="物料号",
                        how="outer"
                    )
                    price_code_mtd["月均价"] = price_code_mtd["_bb_special_month_price"].where(
                        price_code_mtd["_bb_special_month_price"].notna(),
                        price_code_mtd["月均价"]
                    )
                    price_code_mtd = price_code_mtd.drop(columns=["_bb_special_month_price"], errors="ignore")
            # 补价表兜底月均价
            if manual_month_df is not None and not getattr(manual_month_df, "empty", True):
                mp = manual_month_df.copy()
                mp["物料号"] = mp["物料号"].astype(str).str.strip()
                mp = mp.rename(columns={"手工单价":"_手工单价"})
                price_code_mtd = price_code_mtd.merge(mp[["物料号","_手工单价"]], on="物料号", how="outer")
                price_code_mtd["月均价"] = price_code_mtd["月均价"].where(price_code_mtd["月均价"].notna(), price_code_mtd["_手工单价"])
                price_code_mtd = price_code_mtd.drop(columns=["_手工单价"], errors="ignore")
        except Exception:
            price_code_mtd = pd.DataFrame(columns=["物料号","月均价"])

        # —— 当月产量（已分摊/还原后的子类）× 原物料月均价 → 金额，再按部位汇总 ——
        cum_base = pd.DataFrame()
        monthly_price_detail = pd.DataFrame(columns=["项目", "物料号", "含税金额", "产量(kg)"])
        chest_restoration_total_target_amount = np.nan
        try:
            if minors is not None and not minors.empty:
                minor_month = minors.copy()
                minor_month["日期"] = pd.to_datetime(minor_month["日期"], errors="coerce").dt.normalize()
                mask_minor = (minor_month["日期"] >= month_start) & (minor_month["日期"] <= sel_dt)
                minor_month = minor_month.loc[mask_minor].rename(columns={"子类": "物料号", "部位大类": "项目"})
                if not minor_month.empty:
                    minor_month["产量(kg)"] = pd.to_numeric(minor_month["产量(kg)"], errors="coerce").fillna(0.0)
                    detail = build_month_code_detail_with_restoration_value_conservation(
                        minor_month,
                        price_code_mtd,
                        chest_cartilage_rules,
                        part_col="项目",
                    )
                    warn_chest_restoration_month_value_issues(detail)
                    chest_restoration_total_target_amount = detail.attrs.get(
                        "chest_restoration_total_target_amount",
                        np.nan,
                    )
                    proj_agg = detail.groupby("项目", as_index=False).agg({
                        "产量(kg)": "sum",
                        "含税金额": "sum"
                    })
                    # 组合项目（胸类、鸡头+鸡脖+骨架）
                    frames = [proj_agg]
                    chest = proj_agg[proj_agg["项目"].isin(["胸类-胸","胸类-胸皮"])]
                    if not chest.empty:
                        s = chest[["产量(kg)","含税金额"]].sum(min_count=1)
                        frames.append(pd.DataFrame([{
                            "项目": "胸类",
                            "产量(kg)": s["产量(kg)"],
                            "含税金额": s["含税金额"],
                        }]))
                    comb = proj_agg[proj_agg["项目"].isin(["鸡头类","脖类","骨架类"])]
                    if not comb.empty:
                        s = comb[["产量(kg)","含税金额"]].sum(min_count=1)
                        frames.append(pd.DataFrame([{
                            "项目": "鸡头+鸡脖+骨架",
                            "产量(kg)": s["产量(kg)"],
                            "含税金额": s["含税金额"],
                        }]))
                    cum_base = pd.concat(frames, ignore_index=True)
                    monthly_price_detail = detail
        except Exception:
            cum_base = pd.DataFrame()

        # 必显顺序 + 补零
        must_c = pd.DataFrame({"项目": SPECIFIED})
        cum = must_c.merge(cum_base, on="项目", how="left")
        for c in ["产量(kg)","含税金额"]:
            if c not in cum.columns:
                cum[c] = np.nan
        if not sales_cum.empty:
            cum = cum.merge(sales_cum, on="项目", how="left")
        if "销量(kg)" not in cum.columns:
            cum["销量(kg)"] = np.nan
        cum["产量(kg)"] = pd.to_numeric(cum["产量(kg)"], errors="coerce").fillna(0.0)
        cum["销量(kg)"] = pd.to_numeric(cum["销量(kg)"], errors="coerce").fillna(0.0)
        cum["含税金额"] = pd.to_numeric(cum["含税金额"], errors="coerce").fillna(0.0)
        cum["含税单价"] = _project_unit_prices(cum, monthly_price_detail)

        # 其它大类（非必显）
        others_c = pd.DataFrame()
        if cum_base is not None and not cum_base.empty:
            others_c = cum_base[~cum_base["项目"].isin(SPECIFIED)].copy()
            if not others_c.empty:
                others_c = others_c.merge(sales_cum, on="项目", how="left")
                others_c["销量(kg)"] = pd.to_numeric(others_c["销量(kg)"], errors="coerce").fillna(0.0)
                others_c["含税单价"] = np.where(others_c["产量(kg)"] != 0, others_c["含税金额"]/others_c["产量(kg)"], np.nan)
                try:
                    others_c["项目"] = pd.Categorical(others_c["项目"], categories=[x for x in ORDER if x not in SPECIFIED], ordered=True)
                    others_c = others_c.sort_values("项目")
                except Exception:
                    pass
        cum_base = pd.concat([cum, others_c], ignore_index=True) if 'others_c' in locals() else cum
        cum_base = reconcile_month_project_amount_total(
            cum_base,
            chest_restoration_total_target_amount,
        )

        # 总计（仅基础大类）
        dynamic_base_cum = set(BASE_FOR_TOTAL)
        # —— 互斥：若区间含“胸类”，则排除“胸类-胸/胸类-胸皮”；否则排除“胸类” ——
        present_cum = set(cum_base['项目'].dropna().astype(str).unique())
        if '胸类' in present_cum:
            dynamic_base_cum.discard('胸类-胸')
            dynamic_base_cum.discard('胸类-胸皮')
            dynamic_base_cum.add('胸类')
        else:
            dynamic_base_cum.discard('胸类')
        base_mask = cum_base['项目'].isin(dynamic_base_cum)
        tot_qty = cum_base.loc[base_mask, '产量(kg)'].sum(min_count=1)
        tot_sale = _total_sales_for_period(total_qty_df, month_start, sel_dt)
        tot_amt = cum_base.loc[base_mask, '含税金额'].sum(min_count=1)
        tot_unit = (tot_amt/tot_qty) if (pd.notna(tot_qty) and tot_qty>0) else 0.0

        main_side_rows = _build_main_side_rows(
            cum_base,
            tot_qty,
            tot_amt,
            tot_sale,
            overview_all=overview,
            minors=minors,
            df_lw=df_lw,
            restore_mapping=restore_mapping_state,
            start=month_start,
            end=sel_dt,
            allow_missing_lw_whole_chicken=True,
        )
        total_row = pd.DataFrame({"项目":["总计"],                               "产量(kg)":[float(tot_qty) if pd.notna(tot_qty) else 0.0],                               "销量(kg)":[float(tot_sale) if pd.notna(tot_sale) else 0.0],                               "含税金额":[float(tot_amt) if pd.notna(tot_amt) else 0.0],                               "含税单价":[float(tot_unit)]})
        cum_final = pd.concat([cum_base, main_side_rows, total_row], ignore_index=True)
        cum_final = _show_export_chicken_before_restoration(cum_final, monthly_price_detail)

        # 可选：累计产成率（以本月毛鸡净重累计为分母）
        try:
            lw_sum = None
            if df_lw is not None and not df_lw.empty:
                dcol = next((c for c in ["日期","交鸡日期","记帐日期","记账日期","凭证日期","过账日期"] if c in df_lw.columns), None)
                vcol = next((c for c in ["毛鸡净重(kg)","毛鸡净重","净重","净重(kg)"] if c in df_lw.columns), None)
                if dcol and vcol:
                    _lw = df_lw[[dcol, vcol]].copy()
                    _lw.columns = ["日期","_lw"]
                    _lw["日期"] = pd.to_datetime(_lw["日期"], errors="coerce").dt.normalize()
                    lw_sum = _lw.loc[(_lw["日期"]>=month_start)&(_lw["日期"]<=sel_dt), "_lw"].sum()
            if lw_sum and lw_sum>0:
                cum_final["产成率%"] = (cum_final["产量(kg)"] / lw_sum) * 100.0
        except Exception:
            pass

        for _c in ['产量(kg)','销量(kg)','产成率%','含税金额','含税单价']:
            if _c in cum_final.columns:
                cum_final[_c] = pd.to_numeric(cum_final[_c], errors="coerce")

        order_cols_cum = ["项目","产量(kg)","销量(kg)","产成率%","含税金额","含税单价"]
        cum_final = cum_final[[c for c in order_cols_cum if c in cum_final.columns]]
        export_month_cum = add_sale_rate(cum_final)
        if "产销率" in export_month_cum.columns:
            export_month_cum["产销率"] = pd.to_numeric(export_month_cum["产销率"], errors="coerce") * 100.0

        cum_disp = cum_final.copy()
        for _c in ['产量(kg)','销量(kg)','产成率%','含税金额','含税单价']:
            if _c in cum_disp.columns:
                cum_disp[_c] = pd.to_numeric(cum_disp[_c], errors="coerce").round(2)
        if "产成率%" in cum_disp.columns:
            cum_disp["产成率%"] = cum_disp["产成率%"].apply(
                lambda v: "" if pd.isna(v) else f"{float(v):.2f}%"
            )
        st.dataframe(cum_disp, use_container_width=True)

        # Align core summary cumulative values with the cumulative table rows.
        try:
            month_label = f"{sel_dt.month}\u6708\u7d2f\u8ba1"
            if (
                export_core_summary is not None and not export_core_summary.empty
                and export_month_cum is not None and not export_month_cum.empty
                and {"\u65e5\u671f", "\u4ea7\u503c(\u5143/kg)", "\u4e3b\u4ea7\u54c1\u4ea7\u503c(\u5143/kg)", "\u526f\u4ea7\u54c1\u4ea7\u503c(\u5143/kg)"} <= set(export_core_summary.columns)
            ):
                mask = export_core_summary["\u65e5\u671f"] == month_label
                if mask.any():
                    main_row = export_month_cum[export_month_cum["\u9879\u76ee"] == "\u4e3b\u4ea7\u54c1"]
                    side_row = export_month_cum[export_month_cum["\u9879\u76ee"] == "\u526f\u4ea7\u54c1"]
                    total_row_cum = export_month_cum[export_month_cum["\u9879\u76ee"] == "\u603b\u8ba1"]
                    main_unit = pd.to_numeric(main_row.iloc[0]["\u542b\u7a0e\u5355\u4ef7"], errors="coerce") if (not main_row.empty and "\u542b\u7a0e\u5355\u4ef7" in main_row.columns) else np.nan
                    side_unit = pd.to_numeric(side_row.iloc[0]["\u542b\u7a0e\u5355\u4ef7"], errors="coerce") if (not side_row.empty and "\u542b\u7a0e\u5355\u4ef7" in side_row.columns) else np.nan
                    total_unit = pd.to_numeric(total_row_cum.iloc[0]["\u542b\u7a0e\u5355\u4ef7"], errors="coerce") if (not total_row_cum.empty and "\u542b\u7a0e\u5355\u4ef7" in total_row_cum.columns) else np.nan
                    if pd.notna(main_unit):
                        export_core_summary.loc[mask, "\u4e3b\u4ea7\u54c1\u4ea7\u503c(\u5143/kg)"] = float(main_unit)
                    if pd.notna(side_unit):
                        export_core_summary.loc[mask, "\u526f\u4ea7\u54c1\u4ea7\u503c(\u5143/kg)"] = float(side_unit)
                    if pd.notna(total_unit):
                        export_core_summary.loc[mask, "\u4ea7\u503c(\u5143/kg)"] = float(total_unit)
                    if summary_disp is not None and not summary_disp.empty:
                        disp_mask = summary_disp["\u65e5\u671f"] == month_label
                        if disp_mask.any():
                            if pd.notna(main_unit):
                                summary_disp.loc[disp_mask, "\u4e3b\u4ea7\u54c1\u4ea7\u503c(\u5143/kg)"] = round(float(main_unit), 2)
                            if pd.notna(side_unit):
                                summary_disp.loc[disp_mask, "\u526f\u4ea7\u54c1\u4ea7\u503c(\u5143/kg)"] = round(float(side_unit), 2)
                            if pd.notna(total_unit):
                                summary_disp.loc[disp_mask, "\u4ea7\u503c(\u5143/kg)"] = round(float(total_unit), 2)
                            if core_summary_placeholder is not None:
                                core_summary_placeholder.dataframe(summary_disp, use_container_width=True)
        except Exception:
            pass
            pass


        if minors is not None and not minors.empty:
            try:
                minor_month = minors.copy()
                minor_month["日期"] = pd.to_datetime(minor_month["日期"], errors="coerce").dt.normalize()
                mask_minor = (minor_month["日期"] >= month_start) & (minor_month["日期"] <= sel_dt)
                minor_month = minor_month.loc[mask_minor].rename(columns={"子类": "物料号"})
                if not minor_month.empty:
                    minor_month["产量(kg)"] = pd.to_numeric(minor_month["产量(kg)"], errors="coerce").fillna(0.0)
                    code_price = price_code_mtd if 'price_code_mtd' in locals() else pd.DataFrame(columns=["物料号","月均价"])
                    code_detail = build_month_code_detail_with_restoration_value_conservation(
                        minor_month,
                        code_price,
                        chest_cartilage_rules,
                        part_col="部位大类",
                    )
                    if code2desc:
                        code_detail["物料描述"] = code_detail["物料号"].map(code2desc)
                    try:
                        code_detail = code_detail.sort_values(["部位大类", "物料号"])
                    except Exception:
                        pass
                    cols_order = ["部位大类", "物料号", "物料描述", "产量(kg)", "含税金额", "月均价"]
                    code_detail = code_detail[[c for c in cols_order if c in code_detail.columns]]
                    for _c in ["产量(kg)", "含税金额", "月均价"]:
                        if _c in code_detail.columns:
                            code_detail[_c] = pd.to_numeric(code_detail[_c], errors="coerce")
                    display_code_detail = format_two_decimals(
                        format_thousands(code_detail.copy(), ["产量(kg)", "含税金额"]),
                        ["月均价"]
                    )
                    export_month_code_detail = code_detail.copy()
                    st.markdown("**物料月均价明细（本月至所选日）**")
                    st.dataframe(display_code_detail, use_container_width=True)
            except Exception:
                st.warning("物料月均价明细生成失败，请检查数据。")


if minors is not None and not minors.empty:
    st.subheader("子类")
    minors_export = _sku_display_rows(minors)
    if code2desc:
        minors_export["物料描述"] = minors_export["子类"].map(code2desc)
    export_minors = minors_export.copy()
    order_cols_minors = ["日期","部位大类","子类","物料描述","产量(kg)","含税金额","含税单价"]
    if "日期" in export_minors.columns:
        export_minors["日期"] = pd.to_datetime(export_minors["日期"], errors="coerce").dt.strftime("%m-%d")
    for _c in ["产量(kg)", "含税金额", "含税单价", "产成率%"]:
        if _c in export_minors.columns:
            export_minors[_c] = pd.to_numeric(export_minors[_c], errors="coerce")
    export_minors = export_minors[[c for c in order_cols_minors if c in export_minors.columns]]
    days2 = sorted(pd.to_datetime(minors["日期"].dropna().unique()))
    sel2  = st.selectbox("选择日期（下钻）", days2, index=len(days2)-1 if days2 else 0, format_func=lambda d: pd.to_datetime(d).strftime("%Y-%m-%d"))
    for mj in ORDER:
        if mj in ("总计",): continue
        sub = minors_export[(minors_export["日期"]==sel2) & (minors_export["部位大类"]==mj)]
        if sub.empty: continue
        with st.expander(f"{mj} 子类明细", expanded=False):
            sub_disp = sub.copy()
            if code2desc:
                sub_disp["物料描述"] = sub_disp["子类"].map(code2desc)
            for _c in ['产量(kg)','产成率%','含税金额','含税单价']:
                if _c in sub_disp.columns:
                    sub_disp[_c] = pd.to_numeric(sub_disp[_c], errors="coerce").round(2)
            if "日期" in sub_disp.columns:
                sub_disp["日期"] = pd.to_datetime(sub_disp["日期"], errors="coerce").dt.strftime("%Y-%m-%d")
            order_cols = ["日期","部位大类","子类","物料描述","产量(kg)","产成率%","含税金额","含税单价"]
            sub_disp = sub_disp[[c for c in order_cols if c in sub_disp.columns]]
            st.dataframe(sub_disp, use_container_width=True)

# === 概览报表下载 ===
try:
    th_cols = ["产量(kg)","销量(kg)","含税金额","原产量(kg)","调整量(kg)","调整后产量(kg)"]
    # 当日总览允许缺失：缺失时仍可下载，导出时自动跳过该分段
    have_overview = all([
        export_core_summary is not None and not export_core_summary.empty,
        export_month_cum is not None and not export_month_cum.empty,
    ])
    if have_overview:
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            sheet_name = "报表"
            start_row = 0

            sections = [
                ("核心指标概览", export_core_summary),
                ("当日总览", export_daily_overview),
                ("本月至今累计", export_month_cum),
            ]

            for title, df_sec in sections:
                if df_sec is None or df_sec.empty:
                    continue
                if title == "核心指标概览":
                    start_row += _write_core_summary_excel_section(writer, sheet_name, start_row, df_sec, title)
                    continue
                df_sec.to_excel(writer, sheet_name=sheet_name, index=False, startrow=start_row+1)
                ws = writer.sheets.get(sheet_name)
                if ws is None:
                    ws = writer.book[sheet_name]
                ws.cell(row=start_row+1, column=1, value=title)
                _apply_excel_formats_by_header(
                    ws=ws,
                    header_row=start_row + 2,
                    data_start_row=start_row + 3,
                    data_end_row=start_row + 2 + len(df_sec),
                    col_format_map=_build_excel_col_format_map(df_sec.columns),
                )
                start_row += len(df_sec) + 3  # 标题行 + 数据 + 间隔行

            if export_minors is not None and not export_minors.empty:
                export_minors.to_excel(writer, sheet_name="SKU价格明细", index=False)
                ws_m = writer.sheets.get("SKU价格明细")
                _apply_excel_formats_by_header(
                    ws=ws_m,
                    header_row=1,
                    data_start_row=2,
                    data_end_row=1 + len(export_minors),
                    col_format_map=_build_excel_col_format_map(export_minors.columns),
                )
            if export_month_code_detail is not None and not export_month_code_detail.empty:
                export_month_code_detail.to_excel(writer, sheet_name="物料月均价明细", index=False)
                ws_d = writer.sheets.get("物料月均价明细")
                _apply_excel_formats_by_header(
                    ws=ws_d,
                    header_row=1,
                    data_start_row=2,
                    data_end_row=1 + len(export_month_code_detail),
                    col_format_map=_build_excel_col_format_map(export_month_code_detail.columns),
                )

        st.download_button(
            "下载概览报表（XLSX）",
            data=buffer.getvalue(),
            file_name="概览报表.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    else:
        missing = []
        if export_core_summary is None or export_core_summary.empty:
            missing.append("核心指标概览")
        if export_month_cum is None or export_month_cum.empty:
            missing.append("本月至今累计")
        if missing:
            st.info("请先生成概览数据后再下载（缺少：" + "、".join(missing) + "）。")
except Exception as _e:
    st.error(f"概览报表下载生成失败：{_e}")

# === 新增：当天“无售价”的物料号清单（仅提示，不改计算；避免嵌套 expander） ===
st.divider()
st.markdown("#### 当月无售价的物料号")
_show_missing = st.checkbox("显示清单", value=True)

if _show_missing:
    if overview is None or overview.empty:
        st.warning("没有总览数据，无法生成“当月无售价”的清单。")
    else:
        # 全量（当月范围）
        qty_all = read_qty_per_code_per_day(xls)
        pr_all  = build_daily_code_price_raw(xls)

        # 选定参考月份：优先 sel / sel2，其次最新日期
        sel_month = resolve_sel_month(overview)
        if sel_month is None:
            st.warning("无法识别可用日期，无法生成“当月无售价”的清单。")
            st.stop()

        qd  = qty_all.loc[pd.to_datetime(qty_all["日期"]).dt.to_period("M") == sel_month].copy()
        pd0 = pr_all .loc[pd.to_datetime(pr_all ["日期"]).dt.to_period("M") == sel_month].copy()

        # 容错：缺列时补空列；统一数值类型
        if "综合单价" not in pd0.columns:
            pd0["综合单价"] = np.nan
        if "数量" not in pd0.columns:
            pd0["数量"] = 0

        pd0["综合单价"] = pd.to_numeric(pd0["综合单价"], errors="coerce")
        pd0["数量"]    = pd.to_numeric(pd0["数量"],    errors="coerce").fillna(0)

        # “有售价”口径（保持原口径不变）：数量≠0 且 单价存在且>0
        has_price_mask  = (pd0["数量"] != 0) & pd0["综合单价"].notna() & (pd0["综合单价"] > 0)
        # 在本月任一日有售价即视为“本月有售价”
        price_codes_month = set(pd0.loc[has_price_mask, "物料号"].dropna().astype(str).unique())

        # 在产量里出现、但整月没有任何有效售价的物料号
        qd["物料号"] = qd["物料号"].astype(str)
        _missing = (
            qd[["物料号"]].drop_duplicates()
              .loc[lambda d: ~d["物料号"].isin(price_codes_month)]
        )

        if _missing.empty:
            st.success("✅ 当月所有参与产量的物料号均至少有一次有效售价记录。")
        else:
            # 展示：部位映射 & 本月合计产量
            miss = (
                _missing
                .merge(qd.groupby("物料号", as_index=False)["产量(kg)"].sum(), on="物料号", how="left")
            )
            try:
                miss["部位"] = miss["物料号"].map(code2major).fillna("未映射")
            except Exception:
                miss["部位"] = "未映射"

            miss = (
                miss.assign(_ord=lambda d: (d["部位"] == "未映射").astype(int))
                    .sort_values(["_ord", "产量(kg)"], ascending=[False, False])
                    .drop(columns="_ord")
            )
            miss["产量(kg)"] = pd.to_numeric(miss["产量(kg)"], errors="coerce").round(2)

            if code2desc:
                miss["物料描述"] = miss["物料号"].map(code2desc)

            display_cols = ["物料号", "物料描述", "部位", "产量(kg)"]
            st.dataframe(miss[[c for c in display_cols if c in miss.columns]], use_container_width=True)
# === 新增窗口：自定义部位还原（同日） + 分布后总览 ===
try:
    st.subheader("部位还原")

    if overview is None or (hasattr(overview, "empty") and overview.empty):
        st.info("无数据，无法计算。")
    else:
        _alias_extra = {
            "腿":"腿类","胸":"胸类","里肌":"里肌类","翅":"翅类",
            "鸡骨架":"骨架类","骨架":"骨架类",
            "鸡头":"鸡头类","鸡肝":"鸡肝类","鸡心":"鸡心类",
            "脖":"脖类","鸡脖":"脖类",
            "整鸡":"整鸡类","其他内脏":"其他内脏","下料":"下料类","下料类":"下料类"
        }

        def _unify(name: str) -> str:
            x = str(name)
            try:
                if 'ALIAS' in globals() and x in ALIAS:
                    return ALIAS[x]
            except Exception:
                pass
            return _alias_extra.get(x, x)

        def _parse_mapping(text_value: str):
            mapping = {}
            for line in text_value.splitlines():
                row = line.strip()
                if not row or row.startswith(('#', '/')):
                    continue
                token = None
                if ':' in row:
                    token = ':'
                elif '->' in row:
                    token = '->'
                if token is None:
                    continue
                code, targets = row.split(token, 1)
                code = code.strip()
                targets = targets.strip()
                if not code or not targets:
                    continue
                pieces = [t.strip() for t in re.split(r"[，,;；/|]", targets) if t.strip()]
                if pieces:
                    mapping[code] = pieces
            return mapping

        def _read_restore_mapping(uploaded):
            """读取“物料号→目标部位”映射表，支持 xlsx/xls/csv，两列：物料号、目标部位。"""
            mapping = {}
            if uploaded is None:
                return mapping
            try:
                frames = []
                name = _get_name(uploaded).lower()
                if name.endswith(".csv"):
                    raw = _load_raw(uploaded)
                    if raw is None:
                        return mapping
                    frames = [pd.read_csv(io.BytesIO(raw))]
                else:
                    xls = _load_excel(uploaded)
                    if xls is None:
                        return mapping
                    for s in _get_sheet_names(xls):
                        df = _read_sheet_df(xls, s)
                        if df is not None:
                            frames.append(df)
                for df in frames:
                    cols = [str(c).strip() for c in df.columns]
                    code_col = next((c for c in cols if any(k in c for k in ["物料号","物料编码","物料编号","物料代码","编码","Material","品项","物料"])), None)
                    tgt_col  = next((c for c in cols if any(k in c for k in ["目标","还原","去向","分配到","部位"])), None)
                    if not (code_col and tgt_col):
                        continue
                    subset = df[[code_col, tgt_col]].dropna(subset=[code_col, tgt_col]).copy()
                    for _, row in subset.iterrows():
                        codes = normalize_code([row[code_col]])
                        if not codes:
                            continue
                        code = codes[0]
                        tgt_raw = str(row[tgt_col]).strip()
                        if not tgt_raw:
                            continue
                        pieces = [t.strip() for t in re.split(r"[，,;；/|、]+", tgt_raw) if t.strip()]
                        if not pieces:
                            continue
                        existing = mapping.get(code, [])
                        for p in pieces:
                            if p not in existing:
                                existing.append(p)
                        mapping[code] = existing
                return mapping
            except Exception:
                return {}


        _all_days = sorted(pd.to_datetime(overview["日期"].dropna().unique()))
        if not _all_days:
            st.info("无可用日期。")
            st.stop()
        _latest = max(_all_days)
        _latest_m = pd.Timestamp(_latest).to_period("M")
        _month_days = [d for d in _all_days if pd.Timestamp(d).to_period("M") == _latest_m]
        _first = [d for d in _month_days if pd.Timestamp(d).day == 1]
        _default_ref = _first[0] if _first else _month_days[0]

        ref_day = st.selectbox(
            "还原日（同日口径）",
            _all_days,
            index=_all_days.index(_default_ref),
            format_func=lambda d: pd.to_datetime(d).strftime("%Y-%m-%d")
        )
        ref_day = pd.to_datetime(ref_day).normalize()

        proj_all = [p for p in (ORDER if 'ORDER' in globals() else sorted(overview["项目"].dropna().unique().tolist())) if p != "总计"]

        restore_mapping_file = st.file_uploader(
            "物料还原映射表（可选上传）",
            type=["xlsx","xls","csv"],
            help="两列：物料号、目标部位；多个目标可用逗号/分号/斜杠分隔。",
            key="restore_mapping_file"
        )
        restore_mapping = _read_restore_mapping(restore_mapping_file)
        if restore_mapping_file is not None:
            msg = f"已读取 {len(restore_mapping)} 个物料号的还原去向。" if restore_mapping else "未在映射表中识别到有效的列/数据。"
            st.caption(msg)
        has_fixed_yield = (
            minors is not None
            and "子类" in minors.columns
            and minors["子类"].isin(BONELESS_YIELDS).any()
        )
        if not restore_mapping and not has_fixed_yield:
            st.warning("请上传包含“物料号→目标部位”的映射表后再继续。")
            st.stop()
        weight_overview = _exclude_fixed_yield_from_restore_weights(overview, minors)

        def _canon_code_val(v):
            normed = normalize_code([v])
            return normed[0] if normed else str(v).strip()

        def _lw_on(day_value):
            val = float("nan")
            try:
                if df_lw is not None and not df_lw.empty:
                    dcol = next((c for c in ["日期","交鸡日期","记帐日期","记账日期","凭证日期","过账日期"] if c in df_lw.columns), None)
                    vcol = next((c for c in ["毛鸡净重(kg)","毛鸡净重","净重","净重(kg)"] if c in df_lw.columns), None)
                    if dcol and vcol:
                        _lw = df_lw[[dcol, vcol]].copy()
                        _lw.columns = ["日期","_lw"]
                        _lw["日期"] = pd.to_datetime(_lw["日期"], errors="coerce").dt.normalize()
                        val = _lw.loc[_lw["日期"] == day_value, "_lw"].sum()
            except Exception:
                val = float("nan")
            return val

        def _calc_for_day(
            day_value,
            need_detail=False,
            allow_missing_lw_whole_chicken=False,
            missing_lw_whole_chicken_weights=None,
            nearest_valid_weights=None,
        ):
            ov_day = overview[overview["日期"] == day_value][["项目","产量(kg)","含税金额","含税单价"]].copy()
            if ov_day.empty:
                return {}, {}, [], float("nan"), ov_day, []
            ov_day["项目"] = ov_day["项目"].map(_unify)
            lw_day = _lw_on(day_value)
            has_valid_lw = pd.notna(lw_day) and float(lw_day) > 0
            if not has_valid_lw and not allow_missing_lw_whole_chicken:
                return {}, {}, [], lw_day, ov_day, []
            weight_day = weight_overview.loc[weight_overview["日期"].eq(day_value), ["项目", "产量(kg)"]].copy()
            weight_day["项目"] = weight_day["项目"].map(_unify)
            rate_dict = _build_restore_rate_dict(weight_day, lw_day) if has_valid_lw else {}
            if has_valid_lw and not rate_dict:
                return {}, {}, [], lw_day, ov_day, []

            minors_day = pd.DataFrame()
            if minors is not None and not minors.empty:
                try:
                    day_norm = pd.to_datetime(minors["日期"], errors="coerce").dt.normalize()
                    mask = (day_norm == day_value)
                    minors_day = minors.loc[mask].copy()
                except Exception:
                    minors_day = pd.DataFrame()
            if minors_day.empty:
                return {}, {}, [], lw_day, ov_day, []

            code_col = "子类" if "子类" in minors_day.columns else None
            if code_col is None:
                for cand in ["品项","物料号","名称","物料"]:
                    if cand in minors_day.columns:
                        code_col = cand
                        break
            if code_col is None:
                return {}, {}, [], lw_day, ov_day

            minors_day[code_col] = minors_day[code_col].astype(str).str.strip()
            minors_day = minors_day.loc[~minors_day[code_col].isin(BONELESS_YIELDS)]
            grouped = minors_day.groupby(["部位大类", code_col], as_index=False)["产量(kg)"].sum()
            code_qty = {}
            code_part = {}
            for _, row in grouped.iterrows():
                code_raw = row[code_col]
                restore_part = row["部位大类"]
                qty = float(row["产量(kg)"]) if pd.notna(row["产量(kg)"]) else 0.0
                if qty == 0:
                    continue
                if not has_valid_lw and restore_part != "整鸡类":
                    continue
                canon_code = _canon_code_val(code_raw)
                targets_raw = restore_mapping.get(canon_code, [])
                if not targets_raw:
                    continue
                targets = [_unify(t) for t in targets_raw if t]
                weights, valid_targets = _select_restore_weight_dict(
                    targets,
                    rate_dict if has_valid_lw else missing_lw_whole_chicken_weights,
                    nearest_valid_weights if not has_valid_lw else None,
                )
                if not valid_targets:
                    continue
                code_qty[canon_code] = code_qty.get(canon_code, 0.0) + qty
                code_part[canon_code] = restore_part
            bone_rate_total = 0.0
            for code_k, qty_k in code_qty.items():
                if has_valid_lw and code_part.get(code_k) == "骨架类" and qty_k:
                    bone_rate_total += qty_k / lw_day
            inc_map = {}
            removed_map = {}
            detail_rows = []
            fallback_warnings = []
            for _, row in grouped.iterrows():
                restore_part = row["部位大类"]
                code_raw = row[code_col]
                qty = float(row["产量(kg)"]) if pd.notna(row["产量(kg)"]) else 0.0
                if qty == 0:
                    continue
                if not has_valid_lw and restore_part != "整鸡类":
                    continue
                canon_code = _canon_code_val(code_raw)
                targets_raw = restore_mapping.get(canon_code, [])
                if not targets_raw:
                    continue
                targets = [_unify(t) for t in targets_raw if t]
                weights, valid_targets = _select_restore_weight_dict(
                    targets,
                    rate_dict if has_valid_lw else missing_lw_whole_chicken_weights,
                    nearest_valid_weights if not has_valid_lw else None,
                )
                if not valid_targets:
                    if not has_valid_lw and restore_part == "整鸡类":
                        fallback_warnings.append({"日期": day_value, "物料号": canon_code, "数量": qty})
                    continue
                use_bone_rule = (restore_part == "骨架类")
                sum_target_rates = sum(weights[t] for t in valid_targets)
                if use_bone_rule:
                    adj_rates = {}
                    for t in valid_targets:
                        adj_rate = weights[t]
                        if t == "骨架类":
                            adj_rate = adj_rate - bone_rate_total
                        if adj_rate > 0:
                            adj_rates[t] = adj_rate
                    denom = sum(adj_rates.values())
                    if denom <= 0:
                        continue
                    removed_map[restore_part] = removed_map.get(restore_part, 0.0) + qty
                    for t, adj_rate in adj_rates.items():
                        share = adj_rate / denom
                        inc = qty * share
                        inc_map[t] = inc_map.get(t, 0.0) + inc
                        if need_detail:
                            detail_rows.append({
                                "日期": day_value,
                                "物料号": code_raw,
                                "源产量(kg)": qty,
                                "目标部位": t,
                                "目标产成率(%)": weights[t] * 100.0 if has_valid_lw else np.nan,
                                "分配比例(%)": share * 100.0,
                                "增量(kg)": inc
                            })
                    continue
                total_rate = sum_target_rates
                if total_rate <= 0:
                    continue
                removed_map[restore_part] = removed_map.get(restore_part, 0.0) + qty
                base_qty = qty / total_rate
                for t in valid_targets:
                    rate_val = weights[t]
                    share = rate_val / total_rate
                    inc = base_qty * rate_val
                    inc_map[t] = inc_map.get(t, 0.0) + inc
                    if need_detail:
                        detail_rows.append({
                            "日期": day_value,
                            "物料号": code_raw,
                            "源产量(kg)": qty,
                            "目标部位": t,
                            "目标产成率(%)": weights[t] * 100.0 if has_valid_lw else np.nan,
                            "分配比例(%)": share * 100.0,
                            "增量(kg)": inc
                        })
            return inc_map, removed_map, detail_rows, lw_day, ov_day, fallback_warnings

        month_start = pd.Timestamp(ref_day).normalize().replace(day=1)
        days_range = [d for d in _all_days if pd.Timestamp(d) >= month_start and pd.Timestamp(d) <= ref_day]

        # 当日（展示用）
        inc_map_ref, removed_map_ref, detail_ref, lw_val, ov_day_ref, split_detail_ref = _calc_for_day(ref_day, need_detail=True)

        if ov_day_ref.empty:
            st.info("该日没有总览产量数据。")
            st.stop()
        if not (pd.notna(lw_val) and float(lw_val) > 0):
            st.warning("⚠️ 当日没有可用的毛鸡净重，无法计算产成率。")
            st.stop()


        def _ensure_chest(map_obj):
            if "胸类" in map_obj:
                return
            comp = [k for k in ("胸类-胸","胸类-胸皮") if k in map_obj]
            if comp:
                map_obj["胸类"] = float(sum(map_obj[k] for k in comp))

        def _fmt_pct(v):
            if pd.isna(v):
                return ""
            try:
                val = float(v)
            except Exception:
                return str(v)
            # 这里的值已按百分比口径（*100）计算，直接格式化即可
            return f"{val:.2f}%"

        base_summary = ov_day_ref.groupby("项目", as_index=False)["产量(kg)"].sum()
        base_qty_map = {str(row["项目"]): float(row["产量(kg)"]) for _, row in base_summary.iterrows()}
        inc_qty_map = {str(k): float(v) for k, v in inc_map_ref.items()}
        _ensure_chest(base_qty_map)
        _ensure_chest(inc_qty_map)
        show_projects = set(list(base_qty_map.keys()) + list(inc_qty_map.keys()) + list(removed_map_ref.keys()))
        if show_projects:
            row_order = []
            if 'ORDER' in globals():
                row_order = [p for p in ORDER if p in show_projects]
            remainder = [p for p in show_projects if p not in row_order]
            remainder.sort()
            row_order.extend(remainder)

            ov_rows = []
            for proj in row_order:
                orig_qty = base_qty_map.get(proj, 0.0)
                inc_qty = inc_qty_map.get(proj, 0.0) - removed_map_ref.get(proj, 0.0)
                new_qty = orig_qty + inc_qty
                rate_after = (new_qty / lw_val * 100.0) if (pd.notna(lw_val) and lw_val > 0) else np.nan
                ov_rows.append({
                    "项目": proj,
                    "原产量(kg)": float(orig_qty),
                    "调整量(kg)": float(inc_qty),
                    "调整后产量(kg)": float(new_qty),
                    "调整后产成率(%)": rate_after
                })

            summary_df = pd.DataFrame(ov_rows)
            if not summary_df.empty:
                exclude_for_sum = {"胸类","鸡头+鸡脖+骨架"}
                sum_base = summary_df[~summary_df["项目"].isin(exclude_for_sum)]
                total_row = {
                    "项目": "总计",
                    "原产量(kg)": float(sum_base["原产量(kg)"].sum()),
                    "调整量(kg)": float(sum_base["调整量(kg)"].sum()),
                    "调整后产量(kg)": float(sum_base["调整后产量(kg)"].sum()),
                }
                exclude_for_rate = {"胸类","鸡头+鸡脖+骨架"}
                base_for_rate = summary_df[~summary_df["项目"].isin(exclude_for_rate)]["调整后产量(kg)"]
                adj_qty_for_rate = float(base_for_rate.sum()) if not base_for_rate.empty else 0.0
                tot_rate = (adj_qty_for_rate / lw_val * 100.0) if (pd.notna(lw_val) and lw_val > 0) else np.nan
                total_row["调整后产成率(%)"] = tot_rate
                summary_df = pd.concat([summary_df, pd.DataFrame([total_row])], ignore_index=True)
                display_global = summary_df.copy()
                for _c in ["原产量(kg)", "调整量(kg)", "调整后产量(kg)", "调整后产成率(%)"]:
                    if _c in display_global.columns:
                        display_global[_c] = pd.to_numeric(display_global[_c], errors="coerce").round(2)
                display_global["调整后产成率(%)"] = display_global["调整后产成率(%)"].apply(
                    lambda v: "" if pd.isna(v) else f"{float(v):.2f}%"
                )
                export_restore_day = summary_df.copy()
                st.markdown("### 组合还原后产成率总览")
                st.dataframe(display_global, use_container_width=True)

        # —— 当日物料号还原明细（下钻） —— #
        try:
            if has_fixed_yield:
                fixed_day = minors.loc[
                    minors["日期"].eq(ref_day)
                    & minors["子类"].isin(BONELESS_YIELDS)
                    & minors["部位大类"].isin(BONELESS_PARTS)
                ]
                for code, rows in fixed_day.groupby("子类"):
                    fixed_qty = rows["产量(kg)"].sum()
                    if fixed_qty == 0:
                        continue
                    for part, part_qty in rows.groupby("部位大类")["产量(kg)"].sum().items():
                        detail_ref.append({
                            "日期": ref_day,
                            "物料号": code,
                            "源产量(kg)": fixed_qty,
                            "目标部位": part,
                            "目标产成率(%)": np.nan,
                            "分配比例(%)": BONELESS_YIELDS[code][part] * 100,
                            "增量(kg)": part_qty,
                            "还原方式": "固定比例（已计入原产量）",
                        })
            if detail_ref:
                detail_df = pd.DataFrame(detail_ref)
                if not detail_df.empty:
                    st.markdown("### 物料号还原明细（当日）")
                    st.dataframe(detail_df, use_container_width=True)
        except Exception:
            pass

        # —— 月累计：本月起至所选日，按月累计权重一次性分配 —— #
        try:
            month_mask = (overview["日期"] >= month_start) & (overview["日期"] <= ref_day)
            over_month = overview.loc[month_mask].copy()
            # 月累计权重直接来自月初至选定日的各部位累计产量。
            # 当日还原仍走上面的 _calc_for_day，不受这里的月累计口径影响。
            inc_month = {}
            removed_month = {}
            fallback_warnings_month = []
            month_restore_weights = _build_restore_period_weight_dict(weight_overview, month_start, ref_day)

            # 汇总月累计期间的整鸡物料净产量，再按同一套月累计权重一次性分配。
            # 这样某一天目标部位为负数时，不会阻止该天的整鸡数量使用月累计结构。
            month_whole_qty = {}
            month_whole_dates = {}
            try:
                if minors is not None and not minors.empty:
                    minors_month = minors.copy()
                    minors_month["_restore_date"] = pd.to_datetime(
                        minors_month["日期"], errors="coerce"
                    ).dt.normalize()
                    minors_month = minors_month.loc[
                        (minors_month["_restore_date"] >= month_start)
                        & (minors_month["_restore_date"] <= ref_day)
                    ].copy()
                    code_col_month = "子类" if "子类" in minors_month.columns else None
                    if code_col_month is None:
                        for cand in ["品项", "物料号", "名称", "物料"]:
                            if cand in minors_month.columns:
                                code_col_month = cand
                                break
                    if code_col_month is not None and not minors_month.empty:
                        minors_month[code_col_month] = minors_month[code_col_month].astype(str).str.strip()
                        minors_month["部位大类"] = minors_month["部位大类"].map(_unify)
                        whole_month = minors_month.loc[
                            minors_month["部位大类"] == "整鸡类"
                        ].copy()
                        if not whole_month.empty:
                            grouped_whole = whole_month.groupby(code_col_month, as_index=False).agg(
                                {"产量(kg)": "sum", "_restore_date": "min"}
                            )
                            for _, whole_row in grouped_whole.iterrows():
                                code_raw = whole_row[code_col_month]
                                canon_code = _canon_code_val(code_raw)
                                qty = float(whole_row["产量(kg)"]) if pd.notna(whole_row["产量(kg)"]) else 0.0
                                if qty == 0:
                                    continue
                                month_whole_qty[canon_code] = month_whole_qty.get(canon_code, 0.0) + qty
                                month_whole_dates[canon_code] = whole_row["_restore_date"]
            except Exception:
                month_whole_qty = {}
                month_whole_dates = {}

            for canon_code, qty in month_whole_qty.items():
                targets_raw = restore_mapping.get(canon_code, [])
                if not targets_raw:
                    fallback_warnings_month.append({
                        "日期": month_whole_dates.get(canon_code, month_start),
                        "物料号": canon_code,
                        "数量": qty,
                        "原因": "未配置物料还原映射",
                    })
                    continue
                targets = [_unify(t) for t in targets_raw if t]
                valid_targets = [
                    target for target in targets
                    if float(month_restore_weights.get(target, 0.0)) > 0
                ]
                if not valid_targets:
                    fallback_warnings_month.append({
                        "日期": month_whole_dates.get(canon_code, month_start),
                        "物料号": canon_code,
                        "数量": qty,
                        "原因": "月累计目标部位没有正数权重",
                    })
                    continue
                total_weight = sum(float(month_restore_weights[target]) for target in valid_targets)
                if total_weight <= 0:
                    continue
                removed_month["整鸡类"] = removed_month.get("整鸡类", 0.0) + qty
                for target in valid_targets:
                    inc_month[target] = inc_month.get(target, 0.0) + qty * float(
                        month_restore_weights[target]
                    ) / total_weight

            if fallback_warnings_month:
                warning_rows = [
                    f"{pd.Timestamp(item['日期']).strftime('%Y-%m-%d')} {item['物料号']} "
                    f"({float(item['数量']):.2f}kg，{item.get('原因', '目标部位无有效权重')})"
                    for item in fallback_warnings_month[:10]
                ]
                more = f"；另有 {len(fallback_warnings_month) - 10} 条" if len(fallback_warnings_month) > 10 else ""
                st.warning("月累计整鸡还原缺少可用的目标部位结构，已保留原量：" + "；".join(warning_rows) + more)

            if not over_month.empty:
                month_base = over_month.groupby("项目", as_index=False)["产量(kg)"].sum()
                month_qty_map = {str(row["项目"]): float(row["产量(kg)"]) for _, row in month_base.iterrows()}
                _ensure_chest(month_qty_map)
                _ensure_chest(inc_month)

                show_projects_m = set(list(month_qty_map.keys()) + list(inc_month.keys()) + list(removed_month.keys()))
                if show_projects_m:
                    row_order_m = []
                    if 'ORDER' in globals():
                        row_order_m = [p for p in ORDER if p in show_projects_m]
                    remainder_m = [p for p in show_projects_m if p not in row_order_m]
                    remainder_m.sort()
                    row_order_m.extend(remainder_m)

                    lw_month = float("nan")
                    try:
                        if df_lw is not None and not df_lw.empty:
                            dcol = next((c for c in ["日期","交鸡日期","记帐日期","记账日期","凭证日期","过账日期"] if c in df_lw.columns), None)
                            vcol = next((c for c in ["毛鸡净重(kg)","毛鸡净重","净重","净重(kg)"] if c in df_lw.columns), None)
                            if dcol and vcol:
                                _lw = df_lw[[dcol, vcol]].copy()
                                _lw.columns = ["日期","_lw"]
                                _lw["日期"] = pd.to_datetime(_lw["日期"], errors="coerce").dt.normalize()
                                mask_lw = (_lw["日期"] >= month_start) & (_lw["日期"] <= ref_day)
                                lw_month = _lw.loc[mask_lw, "_lw"].sum()
                    except Exception:
                        lw_month = float("nan")

                    month_rows = []
                    for proj in row_order_m:
                        orig_qty = month_qty_map.get(proj, 0.0)
                        adj_qty = inc_month.get(proj, 0.0) - removed_month.get(proj, 0.0)
                        new_qty = orig_qty + adj_qty
                        rate_after = (new_qty / lw_month * 100.0) if (pd.notna(lw_month) and lw_month > 0) else np.nan
                        month_rows.append({
                            "项目": proj,
                            "原产量(kg)": float(orig_qty),
                            "调整量(kg)": float(adj_qty),
                            "调整后产量(kg)": float(new_qty),
                            "调整后产成率(%)": rate_after
                        })

                    month_summary = pd.DataFrame(month_rows)
                    if not month_summary.empty:
                        exclude_for_sum = {"胸类","鸡头+鸡脖+骨架"}
                        sum_base_m = month_summary[~month_summary["项目"].isin(exclude_for_sum)]
                        total_row_m = {
                            "项目": "总计",
                            "原产量(kg)": float(sum_base_m["原产量(kg)"].sum()),
                            "调整量(kg)": float(sum_base_m["调整量(kg)"].sum()),
                            "调整后产量(kg)": float(sum_base_m["调整后产量(kg)"].sum()),
                        }
                        base_for_rate_m = month_summary[~month_summary["项目"].isin(exclude_for_sum)]["调整后产量(kg)"]
                        adj_qty_for_rate_m = float(base_for_rate_m.sum()) if not base_for_rate_m.empty else 0.0
                        tot_rate_m = (adj_qty_for_rate_m / lw_month * 100.0) if (pd.notna(lw_month) and lw_month > 0) else np.nan
                        total_row_m["调整后产成率(%)"] = tot_rate_m
                        month_summary = pd.concat([month_summary, pd.DataFrame([total_row_m])], ignore_index=True)
                        display_month = month_summary.copy()
                        for _c in ["原产量(kg)", "调整量(kg)", "调整后产量(kg)", "调整后产成率(%)"]:
                            if _c in display_month.columns:
                                display_month[_c] = pd.to_numeric(display_month[_c], errors="coerce").round(2)
                        display_month["调整后产成率(%)"] = display_month["调整后产成率(%)"].apply(_fmt_pct)
                        export_restore_month = month_summary.copy()
                        st.markdown("### 组合还原后产成率总览（月累计）")
                        st.dataframe(display_month, use_container_width=True)
        except Exception:
            pass

except Exception as _e:
    st.error(f"自定义部位还原（同日）模块异常：{_e}")

# === 报表下载 ===
try:
    th_cols = ["产量(kg)","销量(kg)","含税金额","原产量(kg)","调整量(kg)","调整后产量(kg)"]
    # 当日总览允许缺失：缺失时仍可下载，导出时自动跳过该分段
    have_all = all([
        export_core_summary is not None and not export_core_summary.empty,
        export_month_cum is not None and not export_month_cum.empty,
        export_restore_day is not None and not export_restore_day.empty,
        export_restore_month is not None and not export_restore_month.empty,
    ])
    if have_all:
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            sheet_name = "报表"
            start_row = 0

            sections = [
                ("核心指标概览", export_core_summary),
                ("当日总览", export_daily_overview),
                ("本月至今累计", export_month_cum),
                ("部位还原后的产成率", export_restore_day),
                ("组合还原后产成率总览（月累计）", export_restore_month),
            ]

            for title, df_sec in sections:
                if df_sec is None or df_sec.empty:
                    continue
                if title == "核心指标概览":
                    start_row += _write_core_summary_excel_section(writer, sheet_name, start_row, df_sec, title)
                    continue
                df_sec.to_excel(writer, sheet_name=sheet_name, index=False, startrow=start_row+1)
                ws = writer.sheets.get(sheet_name)
                if ws is None:
                    ws = writer.book[sheet_name]
                ws.cell(row=start_row+1, column=1, value=title)
                _apply_excel_formats_by_header(
                    ws=ws,
                    header_row=start_row + 2,
                    data_start_row=start_row + 3,
                    data_end_row=start_row + 2 + len(df_sec),
                    col_format_map=_build_excel_col_format_map(df_sec.columns),
                )
                start_row += len(df_sec) + 3  # 标题行 + 数据 + 间隔行

            trend_slaughter = pd.DataFrame()
            trend_price = pd.DataFrame()
            trend_rate = pd.DataFrame()
            try:
                sel_dt = pd.to_datetime(sel, errors="coerce").normalize()
            except Exception:
                sel_dt = pd.NaT
            if sel_dt is None or pd.isna(sel_dt):
                try:
                    sel_dt = pd.to_datetime(overview["日期"], errors="coerce").max()
                    if pd.notna(sel_dt):
                        sel_dt = sel_dt.normalize()
                except Exception:
                    sel_dt = pd.NaT
            if pd.notna(sel_dt):
                month_start = sel_dt.replace(day=1)
                ov_days = pd.to_datetime(overview["日期"], errors="coerce").dt.normalize()
                days_in_range = [
                    d.to_pydatetime()
                    for d in pd.date_range(month_start, sel_dt, freq="D")
                ]
                if days_in_range:
                    trend_slaughter = _build_trend_slaughter(days_in_range, df_lw)
                    frames = []
                    for _d in days_in_range:
                        day_df = build_overview_table_for_day(
                            overview,
                            _d,
                            df_lw,
                            total_qty_df=total_qty_df,
                            percent_as_text=False,
                            round_values=False,
                            minors=minors,
                            restore_mapping=restore_mapping_state,
                            show_export_chicken_before_restoration=True,
                        )
                        if day_df is None or day_df.empty:
                            continue
                        sub = day_df[["项目", "含税单价", "产成率%"]].copy()
                        sub["日期"] = _d
                        frames.append(sub)
                    if frames:
                        month_trend = pd.concat(frames, ignore_index=True)
                        price_pivot = month_trend.pivot_table(
                            index="项目",
                            columns="日期",
                            values="含税单价",
                            aggfunc="first",
                        )
                        rate_pivot = month_trend.pivot_table(
                            index="项目",
                            columns="日期",
                            values="产成率%",
                            aggfunc="first",
                        )
                        price_pivot = price_pivot.reindex(index=ORDER)
                        rate_pivot = rate_pivot.reindex(index=ORDER)
                        price_pivot = price_pivot.reindex(columns=days_in_range)
                        rate_pivot = rate_pivot.reindex(columns=days_in_range)
                        col_labels = [f"{d.month}月{d.day}日" for d in days_in_range]
                        price_pivot.columns = col_labels
                        rate_pivot.columns = col_labels

                        trend_price = price_pivot.reset_index().rename(columns={"项目":"含税单价"})
                        trend_rate = rate_pivot.reset_index().rename(columns={"项目":"产成率"})
                        trend_price = _mark_trend_missing_liveweight_days(trend_price, days_in_range, df_lw)
                        trend_rate = _mark_trend_missing_liveweight_days(trend_rate, days_in_range, df_lw)
                        trend_price = _add_trend_month_cumulative(trend_price, export_month_cum, "含税单价")
                        trend_rate = _add_trend_month_cumulative(trend_rate, export_month_cum, "产成率%")

            _write_month_trend_sheet(writer, trend_slaughter, trend_price, trend_rate)
            _write_month_trend_chart(writer, trend_slaughter, trend_price)

            if export_minors is not None and not export_minors.empty:
                export_minors.to_excel(writer, sheet_name="SKU子类明细", index=False)
                ws_m = writer.sheets.get("SKU子类明细")
                _apply_excel_formats_by_header(
                    ws=ws_m,
                    header_row=1,
                    data_start_row=2,
                    data_end_row=1 + len(export_minors),
                    col_format_map=_build_excel_col_format_map(export_minors.columns),
                )
            if export_month_code_detail is not None and not export_month_code_detail.empty:
                export_month_code_detail.to_excel(writer, sheet_name="物料月均价明细", index=False)
                ws_d = writer.sheets.get("物料月均价明细")
                _apply_excel_formats_by_header(
                    ws=ws_d,
                    header_row=1,
                    data_start_row=2,
                    data_end_row=1 + len(export_month_code_detail),
                    col_format_map=_build_excel_col_format_map(export_month_code_detail.columns),
                )

        st.download_button(
            "下载报表（XLSX）",
            data=buffer.getvalue(),
            file_name="报表.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    else:
        missing = []
        if export_month_cum is None or export_month_cum.empty:
            missing.append("本月至今累计")
        if export_restore_day is None or export_restore_day.empty:
            missing.append("部位还原后的产成率")
        if export_restore_month is None or export_restore_month.empty:
            missing.append("组合还原后产成率总览（月累计）")
        if export_core_summary is None or export_core_summary.empty:
            missing.append("核心指标概览")
        if missing:
            st.info("请先生成全部数据后再下载报表（缺少：" + "、".join(missing) + "）。")
except Exception as _e:
    st.error(f"报表下载生成失败：{_e}")


