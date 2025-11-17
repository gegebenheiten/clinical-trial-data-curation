# -*- coding: utf-8 -*-

"""
把 TrialBench trial-approval-forecasting 中的 label 合并到你自己的 valid_trials.csv 里。

1. 遍历 data/trial-approval-forecasting/Phase*/train_y.csv 和 test_y.csv，
   读取 (nctid, label)。
2. 读取 data/valid_trials.csv (格式: nctid,label,phase,study_first_submitted,conditions)。
   - 如果 nctid 已经存在：
       * 如果 label 不同，以 TrialBench 为准覆盖，
         同时把冲突记录到 data/label_conflicts.csv。
   - 如果 nctid 不存在：
       * 从本地 xml 里读出 phase / study_first_submitted / conditions，
         作为一行追加到 valid_trials；
         同时把这些新 trial 记录到 data/new_trials.csv。
3. 合并后的总表保存为 data/valid_trials_merged.csv。
"""

import os
from glob import glob

import pandas as pd
import xml.etree.ElementTree as ET
from tqdm import tqdm

# 你原来 valid_trials.csv 的路径（按自己的目录改）
VALID_TRIALS_PATH = "data/valid_trials.csv"
OUT_VALID_TRIALS_PATH = "data/valid_trials_merged.csv"

# TrialBench trial-approval-forecasting 的路径（按自己的目录改）
TRIALBENCH_DIR = "/opt/workspace/dataset/research/ML2/Trialbench/data/trial-approval-forecasting"

# 本地 clinicaltrials.gov xml 路径工具
from utils import get_path_of_all_xml_file

# 输出一些辅助文件
CONFLICT_PATH = "data/label_conflicts.csv"
NEW_TRIALS_PATH = "data/new_trials.csv"


def load_trialbench_labels():
    labels = {}
    y_files = glob(os.path.join(TRIALBENCH_DIR, "Phase*", "*_y.csv"))

    for yfile in y_files:
        print(f"[INFO] Loading {yfile}")
        with open(yfile, "r") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                if i == 0 and "outcome" in line.lower():
                    continue
                parts = line.split(",")
                if len(parts) != 2:
                    continue
                nctid, lab = parts[0].strip().upper(), parts[1].strip()
                labels[nctid] = int(lab)
    print(f"[INFO] Total NCTs from TrialBench: {len(labels)}")
    return labels


def build_xml_map():
    """
    建立 nctid -> xml_path 的映射，避免后面反复遍历。
    假设文件名为 NCTxxxxxx.xml。
    """
    xml_map = {}
    print("[INFO] Indexing all xml files ...")
    for path in tqdm(get_path_of_all_xml_file()):
        fname = os.path.basename(path)
        if not fname.lower().endswith(".xml"):
            continue
        nctid = os.path.splitext(fname)[0].upper()  # NCT00000102
        xml_map[nctid] = path
    print(f"[INFO] Indexed {len(xml_map)} xml files")
    return xml_map


def get_meta_from_xml(nctid, xml_map):
    """
    从本地 xml 中提取 phase / study_first_submitted / conditions。
    找不到就返回空字符串。
    """
    path = xml_map.get(nctid)
    if path is None:
        return "", "", ""

    try:
        root = ET.parse(path).getroot()
    except Exception as e:
        print(f"[WARN] Failed to parse xml for {nctid}: {e}")
        return "", "", ""

    phase = root.findtext("phase", default="") or ""
    study_first_submitted = root.findtext("study_first_submitted", default="") or ""
    conds = [c.text.lower() for c in root.findall("condition") if c.text]
    conditions = ";".join(conds)
    return phase, study_first_submitted, conditions


def main():
    # 1. TrialBench 所有 label
    tb_labels = load_trialbench_labels()

    # 2. 读取你自己的 valid_trials.csv
    print(f"[INFO] Loading {VALID_TRIALS_PATH}")
    df = pd.read_csv(VALID_TRIALS_PATH)
    # 统一大写，避免大小写问题
    df["nctid"] = df["nctid"].astype(str).str.upper()
    df = df.set_index("nctid")

    # 确保列存在
    for col in ["label", "phase", "study_first_submitted", "conditions"]:
        if col not in df.columns:
            df[col] = "" if col != "label" else -1

    # 3. 建立 xml 映射
    xml_map = build_xml_map()

    conflicts = []  # label 不一致的
    new_trials = []  # 原来没有的新 trial

    print("[INFO] Merging TrialBench labels into valid_trials ...")
    for nctid, lab in tqdm(tb_labels.items()):
        if nctid in df.index:
            # 已存在 -> 比 label
            try:
                old_lab = int(df.at[nctid, "label"])
            except Exception:
                old_lab = df.at[nctid, "label"]

            if old_lab != lab:
                conflicts.append(
                    {
                        "nctid": nctid,
                        "old_label": old_lab,
                        "trialbench_label": lab,
                    }
                )
                df.at[nctid, "label"] = lab
        else:
            # 不存在 -> 新 trial，需要从 xml 抓元信息
            phase, sfs, conds = get_meta_from_xml(nctid, xml_map)
            df.loc[nctid] = [lab, phase, sfs, conds]
            new_trials.append(
                {
                    "nctid": nctid,
                    "label": lab,
                    "phase": phase,
                    "study_first_submitted": sfs,
                    "conditions": conds,
                }
            )

    # 4. 写出结果
    df.reset_index().to_csv(OUT_VALID_TRIALS_PATH, index=False)
    print(f"[INFO] Saved merged file to {OUT_VALID_TRIALS_PATH}")

    if conflicts:
        pd.DataFrame(conflicts).to_csv(CONFLICT_PATH, index=False)
        print(f"[INFO] Saved {len(conflicts)} label conflicts to {CONFLICT_PATH}")
    else:
        print("[INFO] No label conflicts.")

    if new_trials:
        pd.DataFrame(new_trials).to_csv(NEW_TRIALS_PATH, index=False)
        print(f"[INFO] Saved {len(new_trials)} new trials to {NEW_TRIALS_PATH}")
    else:
        print("[INFO] No new trials added.")


if __name__ == "__main__":
    main()
