# -*- coding: utf-8 -*-
"""
从 valid_trials_merged.csv 中的所有 NCTID 对应的 XML 里提取 serious adverse events (SAE) 信息，
计算整体 SAE rate、各 treatment group SAE rate，并保留详细分类信息。

输出：一个 JSON 文件，格式大致为：
{
  "NCT00000172": {
    "nctid": "NCT00000172",
    "total_sae_rate": 0.123456,
    "group_sae_rates": {
        "P1": 0.111111,
        "P2": 0.142857
    },
    "total_subjects_at_risk": 100,
    "total_subjects_affected": 12,
    "group_details": {
        "P1": {"subjects_at_risk": 45, "subjects_affected": 5},
        "P2": {"subjects_at_risk": 55, "subjects_affected": 7}
    },
    "sae_categories": [
        {
            "title": "Total",
            "events": [
                {
                    "sub_title": "Total, serious adverse events",
                    "counts": {
                        "P1": {"subjects_at_risk": 45, "subjects_affected": 5},
                        "P2": {"subjects_at_risk": 55, "subjects_affected": 7}
                    }
                },
                ...
            ]
        },
        {
            "title": "Cardiac disorders",
            "events": [...],
        },
        ...
    ]
  },
  ...
}
"""

import os
import csv
import json
import xml.etree.ElementTree as ET
from collections import defaultdict

from tqdm import tqdm

# 这个函数来源于你之前的代码，负责返回所有 XML 路径
from utils import get_path_of_all_xml_file


# ---------------------- 小工具函数 ---------------------- #

def safe_int(x):
    """把 XML 属性安全地转成 int，空字符串/None 都当成 0。"""
    if x is None:
        return 0
    s = str(x).strip()
    if s == "":
        return 0
    try:
        return int(s)
    except ValueError:
        # 有些可能是 "3.0" 这种
        try:
            return int(float(s))
        except Exception:
            return 0


# ---------------------- XML 解析：单个 trial ---------------------- #

def parse_serious_events_from_xml_file(xml_file_path):
    """
    从单个 XML 文件中提取 serious_events 信息：
    - 总 SAE rate （Total, serious adverse events）
    - 各 group 的 SAE rate
    - 各 category 的详细事件 counts
    """
    try:
        tree = ET.parse(xml_file_path)
        root = tree.getroot()
    except Exception as e:
        print(f"[WARN] Error parsing {xml_file_path}: {e}")
        return None

    serious_events_elem = root.find(".//serious_events")
    if serious_events_elem is None:
        # 这个 trial 根本没有 serious_events 模块
        return None

    # 基本结构
    nctid = root.findtext(".//id_info/nct_id", default=None)
    result = {
        "nctid": nctid,
        "total_sae_rate": None,
        "group_sae_rates": {},
        "total_subjects_at_risk": 0,
        "total_subjects_affected": 0,
        "group_details": {},
        "sae_categories": []
    }

    category_list = serious_events_elem.find("category_list")

    # ---------- 1. 先在 "Total" 这个类别里找 "Total, serious adverse events" ---------- #
    total_affected_by_group = {}
    total_at_risk_by_group = {}

    if category_list is not None:
        for category in category_list.findall("category"):
            category_title = category.findtext("title", default="Unknown")
            if category_title is None:
                category_title = "Unknown"

            if category_title == "Total":
                event_list = category.find("event_list")
                if event_list is None:
                    continue

                for event in event_list.findall("event"):
                    sub_title = event.findtext("sub_title", default="Unknown")
                    sub = (sub_title or "").strip().lower()
                    # 使用小写包含匹配，更稳健
                    if "total, serious adverse events" in sub:
                        for counts_elem in event.findall("counts"):
                            group_id = counts_elem.get("group_id")
                            if group_id is None:
                                # 极少数情况可能没写 group_id，直接跳过
                                continue
                            subjects_affected = safe_int(
                                counts_elem.get("subjects_affected")
                            )
                            subjects_at_risk = safe_int(
                                counts_elem.get("subjects_at_risk")
                            )
                            total_affected_by_group[group_id] = subjects_affected
                            total_at_risk_by_group[group_id] = subjects_at_risk

    # ---------- 2. 用 Total 信息计算全局 SAE rate 和每个 group 的 SAE rate ---------- #
    if total_affected_by_group and total_at_risk_by_group:
        total_affected = sum(total_affected_by_group.values())
        total_at_risk = sum(total_at_risk_by_group.values())

        result["total_subjects_affected"] = total_affected
        result["total_subjects_at_risk"] = total_at_risk

        if total_at_risk > 0:
            result["total_sae_rate"] = round(total_affected / total_at_risk, 6)

        for group_id in total_affected_by_group:
            affected = total_affected_by_group[group_id]
            at_risk = total_at_risk_by_group[group_id]
            if at_risk > 0:
                rate = round(affected / at_risk, 6)
            else:
                rate = 0.0

            result["group_sae_rates"][group_id] = rate
            result["group_details"][group_id] = {
                "subjects_at_risk": at_risk,
                "subjects_affected": affected
            }

    # ---------- 3. 把所有 category / event 的原始 counts 存下来 ---------- #
    if category_list is not None:
        for category in category_list.findall("category"):
            category_title = category.findtext("title", default="Unknown")
            if category_title is None:
                category_title = "Unknown"

            category_data = {
                "title": category_title,
                "events": []
            }

            event_list = category.find("event_list")
            if event_list is not None:
                for event in event_list.findall("event"):
                    sub_title = event.findtext("sub_title", default="Unknown")
                    event_data = {
                        "sub_title": sub_title,
                        "counts": {}
                    }

                    for counts_elem in event.findall("counts"):
                        group_id = counts_elem.get("group_id")
                        if group_id is None:
                            continue
                        subjects_affected = safe_int(
                            counts_elem.get("subjects_affected")
                        )
                        subjects_at_risk = safe_int(
                            counts_elem.get("subjects_at_risk")
                        )
                        event_data["counts"][group_id] = {
                            "subjects_affected": subjects_affected,
                            "subjects_at_risk": subjects_at_risk
                        }

                    category_data["events"].append(event_data)

            result["sae_categories"].append(category_data)

    return result


# ---------------------- XML 索引：nctid -> xml_path ---------------------- #

def build_xml_index():
    """
    利用 get_path_of_all_xml_file() 把所有 XML 路径扫一遍，
    建立 nctid -> xml_path 的映射，避免对目录结构的硬编码。
    """
    xml_paths = get_path_of_all_xml_file()
    mapping = {}

    print("[INFO] Building XML index (nctid -> xml_path) ...")
    for path in tqdm(xml_paths):
        fname = os.path.basename(path)
        if not fname.lower().endswith(".xml"):
            continue
        nctid = os.path.splitext(fname)[0].upper()  # 文件名本身就是 NCTid
        mapping[nctid] = path

    print(f"[INFO] Indexed {len(mapping)} XML files.")
    return mapping


# ---------------------- 主流程：遍历 valid_trials_merged.csv ---------------------- #

def process_valid_trials_with_sae(valid_trials_csv, output_json_file):
    """
    从 valid_trials_merged.csv 读取所有 nctid，
    通过 XML 提取 SAE 信息并保存为 JSON。

    Args:
        valid_trials_csv: 你的 valid_trials_merged.csv 路径（至少包含 'nctid' 列）
        output_json_file: 输出 JSON 路径
    """
    # 1. 读取 nctid 列表
    nctids = []
    with open(valid_trials_csv, "r", newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            nctid = row.get("nctid")
            if not nctid:
                continue
            nctids.append(nctid.strip().upper())

    print(f"[INFO] Loaded {len(nctids)} trials from {valid_trials_csv}")

    # 2. 建立 XML 索引
    xml_index = build_xml_index()

    # 3. 遍历所有 trial，抽取 SAE 信息
    all_sae_results = {}
    missing_xml = []
    no_sae_section = []

    print("[INFO] Extracting SAE info for each trial ...")
    for nctid in tqdm(nctids):
        xml_path = xml_index.get(nctid)
        if xml_path is None:
            missing_xml.append(nctid)
            continue

        sae_data = parse_serious_events_from_xml_file(xml_path)
        if sae_data is None:
            # 有 xml 但没 serious_events 模块
            no_sae_section.append(nctid)
            continue

        all_sae_results[nctid] = sae_data

    # 4. 保存 JSON
    os.makedirs(os.path.dirname(output_json_file), exist_ok=True)
    with open(output_json_file, "w", encoding="utf-8") as f:
        json.dump(all_sae_results, f, indent=2, ensure_ascii=False)

    print(f"[INFO] SAE data extracted for {len(all_sae_results)} trials.")
    print(f"[INFO] Results saved to {output_json_file}")

    if missing_xml:
        print(f"[WARN] XML NOT FOUND for {len(missing_xml)} trials, e.g. {missing_xml[:5]}")
    if no_sae_section:
        print(f"[INFO] Trials with XML but WITHOUT <serious_events>: {len(no_sae_section)}")

    return all_sae_results


# ---------------------- 脚本入口 ---------------------- #

if __name__ == "__main__":
    # 根据你的实际路径改这里
    valid_trials_csv = "data/valid_trials_merged.csv"
    output_json_file = "data/sae_data.json"

    sae_results = process_valid_trials_with_sae(valid_trials_csv, output_json_file)
