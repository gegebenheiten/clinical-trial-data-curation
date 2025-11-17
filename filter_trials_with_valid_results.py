# -*- coding: utf-8 -*-

import os
import csv
import pickle
from xml.dom import minidom
from xml.etree import ElementTree as ET
from collections import defaultdict
from time import time
import re
from tqdm import tqdm
import requests

# import sys
# sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import get_path_of_all_xml_file, walkData

drop_set = [
    "Active, not recruiting",
    "Enrolling by invitation",
    "No longer available",
    "Not yet recruiting",
    "Recruiting",
    "Temporarily not available",
    "Unknown status",
]

"""
14 overall_status
Active, not recruiting
Approved for marketing
Available
Completed
Enrolling by invitation
No longer available
Not yet recruiting
Recruiting
Suspended
Temporarily not available
Terminated
Unknown status
Withdrawn
Withheld
"""


def nctid2label_dict():
    with open("IQVIA/outcome2label.txt", "r") as fin:
        outcome2label = {
            line.split("\t")[0]: int(line.strip().split("\t")[1])
            for line in fin.readlines()
        }

    with open("IQVIA/trial_outcomes_v1.csv", "r") as f:
        reader = list(csv.reader(f))
        # skip header
        nctid2outcome = {row[0]: row[1] for row in reader[1:]}

    return {
        nctid: outcome2label[outcome]
        for nctid, outcome in nctid2outcome.items()
        if outcome in outcome2label
    }


nctid2label = nctid2label_dict()


def root2outcome(root):
    result_list = []
    walkData(root, prefix="", result_list=result_list)

    # keep items whose key contains 'p_value'
    filter_func = lambda x: "p_value" in x[0]
    outcome_list = list(filter(filter_func, result_list))

    if len(outcome_list) == 0:
        return None

    outcome = outcome_list[0][1]
    if not outcome:
        return None

    outcome = outcome.strip()
    if not outcome:
        return None

    if outcome[0] == "<":
        return 1
    if outcome[0] == ">":
        return 0
    if outcome[0] == "=":
        outcome = outcome[1:]

    try:
        label = float(outcome)
        if label < 0.05:
            return 1
        else:
            return 0
    except Exception:
        return None


def xml_file_2_tuple(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    nctid_elem = root.find("id_info").find("nct_id")
    nctid = nctid_elem.text if nctid_elem is not None else ""

    # nctid example: 'NCT00000102'

    phase_elem = root.find("phase")
    phase = phase_elem.text if phase_elem is not None else ""

    study_first_submitted_elem = root.find("study_first_submitted")
    study_first_submitted = (
        study_first_submitted_elem.text if study_first_submitted_elem is not None else ""
    )

    study_type_elem = root.find("study_type")
    study_type = study_type_elem.text if study_type_elem is not None else ""

    if study_type != "Interventional":
        # invalid / not used
        return (None,)

    interventions = list(root.findall("intervention"))

    # drug or biological interventions
    drug_interventions = []
    for i in interventions:
        itype_elem = i.find("intervention_type")
        iname_elem = i.find("intervention_name")
        if itype_elem is None or iname_elem is None:
            continue
        if itype_elem.text in ("Drug", "Biological"):
            drug_interventions.append(iname_elem.text)

    if len(drug_interventions) == 0:
        # non-drug intervention, but still interventional trial
        return (None, True)

    try:
        status = root.find("overall_status").text
    except Exception:
        status = ""

    if status in drop_set:
        # invalid based on recruitment status
        return (None,)

    try:
        why_stop = root.find("why_stopped").text
    except Exception:
        why_stop = ""

    if nctid in nctid2label:
        label = nctid2label[nctid]
    else:
        label = root2outcome(root)
        label = -1 if label is None else label

    conditions = [i.text for i in root.findall("condition") if i.text is not None]
    conditions = [i.lower() for i in conditions]

    return (
        conditions,
        label,
        phase,
        study_first_submitted,
        why_stop,
        nctid,
        study_type == "Interventional",
        len(drug_interventions) > 0,
    )


def process_all():
    output_file = "data/valid_trials.csv"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    input_file_lst = get_path_of_all_xml_file()
    fieldname = ["nctid", "label", "phase", "study_first_submitted", "conditions"]

    total_file_count = len(input_file_lst)
    intervention_data_count = 0
    drug_data_count = 0
    valid_data_count = 0

    print(f"Total clinicaltrials.gov xml files: {total_file_count}")

    # write header
    with open(output_file, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldname)
        writer.writeheader()

    # append data
    with open(output_file, "a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldname)

        for file in tqdm(input_file_lst[:]):
            result = xml_file_2_tuple(file)

            if len(result) == 1:
                # invalid trial
                continue
            elif len(result) == 2:
                # non-drug intervention
                _, is_intervention = result
                if is_intervention:
                    intervention_data_count += 1
                continue

            (
                conditions,
                label,
                phase,
                study_first_submitted,
                why_stop,
                nctid,
                is_intervention,
                has_drug,
            ) = result

            # statistics
            if is_intervention:
                intervention_data_count += 1
            if has_drug:
                drug_data_count += 1

            # retain three more status: lack of efficacy, efficacy concern, accrual
            if (
                label == -1
                and why_stop is not None
                and (
                    "lack of efficacy" in why_stop.lower()
                    or "efficacy concern" in why_stop.lower()
                    or "accrual" in why_stop.lower()
                )
            ):
                label = 0

            if label == -1:
                continue

            # write data
            writer.writerow(
                {
                    "nctid": nctid,
                    "label": label,
                    "phase": phase,
                    "study_first_submitted": study_first_submitted,
                    "conditions": ";".join(conditions) if conditions else "",
                }
            )
            valid_data_count += 1

    print(f"Total trials: {total_file_count}")
    print(f"Interventional trials: {intervention_data_count}")
    print(f"Drug trials: {drug_data_count}")
    print(f"Valid trials with labels: {valid_data_count}")


if __name__ == "__main__":
    process_all()
