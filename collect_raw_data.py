import os, csv, pickle
import re
from xml.etree import ElementTree as ET
from collections import defaultdict
from time import time
from tqdm import tqdm

from utils import get_path_of_all_pd1_xml_file, walkData, get_path_of_all_xml_file_from_csv
from raw_data_to_feature import load_drug2smiles_pkl, drug_hit_smiles

# ========== 辅助函数 ==========
def safe_text(elem):
    return elem.text.strip() if elem is not None and elem.text else ''

def extract_label_from_xml(root):
    """
    从 XML 提取 label 的完整逻辑：
    1. 如果状态不是 'Completed'，则 label = -1（无效）
    2. 如果状态是 'Completed'，再尝试从 outcome 提取 p-value
    3. 如果 p-value < 0.05 → label = 1，否则 label = 0
    """
    status = safe_text(root.find('overall_status'))
    if status != 'Completed':
        return -1  # 非 Completed 试验，outcome 不可靠

    # 只有 Completed 试验才信任 p-value
    result_list = []
    walkData(root, prefix='', result_list=result_list) 
    filter_func = lambda x: 'p_value' in x[0] 
    outcome_list = list(filter(filter_func, result_list))
    if len(outcome_list) == 0:
        return -1  # 无 p-value 信息

    outcome = outcome_list[0][1]
    if outcome[0] == '<':
        return 1
    if outcome[0] == '>':
        return 0 
    if outcome[0] == '=':
        outcome = outcome[1:]
    try:
        p_val = float(outcome)
        return 1 if p_val < 0.05 else 0
    except:
        return -1

def safe_float(text, default=0.0):
    try:
        return float(text)
    except:
        return default


def nctid2label_dict():
    with open("IQVIA/outcome2label.txt", 'r') as fin:
        outcome2label = {line.split('\t')[0]: int(line.strip().split('\t')[1]) for line in fin.readlines()}
    with open("IQVIA/trial_outcomes_v1.csv", 'r') as f:
        nctid2outcome = {row[0]: row[1] for row in list(csv.reader(f))[1:]}
    return {nctid: outcome2label[outcome] for nctid, outcome in nctid2outcome.items() if outcome in outcome2label}

nctid2label = nctid2label_dict()

def load_disease2icd():
    disease2icd = {}
    with open('data/diseases.csv', 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            disease2icd[row[0].lower()] = row[1]
    return disease2icd

def extract_features_from_xml(root, disease2icd, drug2smiles):
    nct_id = safe_text(root.find('id_info/nct_id'))
    if not nct_id:
        return None

    # === Filter: only Interventional ===
    study_type = safe_text(root.find('study_type'))
    if study_type != 'Interventional':
        return None

    # === Label logic ===
    if nct_id in nctid2label:
        label = nctid2label[nct_id]
    else:
        # 尝试从 XML outcome 中提取
        label = extract_label_from_xml(root)

    # 对非 Completed 但被标为 1 的样本进行修正（理论上不会发生，但保险起见）
    status = safe_text(root.find('overall_status'))
    if status != 'Completed' and label == 1:
        label = -1
    why_stop = safe_text(root.find('why_stopped')).lower()
    if label == -1 and ('lack of efficacy' in why_stop or 'efficacy concern' in why_stop or 'accrual' in why_stop):
        label = 0
    if label == -1:
        return None  # skip unlabeled

    # === Interventions (Drug only for SMILES) ===
    interventions = root.findall('intervention')
    drug_interventions = [
        i for i in interventions if safe_text(i.find('intervention_type')) == 'Drug'
    ]
    # if not drug_interventions:
    #     return None

    # --- SMILES ---
    smiles_lst = []
    for i in drug_interventions:
        drug_name = safe_text(i.find('intervention_name')).lower()
        smiles = drug_hit_smiles(drug_name, drug2smiles)
        if smiles:
            smiles_lst.append(smiles)
    # if not smiles_lst:
    #     return None

    # --- ICD ---
    conditions_raw = [safe_text(c) for c in root.findall('condition') if safe_text(c)]
    conditions_lower = [c.lower() for c in conditions_raw]
    icdcode_lst = [disease2icd.get(c, None) for c in conditions_lower]
    icdcode_lst = [icd for icd in icdcode_lst if icd not in (None, 'None', '')]
    # if not icdcode_lst:
    #     return None

    # === Build record exactly as per your column spec ===
    record = {}

    # Basic ID
    record['nct_id'] = nct_id

    # --- Tabular intervention/arm counts ---
    arm_groups = root.findall('arm_group')
    arm_types = [safe_text(ag.find('arm_group_type')) for ag in arm_groups]
    record['Active Comparator Arm Number'] = float(arm_types.count('Active Comparator'))
    record['Experimental Arm Number'] = float(arm_types.count('Experimental'))
    record['Placebo Comparator Arm Number'] = float(arm_types.count('Placebo Comparator'))
    record['Sham Comparator Arm Number'] = float(arm_types.count('Sham Comparator'))
    record['No Intervention Arm Number'] = float(arm_types.count('No Intervention'))
    record['Other Arm Number'] = float(arm_types.count('Other'))

    intv_types = [safe_text(i.find('intervention_type')) for i in interventions]
    record['Behavioral intervention Number'] = float(intv_types.count('Behavioral'))
    record['Biological intervention Number'] = float(intv_types.count('Biological'))
    record['Combination Product intervention Number'] = float(intv_types.count('Combination Product'))
    record['Device intervention Number'] = float(intv_types.count('Device'))
    record['Diagnostic Test intervention Number'] = float(intv_types.count('Diagnostic Test'))
    record['Dietary Supplement intervention Number'] = float(intv_types.count('Dietary Supplement'))
    record['Drug intervention Number'] = float(intv_types.count('Drug'))
    record['Genetic intervention Number'] = float(intv_types.count('Genetic'))
    record['Procedure intervention Number'] = float(intv_types.count('Procedure'))
    record['Radiation intervention Number'] = float(intv_types.count('Radiation'))
    record['Other intervention Number'] = float(len([
        t for t in intv_types
        if t not in {'Drug', 'Biological', 'Device', 'Procedure', 'Radiation',
                    'Behavioral', 'Genetic', 'Dietary Supplement', 'Diagnostic Test', 'Combination Product'}
    ]))

    # --- Masking ---
    # 先尝试从 masking_type 提取（新格式）
    masking_types = [safe_text(m) for m in root.findall('study_design_info/masking_type')]

    # 如果为空，尝试从 masking 文本解析（旧格式）
    if not masking_types:
        masking_text = safe_text(root.find('study_design_info/masking'))
        # 从 masking 文本解析角色（仅当不是 "None" 时）
        if masking_text and masking_text.strip() != "None (Open Label)" and "None" not in masking_text:
            match = re.search(r'\(([^)]+)\)', masking_text)
            if match:
                roles = match.group(1).split(',')
                masking_types = [role.strip() for role in roles]
    record['MaskingType-Care Provider'] = float('Care Provider' in masking_types)
    record['MaskingType-Investigator'] = float('Investigator' in masking_types)
    record['MaskingType-Outcomes Assessor'] = float('Outcomes Assessor' in masking_types)
    record['MaskingType-Participant'] = float('Participant' in masking_types)
    record['study_design_info/masking_num'] = float(len(masking_types))

    # --- Text blocks ---
    record['brief_summary/textblock'] = safe_text(root.find('brief_summary/textblock'))
    record['brief_title'] = safe_text(root.find('brief_title'))
    conditions_raw = [safe_text(c) for c in root.findall('condition') if safe_text(c)]
    if len(conditions_raw) == 1:
        record['condition'] = conditions_raw[0]
    else:
        record['condition'] = ';'.join(conditions_raw)
    mesh_terms = [safe_text(m) for m in root.findall('condition_browse/mesh_term')]
    record['condition_browse/mesh_term'] = str(mesh_terms)
    record['eligibility/criteria/textblock'] = safe_text(root.find('eligibility/criteria/textblock'))
    
    eligibility = root.find('eligibility')
    record['eligibility/gender'] = safe_text(eligibility.find('gender')) if eligibility else ''
    record['eligibility/healthy_volunteers'] = safe_text(eligibility.find('healthy_volunteers')) if eligibility else ''
    record['eligibility/maximum_age'] = safe_text(eligibility.find('maximum_age')) if eligibility else ''
    record['eligibility/minimum_age'] = safe_text(eligibility.find('minimum_age')) if eligibility else ''

    # --- Numeric / Boolean ---
    record['enrollment'] = safe_float(safe_text(root.find('enrollment')))
    record['has_expanded_access'] = safe_text(root.find('has_expanded_access'))

    # --- ICD & SMILES ---
    icdcode_nested = []
    for condition in conditions_raw:
        icd_str = disease2icd.get(condition.lower(), "[]")
        icdcode_nested.append(icd_str)  # 直接追加字符串
    record['icdcode'] = str(icdcode_nested)
    record['smiless'] = str(smiles_lst) 

    # --- Intervention text ---
    descriptions = [safe_text(i.find('description')) for i in interventions if i.find('description') is not None]
    record['intervention/description'] = str(descriptions)
    # intervention/intervention_name
    names = [safe_text(i.find('intervention_name')) for i in interventions]
    record['intervention/intervention_name'] = str(names)

    # intervention_browse/mesh_term
    mesh_interventions = [safe_text(m) for m in root.findall('intervention_browse/mesh_term')]
    record['intervention_browse/mesh_term'] = str(mesh_interventions)

    # --- Keywords & Location ---
    keywords = [safe_text(kw) for kw in root.findall('keyword')]
    record['keyword'] = str(keywords)

    cities = []
    for loc in root.findall('location'):
        city_elem = loc.find('facility/address/city')
        if city_elem is not None:
            city_text = safe_text(city_elem)
            # 移除 ZIP 码（如 "Tucson 5318313" → "Tucson"）
            city_name = re.sub(r'\s+\d+$', '', city_text)
            cities.append(city_name)
    record['location/facility/address/city'] = str(cities)

    # --- IPD types ---
    ipd_types = [safe_text(t) for t in root.findall('ipd_info_type')]
    record['ipd_info_type-Analytic Code'] = float('Analytic Code' in ipd_types)
    record['ipd_info_type-Clinical Study Report (CSR)'] = float('Clinical Study Report (CSR)' in ipd_types)
    record['ipd_info_type-Informed Consent Form (ICF)'] = float('Informed Consent Form (ICF)' in ipd_types)
    record['ipd_info_type-Statistical Analysis Plan (SAP)'] = float('Statistical Analysis Plan (SAP)' in ipd_types)
    record['ipd_info_type-Study Protocol'] = float('Study Protocol' in ipd_types)

    # --- Study design & oversight ---
    record['number_of_arms'] = float(len(arm_groups))
    oversight = root.find('oversight_info')
    has_dmc_text = safe_text(oversight.find('has_dmc')) if oversight else ''
    record['oversight_info/has_dmc'] = has_dmc_text 
    is_device_text = safe_text(oversight.find('is_fda_regulated_device')) if oversight else ''
    record['oversight_info/is_fda_regulated_device'] = is_device_text
    is_drug_text = safe_text(oversight.find('is_fda_regulated_drug')) if oversight else ''
    record['oversight_info/is_fda_regulated_drug'] = is_drug_text

    patient_data = root.find('patient_data')
    record['patient_data/sharing_ipd'] = safe_text(patient_data.find('sharing_ipd')) if patient_data else ''

    record['phase'] = safe_text(root.find('phase'))
    resp_party = root.find('responsible_party')
    record['responsible_party/responsible_party_type'] = safe_text(resp_party.find('responsible_party_type')) if resp_party else ''
    lead_sponsor = root.find('sponsors/lead_sponsor')
    record['sponsors/lead_sponsor/agency_class'] = safe_text(lead_sponsor.find('agency_class')) if lead_sponsor else ''

    design = root.find('study_design_info')
    record['study_design_info/allocation'] = safe_text(design.find('allocation')) if design else ''
    record['study_design_info/intervention_model'] = safe_text(design.find('intervention_model')) if design else ''
    record['study_design_info/primary_purpose'] = safe_text(design.find('primary_purpose')) if design else ''
    record['study_type'] = study_type

    record['label'] = label

    return record

# ========== 主流程 ==========
def process_all():
    input_csv = './hint/nsclc_phase2_trials.csv'
    drug2smiles = load_drug2smiles_pkl()
    disease2icd = load_disease2icd()
    # xml_files = get_path_of_all_pd1_xml_file()
    xml_files = get_path_of_all_xml_file_from_csv(input_csv)
    output_file = 'data/pd1_nsclc_raw_data_phase2.csv'
    
    fieldnames = [
        'nct_id',
        'label', 
        'Active Comparator Arm Number',
        'Behavioral intervention Number',
        'Biological intervention Number',
        'Combination Product intervention Number',
        'Device intervention Number',
        'Diagnostic Test intervention Number',
        'Dietary Supplement intervention Number',
        'Drug intervention Number',
        'Experimental Arm Number',
        'Genetic intervention Number',
        'MaskingType-Care Provider',
        'MaskingType-Investigator',
        'MaskingType-Outcomes Assessor',
        'MaskingType-Participant',
        'No Intervention Arm Number',
        'Other Arm Number',
        'Other intervention Number',
        'Placebo Comparator Arm Number',
        'Procedure intervention Number',
        'Radiation intervention Number',
        'Sham Comparator Arm Number',
        'brief_summary/textblock',
        'brief_title',
        'condition',
        'condition_browse/mesh_term',
        'eligibility/criteria/textblock',
        'eligibility/gender',
        'eligibility/healthy_volunteers',
        'eligibility/maximum_age',
        'eligibility/minimum_age',
        'enrollment',
        'has_expanded_access',
        'icdcode',
        'intervention/description',
        'intervention/intervention_name',
        'intervention_browse/mesh_term',
        'ipd_info_type-Analytic Code',
        'ipd_info_type-Clinical Study Report (CSR)',
        'ipd_info_type-Informed Consent Form (ICF)',
        'ipd_info_type-Statistical Analysis Plan (SAP)',
        'ipd_info_type-Study Protocol',
        'keyword',
        'location/facility/address/city',
        'number_of_arms',
        'oversight_info/has_dmc',
        'oversight_info/is_fda_regulated_device',
        'oversight_info/is_fda_regulated_drug',
        'patient_data/sharing_ipd',
        'phase',
        'responsible_party/responsible_party_type',
        'smiless',
        'sponsors/lead_sponsor/agency_class',
        'study_design_info/allocation',
        'study_design_info/intervention_model',
        'study_design_info/masking_num',
        'study_design_info/primary_purpose',
        'study_type'
    ]

    t1 = time()
    valid_count = 0
    skip_reasons = defaultdict(int)

    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for xml_file in tqdm(xml_files):
            try:
                tree = ET.parse(xml_file)
                root = tree.getroot()
                record = extract_features_from_xml(root, disease2icd, drug2smiles)
                if record is None:
                    skip_reasons['filtered'] += 1
                    continue
                # Ensure all fields exist (in case of missing XML tags)
                row = {k: record.get(k, '') for k in fieldnames}
                writer.writerow(row)
                valid_count += 1
            except Exception as e:
                skip_reasons['parse_error'] += 1
                continue

    t2 = time()
    print(f"\n✅ Finished in {int((t2 - t1) / 60)} minutes. Valid samples: {valid_count}")
    for reason, cnt in skip_reasons.items():
        print(f"  Skipped ({reason}): {cnt}")

if __name__ == '__main__':
    process_all()