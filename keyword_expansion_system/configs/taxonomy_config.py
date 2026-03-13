"""
건설 도메인 문서 분류 체계 및 키워드 사전
=========================================

국가 건설 표준에 기반한 실제 분류 코드:
- KDS (Korea Design Standard) / KCS (Korea Construction Specification) 코드 체계
- CALS 건설정보분류체계: 시설물(F), 공간(S), 부위(E), 공종(W), 자원(R)
- OmniClass / UniFormat / MasterFormat (국제 표준 연계)
- SMCS (전문시방서 코드 체계) 연계

ML 학습 없이 키워드 + 정규식 + 가중치 기반으로만 동작합니다.
"""

import re

# =====================================================
# 1. 분류 체계 (Taxonomy)
#    KCS/KDS 대분류 코드 기반 + 문서 유형별 세분화
# =====================================================

TAXONOMY = {
    # ── KCS/KDS 공통편 연계 ──
    "DESIGN": {
        "name": "설계 문서",
        "kcs_code_range": "KDS 10~47",
        "subcategories": {
            "ARCH_DWG":      {"name": "건축설계도면",     "kds": "KDS 41 00 00", "discipline": "건축"},
            "STRUCT_DWG":    {"name": "구조설계도면",     "kds": "KDS 14 00 00", "discipline": "구조"},
            "MEP_DWG":       {"name": "기계/전기/소방 도면", "kds": "KDS 31 00 00", "discipline": "설비"},
            "CIVIL_DWG":     {"name": "토목설계도면",     "kds": "KDS 21 00 00", "discipline": "토목"},
            "DESIGN_DESC":   {"name": "설계설명서",       "kds": None,           "discipline": "공통"},
            "STRUCT_CALC":   {"name": "구조계산서",       "kds": "KDS 14 20 00", "discipline": "구조"},
            "DESIGN_CHANGE": {"name": "설계변경서",       "kds": None,           "discipline": "공통"},
        }
    },
    "SPEC": {
        "name": "시방/사양 문서",
        "kcs_code_range": "KCS 10~61",
        "subcategories": {
            "GENERAL_SPEC":     {"name": "표준시방서",   "kcs": "KCS XX 00 00",     "smcs": "SMCS"},
            "SPECIAL_SPEC":     {"name": "특별시방서",   "kcs": None,                "smcs": None},
            "TECH_SPEC":        {"name": "기술사양서",   "kcs": None,                "smcs": None},
            "MATERIAL_APPROVAL": {"name": "자재승인서",  "kcs": None,                "smcs": None},
        }
    },
    "CONTRACT": {
        "name": "계약/행정 문서",
        "subcategories": {
            "MAIN_CONTRACT":  {"name": "도급계약서"},
            "SUB_CONTRACT":   {"name": "하도급계약서"},
            "CHANGE_ORDER":   {"name": "설계변경 합의서"},
            "PAYMENT_CERT":   {"name": "기성검사조서"},
            "PERMIT":         {"name": "인허가 서류"},
            "CORRESPONDENCE": {"name": "공문/협조전"},
        }
    },
    "PM": {
        "name": "공정/관리 문서",
        "subcategories": {
            "SCHEDULE":          {"name": "공정표"},
            "CONSTRUCTION_PLAN": {"name": "시공계획서"},
            "MEETING_MINUTES":   {"name": "공정회의록"},
            "PROGRESS_REPORT":   {"name": "일일/주간/월간 보고서"},
            "VE_REPORT":         {"name": "VE 보고서"},
        }
    },
    "QUALITY": {
        "name": "품질/검사 문서",
        "subcategories": {
            "QC_PLAN":       {"name": "품질관리계획서"},
            "INSPECTION":    {"name": "검사/검측 보고서"},
            "TEST_REPORT":   {"name": "시험성적서"},
            "NCR":           {"name": "부적합보고서"},
            "QUALITY_AUDIT": {"name": "품질감사 보고서"},
        }
    },
    "SAFETY": {
        "name": "안전/환경 문서",
        "subcategories": {
            "SAFETY_PLAN":    {"name": "안전관리계획서"},
            "RISK_ASSESS":    {"name": "위험성평가서"},
            "SAFETY_TRAINING": {"name": "안전교육일지"},
            "INCIDENT":       {"name": "재해보고서"},
            "ENV_IMPACT":     {"name": "환경영향평가서"},
            "MSDS":           {"name": "물질안전보건자료"},
        }
    },
    "MATERIAL_COST": {
        "name": "자재/원가 문서",
        "subcategories": {
            "MATERIAL_INSP":   {"name": "자재반입검사서"},
            "BOQ":             {"name": "내역서/산출내역서"},
            "EXEC_BUDGET":     {"name": "실행예산서"},
            "SETTLEMENT":      {"name": "정산내역서"},
            "MATERIAL_LEDGER": {"name": "자재수불대장"},
        }
    },
    "COMPLETION": {
        "name": "준공/유지보수 문서",
        "subcategories": {
            "ASBUILT_DWG":     {"name": "준공도면"},
            "COMPLETION_RPT":  {"name": "준공보고서"},
            "DEFECT_LIABILITY": {"name": "하자보수이행서"},
            "OM_MANUAL":       {"name": "유지보수매뉴얼"},
            "ENERGY_CERT":     {"name": "에너지성능평가서"},
        }
    },
}


# =====================================================
# 2. KCS/KDS 대분류 코드 (국가건설기준센터 기준)
#    코드 → 분야 매핑 (정규식 기반 시방서/설계기준 탐지용)
# =====================================================

KCS_KDS_CODE_MAP = {
    # ── 공통편 ──
    "10": "공통",
    "11": "지반",
    "14": "콘크리트",
    "17": "내진",
    # ── 시설물편 ──
    "21": "도로/가설",
    "24": "교량",
    "27": "터널",
    "29": "공동구/지하구조",
    "31": "설비/수자원",
    "34": "조경",
    "37": "항만/해양",
    # ── 사업편 ──
    "41": "건축",
    "42": "소규모건축",
    "44": "도로사업",
    "47": "철도",
    "51": "하천",
    "54": "댐",
    "57": "상수도",
    "61": "하수도",
}

# SMCS 전문시방서 코드 대분류
SMCS_CODE_MAP = {
    "10": "공통공사",
    "11": "지반공사",
    "14": "구조재료공사",
    "17": "내진공사",
    "21": "가설공사",
    "24": "교량공사",
    "27": "터널공사",
    "31": "설비공사",
    "34": "조경공사",
    "41": "건축공사",
    "44": "도로공사",
    "51": "하천공사",
    "57": "상수도공사",
    "61": "하수도공사",
}


# =====================================================
# 3. 건설 전문 정규식 패턴
#    파일명/텍스트에서 구조화된 정보를 즉시 추출
# =====================================================

REGEX_PATTERNS = {
    # KDS/KCS 코드 탐지: "KDS 14 20 00", "KCS 41 10 05" 등
    "kds_code": re.compile(r'KDS\s*(\d{2})\s*(\d{2})\s*(\d{2})', re.IGNORECASE),
    "kcs_code": re.compile(r'KCS\s*(\d{2})\s*(\d{2})\s*(\d{2})', re.IGNORECASE),

    # KS 규격: "KS F 2405", "KS B 0802" 등
    "ks_standard": re.compile(r'KS\s*[A-Z]\s*\d{4}', re.IGNORECASE),

    # 콘크리트 배합표기: "27-24-15", "fck=27MPa" 등
    "concrete_mix": re.compile(r'\d{2}-\d{2}-\d{2}'),
    "concrete_strength": re.compile(r'(?:fck|설계기준강도)\s*[=:]\s*(\d+)\s*MPa', re.IGNORECASE),

    # 철근 규격: "HD25", "HD16@200", "SD400"
    "rebar_spec": re.compile(r'(?:HD|SD)\s*\d{2,3}(?:@\d{2,3})?'),

    # 도면번호 패턴: "A-101", "S-201", "M-301", "E-401", "P-501"
    "dwg_number_arch":   re.compile(r'A[-_]\d{3}', re.IGNORECASE),
    "dwg_number_struct": re.compile(r'S[-_]\d{3}', re.IGNORECASE),
    "dwg_number_mech":   re.compile(r'M[-_]\d{3}', re.IGNORECASE),
    "dwg_number_elec":   re.compile(r'E[-_]\d{3}', re.IGNORECASE),
    "dwg_number_plumb":  re.compile(r'P[-_]\d{3}', re.IGNORECASE),
    "dwg_number_fire":   re.compile(r'F[-_]\d{3}', re.IGNORECASE),

    # 금액 패턴: "1,250억원", "85억원", "3,200천원"
    "amount_won": re.compile(r'[\d,]+\s*(?:억원|천원|백만원|만원|원)'),

    # 날짜 패턴: "2026.03.12", "2026년 3월 12일"
    "date_dot":    re.compile(r'\d{4}\.\d{1,2}\.\d{1,2}'),
    "date_korean": re.compile(r'\d{4}년\s*\d{1,2}월(?:\s*\d{1,2}일)?'),

    # 층/위치: "지하2층", "지상3층", "B2F", "3F", "옥상"
    "floor_level": re.compile(r'(?:지하|지상|B|)\s*\d{1,3}\s*(?:층|F)|옥상|RF|PH'),

    # 강도/시험값: "30.5MPa", "155mm", "4.2%"
    "measurement_mpa": re.compile(r'\d+\.?\d*\s*MPa'),
    "measurement_mm":  re.compile(r'\d+\.?\d*\s*mm'),
    "measurement_pct": re.compile(r'\d+\.?\d*\s*%'),

    # 기성/공정률: "기성율 34%", "출래율 6.8%"
    "progress_rate": re.compile(r'(?:기성율|출래율|공정률|진도율)\s*[:\s]*\d+\.?\d*\s*%'),

    # 설계변경: "설변-001", "DCO-001"
    "design_change_no": re.compile(r'(?:설변|DCO|DC|VE)[-_]?\d{3,}', re.IGNORECASE),

    # NCR 번호
    "ncr_number": re.compile(r'NCR[-_]?\d{3,}', re.IGNORECASE),

    # 문서번호 일반: "DOC-2026-001"
    "doc_number": re.compile(r'[A-Z]{2,5}[-_]\d{4}[-_]\d{3,}'),
}


# =====================================================
# 4. 키워드 사전 (국가건설기준 + 실무 키워드 통합)
#    학습(ML) 없이 이 사전만으로 분류합니다
# =====================================================

INITIAL_KEYWORD_DICTIONARY = {
    # ───────────────────────────────────────────────
    # 설계 문서
    # ───────────────────────────────────────────────
    "DESIGN.ARCH_DWG": {
        "primary": [
            "평면도", "입면도", "단면도", "건축도면", "배치도", "상세도",
            "천장도", "창호도", "지붕평면도", "옥탑층평면도",
            "건축설계도", "실내재도", "마감도", "전개도",
        ],
        "secondary": [
            "층고", "개구부", "마감표", "실명표", "면적표", "동선", "코어",
            "피난계단", "커튼월", "외벽마감", "방화구획", "피난동선",
            "주차구획", "복도", "엘리베이터", "에스컬레이터",
            "화장실", "로비", "계단실", "대피공간",
            # KDS 41 건축 관련
            "건축물", "내화구조", "방화벽", "내장재", "외장재",
        ],
        "negative": ["구조계산", "배근", "배관", "덕트", "소방감지기", "분전반", "MCC"],
        "filename_patterns": [
            "*평면도*", "*입면도*", "*단면도*", "*A-*", "*건축*도면*",
            "*ARCH*", "*천장도*", "*창호도*", "*마감도*",
        ],
        "regex_boosters": ["dwg_number_arch"],  # A-101 등 탐지 시 가산점
    },

    "DESIGN.STRUCT_DWG": {
        "primary": [
            "구조도면", "배근도", "철근상세", "기초도면", "골조도",
            "구조평면도", "기초평면도", "지중보배근도", "옹벽도",
            "철골상세도", "구조단면도", "슬래브배근도",
        ],
        "secondary": [
            "철근", "콘크리트", "슬래브", "기둥", "벽체", "보", "기초",
            "파일", "앵커", "전단벽", "내력벽", "매트기초", "독립기초",
            "줄기초", "케이슨", "어스앵커", "흙막이",
            # KCS 14 20 콘크리트 관련
            "배근간격", "피복두께", "정착길이", "이음길이", "겹침이음",
            "스터럽", "타이", "띠철근", "나선철근",
            # KDS 14 구조 관련
            "설계하중", "축력", "전단력", "휨모멘트",
            # 철근/콘크리트 규격
            "HD10", "HD13", "HD16", "HD19", "HD22", "HD25", "HD29", "HD32",
            "SD400", "SD500", "SD600",
        ],
        "negative": ["건축마감", "인테리어", "조경", "커튼월", "타일"],
        "filename_patterns": [
            "*구조*", "*S-*", "*배근*", "*STRUCT*", "*기초*도면*",
            "*골조*", "*철골*", "*옹벽*",
        ],
        "regex_boosters": ["dwg_number_struct", "rebar_spec", "concrete_mix"],
    },

    "DESIGN.MEP_DWG": {
        "primary": [
            "기계도면", "전기도면", "소방도면", "설비도면", "배관도",
            "덕트도", "배선도", "수배전도", "동력배관도",
            "급배수도", "공조배관도", "소방배관도", "자동제어도",
        ],
        "secondary": [
            "공조", "환기", "급배수", "수전", "분전반", "감지기",
            "스프링클러", "배선", "케이블트레이", "전력간선",
            "조명", "비상발전기", "UPS", "MCC", "ATS",
            "냉난방", "열원", "보일러", "냉동기", "AHU", "FCU",
            "방화댐퍼", "배기팬", "급기팬", "소화전", "제연설비",
            # KDS 31 설비 관련
            "전기설비", "기계설비", "소방설비", "통신설비",
        ],
        "negative": ["구조계산", "건축마감", "배근", "철근"],
        "filename_patterns": [
            "*기계*", "*전기*", "*소방*", "*설비*",
            "*M-*", "*E-*", "*P-*", "*F-*",
            "*배관*", "*덕트*", "*배선*",
        ],
        "regex_boosters": ["dwg_number_mech", "dwg_number_elec", "dwg_number_plumb", "dwg_number_fire"],
    },

    "DESIGN.CIVIL_DWG": {
        "primary": [
            "토목도면", "토공도", "종단면도", "횡단면도", "선형도",
            "우수배수도", "오수배수도", "포장평면도", "절토도",
            "성토도", "법면도", "교량일반도",
        ],
        "secondary": [
            "절토", "성토", "법면", "옹벽", "측구", "집수정", "맨홀",
            "가드레일", "중앙분리대", "노면표시", "포장두께",
            "지반개량", "연약지반", "사석", "지오그리드",
            # KDS 21 도로/가설 관련
            "CBR", "지반조사", "지내력", "지반반력계수",
        ],
        "negative": ["건축물", "인테리어", "실내"],
        "filename_patterns": [
            "*토목*", "*토공*", "*종단*", "*횡단*", "*CIVIL*",
            "*C-*", "*포장*도면*", "*배수*도면*",
        ],
        "regex_boosters": [],
    },

    "DESIGN.STRUCT_CALC": {
        "primary": [
            "구조계산서", "구조해석", "구조검토", "구조안전성",
            "내진해석", "내풍해석", "MIDAS", "ETABS", "SAP2000",
        ],
        "secondary": [
            "설계하중", "고정하중", "활하중", "풍하중", "지진하중", "적설하중",
            "하중조합", "모멘트", "전단력", "축력", "변위",
            "응력", "처짐", "균열폭", "내진등급", "내진성능",
            # KDS 17 내진 관련
            "응답스펙트럼", "가속도계수", "지반계수", "반응수정계수",
        ],
        "negative": ["배근도", "상세도", "시방서", "회의록"],
        "filename_patterns": [
            "*구조계산*", "*구조검토*", "*구조해석*", "*CALC*",
            "*내진*해석*", "*내진*검토*",
        ],
        "regex_boosters": ["concrete_strength"],
    },

    "DESIGN.DESIGN_CHANGE": {
        "primary": [
            "설계변경", "설변", "변경도면", "변경설계",
            "VE변경", "설계변경서", "설계변경조서",
        ],
        "secondary": [
            "변경사유", "변경전", "변경후", "변경금액",
            "설계변경요청", "변경승인", "변경내역",
            "설계변경대비표", "설계변경도면목록",
        ],
        "negative": [],
        "filename_patterns": [
            "*설계변경*", "*설변*", "*DCO*", "*변경*도면*",
            "*DESIGN*CHANGE*", "*DC-*",
        ],
        "regex_boosters": ["design_change_no"],
    },

    # ───────────────────────────────────────────────
    # 시방/사양 문서 (KCS 체계 직접 연계)
    # ───────────────────────────────────────────────
    "SPEC.GENERAL_SPEC": {
        "primary": [
            "표준시방서", "일반시방서", "시방기준",
            # KCS 대분류별 시방서명 직접 포함
            "콘크리트공사 표준시방서", "철근공사", "철골공사",
            "토공사", "기초공사", "방수공사", "미장공사",
            "도장공사", "타일공사", "석공사", "목공사",
            "지붕공사", "창호공사", "유리공사", "금속공사",
        ],
        "secondary": [
            "시공기준", "품질기준", "허용오차", "재료규격",
            "시공방법", "적용범위", "일반사항", "재료",
            "시공", "시험", "검사", "안전", "환경",
            # KCS 코드 연계 용어
            "양생기간", "슬럼프기준", "피복두께기준",
            "다짐도", "배합설계", "타설기준",
        ],
        "negative": ["계약금액", "기성금", "도급", "하도급"],
        "filename_patterns": [
            "*시방서*", "*SPEC*", "*시방*", "*KCS*",
            "*표준시방*", "*시공기준*",
        ],
        "regex_boosters": ["kcs_code"],
    },

    "SPEC.SPECIAL_SPEC": {
        "primary": [
            "특별시방서", "특기시방서", "현장시방서",
            "전문시방서", "공사시방서",
        ],
        "secondary": [
            "특별조건", "현장조건", "추가사항", "보충사항",
            "해당공사", "특수조건", "현장여건",
        ],
        "negative": [],
        "filename_patterns": ["*특별시방*", "*특기시방*", "*전문시방*", "*SMCS*"],
        "regex_boosters": [],
    },

    "SPEC.MATERIAL_APPROVAL": {
        "primary": [
            "자재승인", "자재승인서", "자재승인요청",
            "자재선정", "자재사양서", "MAS",
        ],
        "secondary": [
            "제조사", "품명", "모델", "원산지", "인증서",
            "시험성적", "카탈로그", "샘플", "견본",
            "KS인증", "방염인증", "친환경인증",
        ],
        "negative": [],
        "filename_patterns": [
            "*자재승인*", "*자재*선정*", "*MAS*", "*MATERIAL*APPROVAL*",
        ],
        "regex_boosters": ["ks_standard"],
    },

    # ───────────────────────────────────────────────
    # 계약/행정 문서
    # ───────────────────────────────────────────────
    "CONTRACT.MAIN_CONTRACT": {
        "primary": [
            "도급계약", "공사계약", "계약서", "수급인", "도급인",
            "공사도급계약서", "공사계약서",
        ],
        "secondary": [
            "계약금액", "공사기간", "지체상금", "하자보수",
            "계약조건", "공사범위", "계약보증금", "선급금",
            "일반조건", "특수조건",
            # 건설산업기본법 관련
            "건설산업기본법", "원도급", "발주자", "시공자",
        ],
        "negative": ["하도급계약", "하수급인"],
        "filename_patterns": ["*계약서*", "*CONTRACT*", "*도급*"],
        "regex_boosters": ["amount_won"],
    },

    "CONTRACT.SUB_CONTRACT": {
        "primary": [
            "하도급계약", "하수급인", "하도급", "전문공사",
            "하도급계약서",
        ],
        "secondary": [
            "원수급인", "하도급대금", "하도급비율",
            "하도급관리", "공정거래", "하도급법",
        ],
        "negative": ["원도급", "발주자"],
        "filename_patterns": ["*하도급*", "*SUB*CONTRACT*"],
        "regex_boosters": ["amount_won"],
    },

    "CONTRACT.PAYMENT_CERT": {
        "primary": [
            "기성검사", "기성조서", "기성금", "기성청구",
            "중간정산", "기성검사조서", "기성고",
        ],
        "secondary": [
            "기성율", "출래율", "기성내역", "기성금액",
            "누적기성", "금차기성", "전차기성",
            "기성기간", "검사일", "기성고조서",
        ],
        "negative": [],
        "filename_patterns": ["*기성*", "*PAYMENT*", "*기성검사*", "*기성조서*"],
        "regex_boosters": ["progress_rate", "amount_won"],
    },

    "CONTRACT.PERMIT": {
        "primary": [
            "인허가", "건축허가", "사용승인", "착공신고",
            "허가서", "건축신고", "사용검사",
        ],
        "secondary": [
            "심의", "신고", "승인", "허가조건", "이행각서",
            "건축위원회", "교통영향평가", "환경영향평가",
            "사전재해영향성검토", "경관심의",
            # 건축법 관련
            "건축법", "건축조례", "허가관청",
        ],
        "negative": [],
        "filename_patterns": [
            "*인허가*", "*허가*", "*착공*신고*", "*사용승인*",
            "*PERMIT*", "*LICENSE*",
        ],
        "regex_boosters": [],
    },

    "CONTRACT.CORRESPONDENCE": {
        "primary": [
            "공문", "협조전", "통보", "요청", "회신",
            "시정지시", "지시서", "통지서",
        ],
        "secondary": [
            "발신", "수신", "참조", "제목", "관련근거",
            "시행일", "문서번호", "발주처", "감리단",
        ],
        "negative": [],
        "filename_patterns": ["*공문*", "*협조전*", "*통보*", "*지시*"],
        "regex_boosters": ["doc_number"],
    },

    # ───────────────────────────────────────────────
    # 공정/관리 문서
    # ───────────────────────────────────────────────
    "PM.SCHEDULE": {
        "primary": [
            "공정표", "공정계획", "마일스톤", "바차트",
            "네트워크공정", "공정관리", "마스터공정표",
        ],
        "secondary": [
            "선행작업", "후행작업", "크리티컬패스", "공기",
            "착공일", "준공일", "공기지연", "만회대책",
            "CPM", "PERT", "Primavera", "MS-Project",
        ],
        "negative": [],
        "filename_patterns": ["*공정표*", "*SCHEDULE*", "*공정*계획*", "*MASTER*"],
        "regex_boosters": ["date_dot", "date_korean"],
    },

    "PM.CONSTRUCTION_PLAN": {
        "primary": [
            "시공계획서", "시공계획", "시공상세도",
            "가시설계획", "양중계획",
        ],
        "secondary": [
            "시공순서", "시공방법", "장비투입", "인력투입",
            "가설계획", "타워크레인", "콘크리트펌프카",
            "동바리", "비계", "거푸집",
        ],
        "negative": [],
        "filename_patterns": ["*시공계획*", "*시공*상세*", "*가시설*"],
        "regex_boosters": [],
    },

    "PM.MEETING_MINUTES": {
        "primary": [
            "회의록", "회의결과", "공정회의", "현장회의",
            "착공회의", "준공회의", "정례회의",
        ],
        "secondary": [
            "참석자", "안건", "결정사항", "후속조치", "협의사항",
            "지시사항", "건의사항", "확인사항",
        ],
        "negative": [],
        "filename_patterns": ["*회의록*", "*MEETING*", "*MINUTES*"],
        "regex_boosters": ["date_korean", "date_dot"],
    },

    "PM.PROGRESS_REPORT": {
        "primary": [
            "일보", "주보", "월보", "일일보고", "주간보고", "월간보고",
            "공사진행보고", "현황보고",
        ],
        "secondary": [
            "금일실적", "금주실적", "금월실적",
            "익일계획", "익주계획", "투입장비", "투입인원",
            "날씨", "기온", "작업현황",
        ],
        "negative": [],
        "filename_patterns": [
            "*일보*", "*주보*", "*월보*", "*일일보고*",
            "*주간보고*", "*월간보고*", "*DAILY*", "*WEEKLY*", "*MONTHLY*",
        ],
        "regex_boosters": ["date_dot"],
    },

    "PM.VE_REPORT": {
        "primary": [
            "VE보고서", "가치공학", "Value Engineering",
            "VE제안", "VE검토", "VE분석",
        ],
        "secondary": [
            "기능분석", "대안평가", "LCC분석", "비용절감",
            "원가절감", "성능개선", "아이디어",
        ],
        "negative": [],
        "filename_patterns": ["*VE*", "*가치공학*", "*VALUE*ENG*"],
        "regex_boosters": [],
    },

    # ───────────────────────────────────────────────
    # 품질/검사 문서
    # ───────────────────────────────────────────────
    "QUALITY.QC_PLAN": {
        "primary": [
            "품질관리계획서", "품질계획서", "QC계획",
            "품질경영계획", "품질보증계획",
        ],
        "secondary": [
            "품질조직", "검사계획", "시험계획", "품질목표",
            "관리항목", "검사주기", "합격기준",
            "ISO9001", "품질매뉴얼", "품질시스템",
        ],
        "negative": [],
        "filename_patterns": ["*품질*계획*", "*QC*PLAN*", "*품질관리*"],
        "regex_boosters": [],
    },

    "QUALITY.INSPECTION": {
        "primary": [
            "검사보고서", "검측보고서", "품질검사", "현장검사",
            "중간검사", "자체검사", "감리검사",
        ],
        "secondary": [
            "합격", "불합격", "검사항목", "판정", "검측",
            "조건부합격", "재검사", "검사일",
            "검사자", "입회자", "확인자",
        ],
        "negative": [],
        "filename_patterns": ["*검사*", "*검측*", "*INSPECTION*", "*검사보고*"],
        "regex_boosters": ["measurement_mm", "measurement_pct"],
    },

    "QUALITY.TEST_REPORT": {
        "primary": [
            "시험성적서", "시험보고서", "재료시험", "강도시험",
            "시험결과", "시험성적",
        ],
        "secondary": [
            # 콘크리트 시험 (KCS 14 20 관련)
            "압축강도", "인장강도", "슬럼프", "공기량", "배합", "양생",
            "공시체", "재령", "표준양생", "현장양생",
            # 철근 시험
            "항복강도", "연신율", "휨시험",
            # 토질 시험 (KCS 11 관련)
            "다짐시험", "CBR", "투수시험", "입도분석", "액소성한계",
            # KS 규격
            "KS F 2405", "KS F 2402", "KS B 0802", "KS L 5201",
        ],
        "negative": [],
        "filename_patterns": ["*시험성적*", "*TEST*", "*시험*보고*", "*시험*결과*"],
        "regex_boosters": ["ks_standard", "concrete_strength", "measurement_mpa"],
    },

    "QUALITY.NCR": {
        "primary": [
            "부적합보고", "NCR", "시정조치", "부적합사항",
            "부적합보고서", "CAR", "CAPA",
        ],
        "secondary": [
            "시정", "예방조치", "원인분석", "재발방지",
            "부적합등급", "경미", "중대", "심각",
            "시정기한", "시정완료", "검증",
        ],
        "negative": [],
        "filename_patterns": ["*NCR*", "*부적합*", "*시정*", "*CAR*", "*CAPA*"],
        "regex_boosters": ["ncr_number"],
    },

    # ───────────────────────────────────────────────
    # 안전/환경 문서
    # ───────────────────────────────────────────────
    "SAFETY.SAFETY_PLAN": {
        "primary": [
            "안전관리계획", "안전보건", "유해위험방지계획",
            "안전관리계획서", "안전보건관리계획",
        ],
        "secondary": [
            "안전교육", "보호구", "위험작업", "안전점검", "안전수칙",
            "안전관리비", "안전관리자", "관리감독자",
            # 산업안전보건법 관련
            "산업안전보건법", "안전보건관리규정", "안전보건교육",
            "작업중지", "안전보건총괄책임자",
        ],
        "negative": [],
        "filename_patterns": ["*안전*계획*", "*SAFETY*PLAN*", "*유해위험방지*"],
        "regex_boosters": [],
    },

    "SAFETY.RISK_ASSESS": {
        "primary": [
            "위험성평가", "위험요인", "위험도", "리스크평가",
            "위험성평가서", "작업위험성평가",
        ],
        "secondary": [
            "빈도", "강도", "위험등급", "감소대책", "잔류위험",
            "허용가능위험", "허용불가위험",
            "4M기법", "체크리스트기법", "JSA",
        ],
        "negative": [],
        "filename_patterns": ["*위험성*평가*", "*RISK*", "*JSA*"],
        "regex_boosters": [],
    },

    "SAFETY.SAFETY_TRAINING": {
        "primary": [
            "안전교육일지", "안전교육", "교육일지",
            "특별안전교육", "정기안전교육", "TBM",
        ],
        "secondary": [
            "교육내용", "교육일시", "교육인원", "교육자",
            "피교육자", "서명", "출석부",
        ],
        "negative": [],
        "filename_patterns": ["*안전교육*", "*교육일지*", "*TBM*"],
        "regex_boosters": [],
    },

    "SAFETY.INCIDENT": {
        "primary": [
            "재해보고", "사고보고", "재해발생", "산업재해",
            "재해보고서", "사고보고서", "중대재해",
        ],
        "secondary": [
            "사고경위", "피해현황", "원인분석", "재발방지",
            "사망", "부상", "추락", "감전", "낙하",
            "끼임", "전도", "붕괴", "질식",
            # 중대재해처벌법 관련
            "중대재해처벌법", "산재처리", "고용노동부",
        ],
        "negative": [],
        "filename_patterns": ["*재해*", "*사고*보고*", "*INCIDENT*", "*ACCIDENT*"],
        "regex_boosters": [],
    },

    "SAFETY.ENV_IMPACT": {
        "primary": [
            "환경영향평가", "환경관리", "환경보전",
            "환경영향평가서", "소규모환경영향평가",
        ],
        "secondary": [
            "대기질", "소음진동", "수질", "토양", "폐기물",
            "미세먼지", "비산먼지", "세륜세차", "방음벽",
            "환경관리비", "환경측정",
        ],
        "negative": [],
        "filename_patterns": ["*환경*영향*", "*환경*평가*", "*ENV*"],
        "regex_boosters": [],
    },

    # ───────────────────────────────────────────────
    # 자재/원가 문서
    # ───────────────────────────────────────────────
    "MATERIAL_COST.MATERIAL_INSP": {
        "primary": [
            "자재반입검사", "자재검수", "반입검사",
            "자재반입검사서", "입고검사",
        ],
        "secondary": [
            "자재명", "규격", "수량", "제조사", "납품업체",
            "합격", "불합격", "반품", "시험성적서첨부",
        ],
        "negative": [],
        "filename_patterns": ["*자재*반입*", "*자재*검수*", "*입고*검사*"],
        "regex_boosters": [],
    },

    "MATERIAL_COST.BOQ": {
        "primary": [
            "내역서", "산출내역서", "물량산출", "수량산출",
            "견적서", "물량산출서",
        ],
        "secondary": [
            "단가", "금액", "규격", "단위", "물량", "공종별",
            "재료비", "노무비", "경비", "합계",
            "m2", "m3", "kg", "톤", "EA",
        ],
        "negative": [],
        "filename_patterns": ["*내역서*", "*BOQ*", "*산출*", "*물량*", "*견적*"],
        "regex_boosters": ["amount_won"],
    },

    "MATERIAL_COST.EXEC_BUDGET": {
        "primary": [
            "실행예산", "실행내역", "예산서", "원가계획",
            "실행예산서",
        ],
        "secondary": [
            "재료비", "노무비", "경비", "이윤", "일반관리비",
            "도급내역", "실행단가", "실행금액",
            "실행율", "예정원가", "실제원가",
        ],
        "negative": [],
        "filename_patterns": ["*실행예산*", "*예산*", "*BUDGET*", "*원가*"],
        "regex_boosters": ["amount_won"],
    },

    # ───────────────────────────────────────────────
    # 준공/유지보수 문서
    # ───────────────────────────────────────────────
    "COMPLETION.ASBUILT_DWG": {
        "primary": [
            "준공도면", "AS-BUILT", "준공도", "최종도면",
            "ASBUILT", "As Built",
        ],
        "secondary": [
            "준공", "시공완료", "실측", "현황도",
            "설변반영", "설계변경반영", "최종",
        ],
        "negative": [],
        "filename_patterns": ["*준공*도면*", "*AS-BUILT*", "*ASBUILT*", "*As*Built*"],
        "regex_boosters": [],
    },

    "COMPLETION.COMPLETION_RPT": {
        "primary": [
            "준공보고서", "준공검사", "완공보고", "준공신고",
        ],
        "secondary": [
            "준공일", "준공검사원", "인수인계", "사용승인",
            "준공사진", "준공정산",
        ],
        "negative": [],
        "filename_patterns": ["*준공*보고*", "*준공*검사*", "*완공*"],
        "regex_boosters": [],
    },

    "COMPLETION.OM_MANUAL": {
        "primary": [
            "유지보수매뉴얼", "유지관리", "O&M", "운영매뉴얼",
            "유지보수지침", "유지관리매뉴얼",
        ],
        "secondary": [
            "점검주기", "교체주기", "관리방법", "비상연락",
            "보증기간", "소모품", "제조사연락처",
        ],
        "negative": [],
        "filename_patterns": ["*유지*보수*", "*O&M*", "*매뉴얼*", "*유지*관리*"],
        "regex_boosters": [],
    },
}


# =====================================================
# 5. 키워드 가중치 설정
# =====================================================

DEFAULT_WEIGHTS = {
    "primary": 3.0,
    "secondary": 1.5,
    "negative": -2.0,
    "filename": 2.5,
    "regex_booster": 2.0,        # 정규식 패턴 매칭 보너스
    "kcs_code_match": 4.0,       # KCS/KDS 코드 직접 매칭 (최고 가산점)
    "auto_expanded": 1.0,        # TF-IDF/PMI 자동 확장 키워드
    "expert_approved": 1.8,      # 전문가 승인 확장 키워드
}


# =====================================================
# 6. 자동 확장 설정
# =====================================================

EXPANSION_CONFIG = {
    "min_tfidf_score": 0.15,
    "min_pmi_score": 2.0,
    "min_doc_frequency": 5,
    "max_doc_frequency_ratio": 0.3,
    "min_category_specificity": 0.6,
    "confidence_threshold_auto": 0.8,
    "confidence_threshold_review": 0.5,
    "max_candidates_per_cycle": 50,
    "expansion_cycle_days": 7,
}


# =====================================================
# 7. 건설 전문 동의어 사전 (검색 확장용)
# =====================================================

CONSTRUCTION_SYNONYMS = {
    # 공식 용어 → 현장 용어 / 약어 / 영문
    "배근도": ["철근배치도", "배근상세도", "REBAR DETAIL"],
    "시방서": ["SPEC", "사양서", "시방기준서"],
    "기성금": ["기성", "중간기성", "중도금"],
    "설계변경": ["설변", "DC", "DCO", "DESIGN CHANGE"],
    "준공도면": ["AS-BUILT", "ASBUILT", "As Built Drawing"],
    "VE": ["가치공학", "Value Engineering"],
    "NCR": ["부적합보고서", "시정조치요구서", "CAR"],
    "거푸집": ["형틀", "FORMWORK", "폼"],
    "레미콘": ["예비혼합콘크리트", "READY-MIXED CONCRETE", "레디믹스"],
    "양생": ["CURING", "콘크리트양생"],
    "슬럼프": ["SLUMP", "반죽질기"],
    "비계": ["SCAFFOLD", "스캐폴드", "강관비계", "시스템비계"],
    "동바리": ["SHORE", "서포트", "동바리지지"],
    "타워크레인": ["T/C", "TC", "TOWER CRANE"],
    "콘크리트펌프카": ["CPK", "PUMP CAR", "압송"],
    "TBM": ["작업전안전미팅", "Tool Box Meeting"],
    "MSDS": ["물질안전보건자료", "SDS"],
}
