# -*- coding: utf-8 -*-
"""
Domain knowledge constants for the first version of the rice QA system.
"""

MODULES = {
    "basic_qa": "水稻基础知识查询",
    "pest_identification": "病虫害识别",
    "medication_guidance": "用药指导",
}

INTENT_KEYWORDS = {
    "basic_qa": [
        "是什么", "基础", "知识", "品种", "栽培", "播种", "移栽",
        "生育期", "产量", "肥水", "管理", "水稻"
    ],
    "pest_identification": [
        "病虫害", "识别", "诊断", "症状", "叶斑", "发黄", "枯萎",
        "卷叶", "虫害", "病害", "虫子", "稻飞虱", "稻瘟病"
    ],
    "medication_guidance": [
        "用药", "农药", "药剂", "剂量", "配比", "稀释", "喷施",
        "防治", "安全期", "间隔期", "指导", "药害"
    ],
}

KNOWN_DISEASES = [
    "稻瘟病", "纹枯病", "白叶枯病", "恶苗病", "条纹叶枯病",
]

KNOWN_PESTS = [
    "稻飞虱", "二化螟", "三化螟", "稻纵卷叶螟", "稻蓟马",
]

KNOWN_MEDICINES = [
    "三环唑", "井冈霉素", "噻虫嗪", "吡虫啉", "阿维菌素",
]

SYMPTOM_RULES = [
    {
        "keywords": ["叶片", "纺锤形", "病斑"],
        "target": "稻瘟病",
        "category": "disease",
        "reason": "纺锤形病斑是稻瘟病的典型特征。",
    },
    {
        "keywords": ["叶鞘", "云纹", "褐色", "倒伏"],
        "target": "纹枯病",
        "category": "disease",
        "reason": "叶鞘云纹状病斑且后期易倒伏，符合纹枯病表现。",
    },
    {
        "keywords": ["心叶", "枯死", "白穗", "钻蛀"],
        "target": "二化螟",
        "category": "pest",
        "reason": "心叶枯死和白穗常见于螟虫为害。",
    },
    {
        "keywords": ["卷叶", "虫粪", "白色幼虫"],
        "target": "稻纵卷叶螟",
        "category": "pest",
        "reason": "卷叶伴随虫粪和幼虫是卷叶螟典型症状。",
    },
    {
        "keywords": ["叶片", "发黄", "群集", "跳飞"],
        "target": "稻飞虱",
        "category": "pest",
        "reason": "群集吸汁导致发黄，且具跳飞行为，符合稻飞虱。",
    },
]

MEDICATION_GUIDANCE = {
    "稻瘟病": [
        {
            "name": "三环唑",
            "dosage": "按标签推荐浓度喷施，发病初期用药",
            "interval": "7-10天复喷1次",
            "note": "重点喷施叶片正反面，雨后注意补喷。",
        }
    ],
    "纹枯病": [
        {
            "name": "井冈霉素",
            "dosage": "在病斑初见时均匀喷雾",
            "interval": "7天左右复查，必要时补喷",
            "note": "先控氮再用药，避免田间郁蔽。",
        }
    ],
    "稻飞虱": [
        {
            "name": "噻虫嗪",
            "dosage": "按标签剂量施用，优先低龄若虫期",
            "interval": "5-7天复查虫口密度",
            "note": "避免长期单一药剂，注意抗性治理。",
        },
        {
            "name": "吡虫啉",
            "dosage": "按标签剂量喷雾",
            "interval": "与其他作用机制药剂轮换",
            "note": "严禁超量，遵守安全间隔期。",
        },
    ],
    "二化螟": [
        {
            "name": "阿维菌素",
            "dosage": "在卵孵高峰至低龄幼虫期用药",
            "interval": "根据虫情决定是否二次施药",
            "note": "结合灯诱和田间监测提高防治效率。",
        }
    ],
    "稻纵卷叶螟": [
        {
            "name": "阿维菌素",
            "dosage": "低龄幼虫期施药效果最佳",
            "interval": "7天左右复查",
            "note": "卷叶严重田块优先处理。",
        }
    ],
}

GENERAL_MEDICATION_SAFETY = [
    "严格按照农药标签和当地植保部门建议执行。",
    "避免在高温、大风、降雨前后施药。",
    "施药人员应做好个人防护，远离水源和养殖区。",
    "遵守安全间隔期，确保收获前用药合规。",
]
