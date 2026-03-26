"""Rule-based symptom entity extraction using keyword matching and regex patterns.

This module provides a fallback mechanism when LLM extraction is not available.
It uses a comprehensive symptom keyword dictionary combined with regex patterns
for time expression extraction and negation detection.
"""

import re
from datetime import datetime, timedelta
from typing import Optional

from ..data.models import SymptomMention, SymptomIntensity


# Comprehensive symptom keyword dictionary (200+ symptoms)
# Organized by body system for better maintainability
SYMPTOM_KEYWORDS = {
    # 消化系统 (Digestive System) - 35 symptoms
    "消化系统": [
        "腹痛", "腹胀", "腹不适", "腹部不适", "恶心", "呕吐", "呕血", "反酸", "嗳气",
        "打嗝", "食欲不振", "食欲下降", "纳差", "纳差", "腹泻", "便秘", "便血", "黑便",
        "血便", "粘液便", "脓血便", "水样便", "柏油样便", "腹鸣", "肛门排气", "排气",
        "排便困难", "里急后重", "肛门坠胀", "肝区疼痛", "黄疸", "皮肤黄", "巩膜黄",
        "脾区疼痛", "呕逆", "干呕", "厌食", "消化不良", "胃痛", "胃胀", "胃部不适",
        "剑突下疼痛", "右下腹痛", "左上腹痛", "右上腹痛", "左下腹痛", "脐周痛", "中上腹痛",
        "腹部压痛", "腹部反跳痛", "腹部包块", "腹水", "腹围增加", "肠鸣音亢进",
        "肠鸣音减弱", "肠鸣音消失", "肝脏肿大", "脾脏肿大", "胆囊区压痛", "墨菲征阳性"
    ],

    # 心血管系统 (Cardiovascular System) - 25 symptoms
    "心血管系统": [
        "胸闷", "胸痛", "胸不适", "胸部不适", "心悸", "心慌", "心跳快", "心跳慢",
        "心律不齐", "心律失常", "心脏早搏", "期前收缩", "房颤", "心房颤动",
        "心脏骤停", "心源性休克", "胸背痛", "肩背部疼痛", "左肩痛", "右肩痛",
        "放射性疼痛", "压榨样疼痛", "钝痛", "刺痛", "烧灼样疼痛", "闷痛",
        "活动后胸闷", "休息时胸闷", "夜间阵发性呼吸困难", "端坐呼吸", "下肢水肿",
        "踝部水肿", "眼睑水肿", "面部水肿", "全身水肿", "腹水", "肝颈静脉回流征阳性",
        "颈静脉怒张", "肝颈静脉反流", "脉搏微弱", "脉搏消失", "血压升高", "血压下降",
        "低血压", "高血压", "脉压差增大", "奇脉", "交替脉", "水冲脉", "动脉粥样硬化"
    ],

    # 呼吸系统 (Respiratory System) - 30 symptoms
    "呼吸系统": [
        "咳嗽", "干咳", "咳痰", "咳嗽咳痰", "痰多", "痰少", "白色粘痰", "黄色脓痰",
        "铁锈色痰", "粉红色泡沫痰", "痰中带血", "咯血", "咳血", "气短", "呼吸困难",
        "气促", "喘息", "哮鸣音", "呼吸急促", "呼吸加快", "呼吸减慢", "呼吸暂停",
        "屏气", "胸闷", "胸痛", "胸廓起伏", "三凹征", "鼻翼扇动", "发绀", "口唇发绀",
        "指端发绀", "缺氧", "低氧血症", "高碳酸血症", "血氧饱和度下降", "肺部干啰音",
        "肺部湿啰音", "哮鸣音", "痰鸣音", "水泡音", "捻发音", "胸腔积液", "气胸",
        "肺部阴影", "肺不张", "肺部感染", "肺炎", "支气管炎", "咽痛", "咽干", "咽痒",
        "喉咙痛", "声音嘶哑", "失声", "吞咽困难", "吞咽痛", "打鼾", "睡眠呼吸暂停"
    ],

    # 神经系统 (Nervous System) - 30 symptoms
    "神经系统": [
        "头痛", "头晕", "眩晕", "头昏", "头胀", "头沉", "头部不适", "偏头痛",
        "丛集性头痛", "紧张性头痛", "脑膜刺激征", "颈项强直", "凯尔尼格征阳性",
        "布鲁津斯基征阳性", "意识障碍", "意识模糊", "嗜睡", "昏睡", "昏迷",
        "浅昏迷", "深昏迷", "谵妄", "精神错乱", "抽搐", "惊厥", "痉挛", "癫痫发作",
        "癫痫", "四肢抽搐", "全身抽搐", "口吐白沫", "牙关紧闭", "角弓反张", "瘫痪",
        "偏瘫", "截瘫", "四肢瘫", "单瘫", "肌力下降", "肌力减退", "肌张力增高",
        "肌张力减低", "肌张力障碍", "震颤", "静止性震颤", "动作性震颤", "意向性震颤",
        "舞蹈样动作", "手足徐动", "共济失调", "步态异常", "行走不稳", "平衡障碍",
        "语言障碍", "失语", "构音障碍", "吞咽困难", "饮水呛咳", "面部麻木",
        "肢体麻木", "感觉异常", "感觉减退", "感觉过敏", "痛觉过敏", "疼痛",
        "神经痛", "坐骨神经痛", "三叉神经痛", "肋间神经痛", "末梢神经炎", "周围神经病变",
        "记忆障碍", "记忆力下降", "记忆力减退", "认知障碍", "痴呆", "阿尔茨海默病",
        "注意力不集中", "思维混乱", "幻觉", "幻听", "幻视", "妄想", "焦虑", "抑郁",
        "情绪低落", "情感障碍", "睡眠障碍", "失眠", "早醒", "多梦", "噩梦", "嗜睡",
        "发作性睡病", "夜惊", "梦游"
    ],

    # 泌尿系统 (Urinary System) - 20 symptoms
    "泌尿系统": [
        "尿频", "尿急", "尿痛", "排尿困难", "尿潴留", "尿失禁", "遗尿", "夜尿增多",
        "少尿", "无尿", "多尿", "尿量减少", "尿量增加", "血尿", "尿血", "肉眼血尿",
        "镜下血尿", "脓尿", "菌尿", "蛋白尿", "管型尿", "乳糜尿", "脂肪尿",
        "尿中泡沫", "泡沫尿", "尿路刺激征", "腰痛", "肾区疼痛", "肾区叩痛",
        "输尿管区压痛", "膀胱区压痛", "尿道口疼痛", "尿道口分泌物", "外阴瘙痒",
        "阴囊瘙痒", "睾丸疼痛", "附睾疼痛", "前列腺疼痛", "会阴部疼痛", "排尿不尽感",
        "尿线变细", "尿流中断", "膀胱刺激征", "充盈性尿失禁", "压力性尿失禁",
        "急迫性尿失禁", "神经源性膀胱", "尿崩症", "肾功能异常", "肌酐升高",
        "尿素氮升高", "肾小球滤过率下降"
    ],

    # 内分泌系统 (Endocrine System) - 15 symptoms
    "内分泌系统": [
        "多饮", "多尿", "多食", "体重下降", "体重减轻", "体重增加", "肥胖",
        "体型变化", "满月脸", "水牛背", "皮肤紫纹", "皮肤菲薄", "毛发增多",
        "毛发脱落", "毛发稀疏", "痤疮", "皮肤色素沉着", "皮肤色素减退", "白斑",
        "低血糖", "高血糖", "血糖升高", "血糖降低", "酮症酸中毒", "高渗性昏迷",
        "甲状腺肿大", "甲状腺结节", "甲亢", "甲减", "甲旁亢", "甲旁减", "肾上腺危象",
        "库欣综合征", "醛固酮增多症", "嗜铬细胞瘤", "性早熟", "性发育迟缓",
        "闭经", "月经紊乱", "月经失调", "功能失调性子宫出血", "绝经", "更年期症状",
        "潮热", "出汗", "多汗", "盗汗", "自汗", "畏寒", "怕热", "乏力", "疲劳",
        "精神萎靡", "生长发育迟缓", "侏儒症", "巨人症", "肢端肥大症"
    ],

    # 血液系统 (Hematologic System) - 15 symptoms
    "血液系统": [
        "贫血", "面色苍白", "口唇苍白", "眼结膜苍白", "乏力", "疲劳", "活动后心悸",
        "活动后气短", "头晕", "眼花", "耳鸣", "注意力不集中", "记忆力减退",
        "出血倾向", "皮下出血", "瘀斑", "瘀点", "紫癜", "牙龈出血", "鼻出血",
        "咯血", "呕血", "便血", "血尿", "月经过多", "阴道出血", "伤口渗血",
        "穿刺部位出血", "血肿", "关节腔出血", "肌肉出血", "颅内出血", "脾肿大",
        "淋巴结肿大", "肝肿大", "发热", "高热", "中度发热", "低热", "反复发热",
        "周期性发热", "骨痛", "关节痛", "肌肉疼痛", "凝血功能障碍", "凝血时间延长",
        "凝血酶原时间延长", "活化部分凝血活酶时间延长", "纤维蛋白原降低", "D二聚体升高",
        "白细胞减少", "白细胞增多", "中性粒细胞减少", "中性粒细胞增多", "血小板减少",
        "血小板增多", "嗜酸性粒细胞增多", "淋巴细胞增多", "单核细胞增多"
    ],

    # 风湿免疫系统 (Rheumatic/Immune System) - 20 symptoms
    "风湿免疫系统": [
        "关节痛", "关节肿胀", "关节红肿", "关节积液", "关节畸形", "关节僵硬",
        "晨僵", "四肢关节疼痛", "小关节疼痛", "大关节疼痛", "多关节疼痛",
        "游走性关节痛", "类风湿性关节炎", "强直性脊柱炎", "系统性红斑狼疮",
        "皮疹", "红斑", "斑丘疹", "荨麻疹", "环形红斑", "蝶形红斑", "光过敏",
        "口腔溃疡", "口干", "眼干", "皮肤干燥", "雷诺现象", "指端发凉", "指端发白",
        "指端发紫", "四肢麻木", "肌肉疼痛", "肌肉无力", "肌炎", "皮肌炎", "硬皮病",
        "皮肤硬化", "皮肤紧绷", "口周放射状沟纹", "Gottron丘疹", "技工手",
        "眼眶周围紫红斑", "四肢近端肌无力", "多发性肌炎", "皮肤血管炎", "结节性红斑",
        "过敏性紫癜", "血沉加快", "C反应蛋白升高", "抗核抗体阳性", "类风湿因子阳性"
    ],

    # 皮肤系统 (Dermatologic System) - 20 symptoms
    "皮肤系统": [
        "皮疹", "红斑", "丘疹", "斑块", "结节", "囊肿", "水疱", "大疱", "脓疱",
        "糜烂", "溃疡", "渗出", "结痂", "脱屑", "鳞屑", "苔藓样变", "皮肤肥厚",
        "皮肤萎缩", "瘢痕", "瘢痕疙瘩", "色素沉着", "色素减退", "色素脱失", "白斑",
        "黄褐斑", "雀斑", "老年斑", "皮肤瘙痒", "皮肤疼痛", "皮肤灼热感", "皮肤麻木",
        "皮肤发红", "红肿", "肿胀", "水肿", "皮下气肿", "皮下捻发音", "皮肤温度升高",
        "皮肤温度降低", "皮肤弹性下降", "皮肤干燥", "皮肤油腻", "多汗", "无汗",
        "臭汗", "腋臭", "脱发", "斑秃", "全秃", "毛发脱落", "指(趾)甲改变",
        "甲脱落", "甲纵嵴", "甲横沟", "匙状甲", "杵状指", "Osler结节", "Janeway斑",
        "蝶形红斑", "光过敏", "口腔溃疡"
    ],

    # 五官系统 (ENT/Eye System) - 25 symptoms
    "五官系统": [
        # 眼部
        "视力下降", "视力减退", "视物模糊", "视物不清", "眼前黑影", "飞蚊症",
        "闪光感", "视野缺损", "视野缩小", "夜盲", "昼盲", "色盲", "复视", "单眼复视",
        "双眼复视", "眼球突出", "眼球内陷", "眼球运动障碍", "眼睑肿胀", "眼睑下垂",
        "眼睑痉挛", "眼睑抽搐", "眼痛", "眼酸", "眼胀", "眼干", "眼痒", "眼异物感",
        "流泪", "溢泪", "泪多", "分泌物增多", "结膜充血", "结膜出血", "结膜苍白",
        "角膜混浊", "瞳孔散大", "瞳孔缩小", "瞳孔不等大", "对光反射消失", "对光反射迟钝",
        "间接对光反射", "直接对光反射", "眼底出血", "视网膜脱离", "视乳头水肿",
        "青光眼", "白内障", "黄斑变性", "葡萄膜炎", "虹膜睫状体炎", "巩膜黄染",
        # 耳部
        "耳鸣", "耳聋", "听力下降", "听力减退", "传导性耳聋", "感音神经性耳聋",
        "混合性耳聋", "耳闷", "耳胀", "耳痛", "耳痒", "耳漏", "耳分泌物", "耳道出血",
        "眩晕", "眼球震颤", "平衡障碍", "晕动病", "中耳炎", "外耳道炎", "外耳道疖肿",
        "耵聍栓塞", "突发性耳聋", "老年性耳聋", "噪声性耳聋",
        # 鼻部
        "鼻塞", "流涕", "鼻漏", "打喷嚏", "鼻痒", "鼻痛", "鼻出血", "鼻衄",
        "嗅觉减退", "嗅觉丧失", "嗅觉异常", "鼻音", "鼻甲肥大", "鼻中隔偏曲",
        "副鼻窦炎", "上颌窦炎", "额窦炎", "筛窦炎", "蝶窦炎", "萎缩性鼻炎",
        "过敏性鼻炎", "慢性鼻炎", "急性鼻炎",
        # 咽喉部
        "咽痛", "咽干", "咽痒", "咽异物感", "咽部不适", "吞咽困难", "吞咽痛",
        "声音嘶哑", "声嘶", "失声", "喉鸣", "喉部疼痛", "喉部异物感", "咳嗽",
        "干咳", "咳痰", "咽喉炎", "扁桃体炎", "扁桃体肿大", "扁桃体化脓",
        "急性咽炎", "慢性咽炎", "急性扁桃体炎", "慢性扁桃体炎", "会厌炎",
        "声带息肉", "声带小结", "喉癌", "喉梗阻", "呼吸困难", "三凹征"
    ],

    # 精神心理系统 (Psychiatric System) - 15 symptoms
    "精神心理系统": [
        "焦虑", "焦虑症", "紧张", "担心", "恐惧", "害怕", "惊恐发作", "心慌",
        "胸闷", "呼吸困难", "濒死感", "抑郁", "抑郁症", "情绪低落", "悲观",
        "绝望", "无助", "无价值感", "自卑", "内疚", "自责", "兴趣减退", "乐趣丧失",
        "快感缺失", "精神萎靡", "言语减少", "思维迟缓", "反应迟钝", "注意力不集中",
        "记忆力下降", "决策困难", "自杀观念", "自杀意念", "自杀计划", "自杀行为",
        "失眠", "早醒", "入睡困难", "睡眠浅", "多梦", "噩梦", "嗜睡", "睡眠过多",
        "食欲减退", "食欲增加", "体重下降", "体重增加", "疲乏", "无力", "精神疲乏",
        "幻觉", "幻听", "幻视", "幻味", "幻嗅", "幻触", "本体幻觉", "知觉障碍",
        "妄想", "被害妄想", "关系妄想", "物理影响妄想", "嫉妒妄想", "钟情妄想",
        "非血统妄想", "被洞悉感", "思维鸣响", "思维插入", "思维抽取", "思维扩散",
        "思维破裂", "思维散漫", "语词新作", "逻辑倒错", "象征性思维", "强迫思维",
        "强迫观念", "强迫行为", "强迫检查", "强迫计数", "强迫洗手", "仪式动作",
        "人格改变", "性格改变", "行为异常", "冲动行为", "攻击行为", "自伤行为",
        "躁狂", "情绪高涨", "兴奋话多", "思维奔逸", "意志增强", "活动增多",
        "鲁莽行为", "易激惹", "敌意", "情绪不稳", "情感淡漠", "情感迟钝", "情感分离",
        "木僵", "违拗", "缄默", "模仿言语", "模仿动作", "刻板言语", "刻板动作",
        "，作", "静坐不能", "迟发性运动障碍", "帕金森综合征", "静坐不能", "撤药反应"
    ],

    # 肌肉骨骼系统 (Musculoskeletal System) - 15 symptoms
    "肌肉骨骼系统": [
        "肌肉疼痛", "肌肉酸痛", "肌肉压痛", "肌肉痉挛", "肌肉萎缩", "肌肉无力",
        "肌力下降", "肌张力增高", "肌张力减低", "肌酶升高", "肌酸激酶升高",
        "关节痛", "关节肿胀", "关节红肿", "关节积液", "关节畸形", "关节僵硬",
        "晨僵", "活动受限", "活动障碍", "行走困难", "站立困难", "腰背痛", "腰痛",
        "背痛", "颈部疼痛", "肩痛", "肘痛", "腕痛", "手痛", "髋痛", "膝痛",
        "踝痛", "足痛", "骨痛", "全身骨痛", "病理性骨折", "骨骼畸形", "骨骼肿大",
        "骨骼增粗", "关节弹响", "关节交锁", "关节不稳", "十字韧带损伤", "半月板损伤",
        "肩周炎", "冻结肩", "肩袖损伤", "网球肘", "高尔夫球肘", "腕管综合征",
        "腱鞘炎", "腱鞘囊肿", "滑膜炎", "滑囊炎", "筋膜炎", "肌腱炎", "肌腱断裂",
        "韧带损伤", "韧带撕裂", "半月板撕裂", "椎间盘突出", "椎间盘脱出", "椎管狭窄",
        "脊柱侧弯", "脊柱前凸", "脊柱后凸", "强直性脊柱炎", "腰椎滑脱", "脊柱结核",
        "脊柱肿瘤", "骨髓炎", "骨关节炎", "类风湿关节炎", "痛风", "假性痛风",
        "骨质疏松", "骨质增生", "骨软化", "佝偻病", "Paget病", "骨坏死", "股骨头坏死"
    ],

    # 全身症状 (General Symptoms) - 20 symptoms
    "全身症状": [
        "发热", "发烧", "高热", "中度发热", "低热", "超高热", "稽留热", "弛张热",
        "间歇热", "波状热", "回归热", "不规则热", "持续发热", "反复发热", "午后发热",
        "夜间发热", "晨起发热", "畏寒", "寒战", "发抖", "哆嗦", "大汗", "冷汗",
        "盗汗", "自汗", "多汗", "少汗", "无汗", "乏力", "疲乏", "疲劳", "倦怠",
        "精神萎靡", "精神不振", "全身不适", "周身不适", "酸痛", "全身酸痛", "四肢酸痛",
        "腰背酸痛", "肌肉酸痛", "关节酸痛", "头痛", "头昏", "头晕", "眩晕", "眼花",
        "耳鸣", "视力模糊", "体重下降", "体重减轻", "体重增加", "体重暴涨", "食欲不振",
        "食欲减退", "食欲增加", "纳差", "恶心", "呕吐", "腹胀", "腹泻", "便秘",
        "水肿", "下肢水肿", "眼睑水肿", "面部水肿", "全身水肿", "脱水", "休克",
        "昏迷", "意识模糊", "谵妄", "惊厥", "抽搐", "瘫痪", "麻木", "感觉异常",
        "皮疹", "瘙痒", "苍白", "黄疸", "发绀", "红斑", "结节", "溃疡"
    ],
}

# Flatten all keywords into a single list for faster lookup
ALL_SYMPTOM_KEYWORDS = []
for system, keywords in SYMPTOM_KEYWORDS.items():
    ALL_SYMPTOM_KEYWORDS.extend(keywords)

# Sort by length (longer keywords first) to match more specific terms
ALL_SYMPTOM_KEYWORDS.sort(key=len, reverse=True)

# Create a set for O(1) lookup
SYMPTOM_KEYWORD_SET = set(ALL_SYMPTOM_KEYWORDS)

# Negation patterns that indicate symptom is NOT present
NEGATION_PATTERNS = [
    r"无[^\s]{0,5}",  # 无恶心, 无明显不适
    r"未[^\s]{0,5}",  # 未诉腹痛, 未见明显
    r"不曾",           # 不曾有
    r"未诉",           # 未诉不适
    r"未出现",         # 未出现症状
    r"未见",           # 未见异常
    r"未发现",         # 未发现阳性体征
    r"无明显",         # 无明显好转
    r"无任何",         # 无任何不适
    r"并无",           # 并无恶心
    r"也没有",         # 也没有腹痛
    r"不存在",         # 不存在呼吸困难
    r"不是",           # 不是癌症
    r"不属于",         # 不属于危急值
    r"排除",           # 排除妊娠
    r"否认",           # 否认高血压病史
    r"既往无",         # 既往无糖尿病史
    r"患者无",         # 患者无发热
    r"体检无",         # 体检无阳性体征
    r"无病史",         # 无药物过敏史
    r"已无",           # 已无恶心
    r"消失",           # 疼痛消失
    r"好转",           # 症状明显好转
    r"缓解",           # 腹痛缓解
    r"减轻",           # 疼痛减轻
    r"消退",           # 皮疹消退
    r"痊愈",           # 已痊愈
    r"治愈",           # 已治愈
    r"无异常",         # 心肺无异常
    r"(-)?不[^\s]{0,3}",  # 不痛, 不适
    r"(-)?未[^\s]{0,3}", # 未痛
    r"已[无未][^\s]{0,3}", # 已无痛, 已未痛
]

# Combine negation patterns into a single regex
NEGATION_REGEX = re.compile(
    "|".join(NEGATION_PATTERNS),
    re.IGNORECASE
)

# Time expression patterns for extracting symptom occurrence time
TIME_PATTERNS = [
    # 绝对时间模式
    (r"(\d{4})年(\d{1,2})月(\d{1,2})日", "absolute"),  # 2024年1月15日
    (r"(\d{4})/(\d{1,2})/(\d{1,2})", "absolute"),      # 2024/1/15
    (r"(\d{4})-(\d{1,2})-(\d{1,2})", "absolute"),       # 2024-01-15

    # 相对时间模式
    (r"(\d+)小时前", "hours_ago"),    # 3小时前
    (r"(\d+)小时前余", "hours_ago"),  # 3小时前余
    (r"(\d+)天前", "days_ago"),        # 3天前
    (r"(\d+)天余", "days_ago"),        # 3天余
    (r"(\d+)余天", "days_ago"),        # 3余天
    (r"约(\d+)小时前", "hours_ago"),   # 约3小时前
    (r"约(\d+)天前", "days_ago"),      # 约3天前
    (r"入院第(\d+)天", "hospital_day"), # 入院第3天
    (r"第(\d+)天", "hospital_day"),    # 第3天
    (r"发病第(\d+)天", "hospital_day"), # 发病第3天

    # 时间段模式
    (r"([上下左右])午(\d+)时", "time_of_day"),   # 上午9时, 下午3时
    (r"([早晚昼夜凌晨深夜])(\d+)时", "time_of_day"), # 早晨6时, 夜间9时
    (r"(\d+)时许", "time_approx"),  # 9时许

    # 持续时间模式
    (r"持续(\d+)小时", "duration_hours"),  # 持续3小时
    (r"持续(\d+)天", "duration_days"),     # 持续3天
    (r"反复(\d+)天", "duration_days"),     # 反复3天
    (r"再发(\d+)天", "duration_days"),      # 再发3天

    # 症状+时间共现模式 (如: 腹痛3天)
    (r"([发作始现感]+)(\d+)小时", "symptom_duration"),  # 腹痛3小时
    (r"([发作始现感]+)(\d+)天", "symptom_duration"),    # 胸闷3天
    (r"([发作始现感]+)约(\d+)小时", "symptom_duration"), # 发作约3小时
    (r"([发作始现感]+)约(\d+)天", "symptom_duration"),   # 感觉约3天
]

# Build combined regex for time patterns
TIME_REGEX_COMBINED = [(re.compile(p, re.IGNORECASE), t) for p, t in TIME_PATTERNS]

# Intensity keywords mapping
INTENSITY_KEYWORDS = {
    "mild": ["轻微", "轻度", "略", "稍有", "稍感", "一点点", "少许", "偶发", "偶有", "偶发", "阵发性", "间歇性", "偶尔"],
    "moderate": ["中等", "明显", "较重", "较明显", "较著", "颇", "相当", "较剧烈", "持续性", "反复"],
    "severe": ["剧烈", "极", "重度", "严重", "显著", "十分", "极其", "高度", "危", "急重", "濒死"],
}

# Section name patterns for source identification
SECTION_PATTERNS = [
    (r"主诉[：:]", "主诉"),
    (r"现病史[：:]", "现病史"),
    (r"入院情况[：:]", "入院情况"),
    (r"入院记录[：:]", "入院记录"),
    (r"病程记录[：:]", "病程记录"),
    (r"病程[：:]", "病程"),
    (r"查体[：:]", "查体"),
    (r"体格检查[：:]", "体格检查"),
    (r"体检[：:]", "体检"),
    (r"辅助检查[：:]", "辅助检查"),
    (r"化验检查[：:]", "化验检查"),
    (r"实验室检查[：:]", "实验室检查"),
    (r"检查[：:]", "检查"),
    (r"诊断[：:]", "诊断"),
    (r"鉴别诊断[：:]", "鉴别诊断"),
    (r"治疗[：:]", "治疗"),
    (r"用药[：:]", "用药"),
    (r"手术[：:]", "手术"),
    (r"出院小结[：:]", "出院小结"),
    (r"既往史[：:]", "既往史"),
    (r"个人史[：:]", "个人史"),
    (r"家族史[：:]", "家族史"),
    (r"过敏史[：:]", "过敏史"),
    (r"婚育史[：:]", "婚育史"),
    (r"月经史[：:]", "月经史"),
]

SECTION_REGEX = re.compile("|".join([p for p, _ in SECTION_PATTERNS]), re.IGNORECASE)


def find_negation(text: str, match_end_pos: int, window: int = 15) -> bool:
    """Check if a negation pattern appears near the given position.

    Args:
        text: Full text content.
        match_end_pos: End position of the symptom match.
        window: Number of characters to look before the match.

    Returns:
        True if negation is detected, False otherwise.
    """
    start_pos = max(0, match_end_pos - window)
    snippet = text[start_pos:match_end_pos]

    # Also check a bit after the match
    after_pos = min(len(text), match_end_pos + 5)
    after_snippet = text[match_end_pos:after_pos]

    # Combined check
    check_text = snippet + after_snippet

    # Skip if the negation word itself is the symptom (e.g., "无" as in "无尿")
    # We need context - negation should not be followed by a symptom
    negation_matches = NEGATION_REGEX.finditer(check_text)

    for match in negation_matches:
        # Get the negated phrase
        negated_phrase = match.group(0)

        # Check if this looks like a true negation vs a symptom containing the word
        # Pattern like "无X" where X is a symptom is negation
        # But "无" alone in a symptom context might not be negation

        # If "无" appears at the start of the negation and is followed by
        # a negation pattern indicator (not part of a symptom name)
        if negated_phrase.startswith("无"):
            # Check what follows "无"
            following = check_text[match.end():match.end()+3]
            # If following chars form a symptom word, it's likely negation
            # e.g., "无恶心" - "恶心" is a symptom
            if any(symptom in following for symptom in ["恶心", "腹痛", "呕吐", "头痛", "头晕", "胸闷", "不适", "疼痛", "发热", "腹泻", "便秘", "腹胀"]):
                return True
            # If "无" is followed by "明显", "任何", etc., it's likely negation
            if any(word in following for word in ["明显", "任何", "特殊", "异常"]):
                return True

        # For patterns like "未诉", "未见", etc.
        if negated_phrase.startswith(("未", "不曾", "否认", "排除", "并无", "也不", "也不", "已无", "已未")):
            return True

    return False


def detect_intensity(text: str, start_pos: int, end_pos: int) -> SymptomIntensity:
    """Detect symptom intensity from surrounding context.

    Args:
        text: Full text content.
        start_pos: Start position of symptom match.
        end_pos: End position of symptom match.

    Returns:
        SymptomIntensity enum value.
    """
    # Look at context before and after
    window = 30
    before = text[max(0, start_pos-window):start_pos]
    after = text[end_pos:min(len(text), end_pos+window)]
    context = before + after

    # Check for intensity keywords
    for intensity, keywords in INTENSITY_KEYWORDS.items():
        for keyword in keywords:
            if keyword in context:
                return SymptomIntensity(intensity)

    return SymptomIntensity.UNKNOWN


def extract_time_reference(text: str, symptom_pos: int, admission_time: Optional[datetime] = None) -> Optional[datetime]:
    """Extract time reference for a symptom based on time patterns.

    Args:
        text: Full text content.
        symptom_pos: Position of the symptom in text.
        admission_time: Reference time (usually admission time).

    Returns:
        Extracted datetime or None.
    """
    if admission_time is None:
        admission_time = datetime.now()

    # Look at a window around the symptom for time expressions
    window = 50
    search_start = max(0, symptom_pos - window)
    search_end = min(len(text), symptom_pos + window)
    search_text = text[search_start:search_end]

    # Try to match time patterns
    for regex, time_type in TIME_REGEX_COMBINED:
        match = regex.search(search_text)
        if match:
            try:
                if time_type == "absolute":
                    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
                    return datetime(year, month, day)

                elif time_type == "hours_ago":
                    hours = int(match.group(1))
                    return admission_time - timedelta(hours=hours)

                elif time_type == "days_ago":
                    days = int(match.group(1))
                    return admission_time - timedelta(days=days)

                elif time_type == "hospital_day":
                    day = int(match.group(1))
                    return admission_time + timedelta(days=day-1)

                elif time_type == "time_of_day":
                    period = match.group(1)
                    hour = int(match.group(2))
                    # Map period to hour offset from midnight
                    period_map = {"上午": 0, "下午": 12, "晚上": 18, "夜间": 20, "早晨": 6, "凌晨": 2, "深夜": 22, "左": 0, "右": 12}
                    hour = hour + period_map.get(period, 0)
                    hour = hour % 24
                    return admission_time.replace(hour=hour, minute=0, second=0)

                elif time_type == "duration_hours":
                    hours = int(match.group(1))
                    # Duration means the symptom has lasted this long
                    # Estimate start time
                    return admission_time - timedelta(hours=hours)

                elif time_type == "duration_days":
                    days = int(match.group(1))
                    return admission_time - timedelta(days=days)

                elif time_type == "symptom_duration":
                    value = int(match.group(2))
                    # Check if hours or days
                    if "小时" in match.group(0):
                        return admission_time - timedelta(hours=value)
                    else:
                        return admission_time - timedelta(days=value)

            except (ValueError, IndexError):
                continue

    return None


def detect_section(text: str, symptom_pos: int) -> str:
    """Detect which section of the EMR the symptom appears in.

    Args:
        text: Full text content.
        symptom_pos: Position of the symptom in text.

    Returns:
        Section name or "未知".
    """
    # Look backwards from symptom position to find the nearest section header
    search_text = text[:symptom_pos]

    last_section_pos = -1
    last_section_name = "未知"

    for match in SECTION_REGEX.finditer(search_text):
        last_section_pos = match.start()
        for pattern, name in SECTION_PATTERNS:
            if re.search(pattern, match.group(0), re.IGNORECASE):
                last_section_name = name
                break

    return last_section_name


def extract_symptoms_keyword(
    text: str,
    patient_id: str,
    admission_time: Optional[datetime] = None,
    section: str = "未知",
    verbose: bool = False
) -> list[SymptomMention]:
    """Extract symptom entities using keyword matching and regex patterns.

    This is a rule-based fallback when LLM extraction is not available.

    Args:
        text: EMR text content to analyze.
        patient_id: Patient identifier.
        admission_time: Admission time for temporal reference.
        section: EMR section name.
        verbose: Whether to print debug info.

    Returns:
        List of SymptomMention objects.
    """
    if not text or not text.strip():
        return []

    symptoms = []
    text_lower = text.lower()

    # Track which parts of text have been matched to avoid duplicates
    matched_ranges = []

    for keyword in ALL_SYMPTOM_KEYWORDS:
        # Case-insensitive search
        pattern = re.escape(keyword)
        for match in re.finditer(pattern, text_lower):
            start_pos = match.start()
            end_pos = match.end()

            # Check if this range overlaps with any existing match
            overlapping = False
            for m_start, m_end in matched_ranges:
                if not (end_pos <= m_start or start_pos >= m_end):
                    overlapping = True
                    break

            if overlapping:
                continue

            # Get original text (with case preserved)
            original_text = text[start_pos:end_pos]

            # Check for negation
            # Look at the original text position in the original (non-lowered) text
            original_match = re.search(re.escape(original_text), text[start_pos:end_pos+20] if start_pos + 20 <= len(text) else text[start_pos:])
            check_pos = start_pos + len(original_text) if original_match is None else start_pos + original_match.end()

            is_negated = find_negation(text, check_pos)

            # Detect intensity
            intensity = detect_intensity(text, start_pos, end_pos)

            # Extract time reference
            mention_time = extract_time_reference(text, start_pos, admission_time)

            # Detect section
            detected_section = detect_section(text, start_pos)
            if detected_section == "未知" and section != "未知":
                detected_section = section

            symptom = SymptomMention(
                patient_id=patient_id,
                symptom_name=original_text,
                mention_time=mention_time,
                intensity=intensity,
                description=text[max(0, start_pos-20):min(len(text), end_pos+20)],
                source_section=detected_section,
                negated=is_negated,
            )

            symptoms.append(symptom)
            matched_ranges.append((start_pos, end_pos))

            if verbose:
                print(f"Found symptom: {original_text} (negated={is_negated}, intensity={intensity.value})")

    # Remove duplicates based on symptom name and position
    seen = set()
    unique_symptoms = []
    for s in symptoms:
        key = (s.symptom_name, s.source_section)
        if key not in seen:
            seen.add(key)
            unique_symptoms.append(s)

    # Filter out negated symptoms (they are recorded but marked as negated)
    # We still include them but they are flagged
    return unique_symptoms


class SymptomKeywordExtractor:
    """Rule-based symptom extractor using keyword matching."""

    def __init__(self, verbose: bool = False):
        """Initialize the keyword-based symptom extractor.

        Args:
            verbose: Whether to print debug info.
        """
        self.verbose = verbose

    def extract_from_patient(
        self,
        patient_id: str,
        emr_sections: dict[str, str],
        admission_time: Optional[datetime] = None,
    ) -> list[SymptomMention]:
        """Extract symptoms from all sections of a patient's EMR.

        Args:
            patient_id: Patient identifier.
            emr_sections: Dictionary mapping section name to section text.
            admission_time: Admission time for temporal reference.

        Returns:
            List of extracted SymptomMention objects.
        """
        all_symptoms = []

        for section_name, section_text in emr_sections.items():
            if not section_text or not section_text.strip():
                continue

            symptoms = extract_symptoms_keyword(
                text=section_text,
                patient_id=patient_id,
                admission_time=admission_time,
                section=section_name,
                verbose=self.verbose,
            )
            all_symptoms.extend(symptoms)

        return all_symptoms

    def extract_batch(
        self,
        patients_data: list[dict],
        text_field: str = "text",
        patient_id_field: str = "patient_id",
        admission_time_field: Optional[str] = "admission_time",
        section_field: Optional[str] = "section",
    ) -> list[SymptomMention]:
        """Batch extract symptoms from multiple patient records.

        Args:
            patients_data: List of patient record dictionaries.
            text_field: Field name containing the text to analyze.
            patient_id_field: Field name for patient ID.
            admission_time_field: Field name for admission time (optional).
            section_field: Field name for section name (optional).

        Returns:
            List of all extracted SymptomMention objects.
        """
        all_symptoms = []

        for record in patients_data:
            patient_id = str(record.get(patient_id_field, ""))
            if not patient_id:
                continue

            # Get admission time
            admission_time = None
            if admission_time_field and admission_time_field in record:
                try:
                    admission_time = datetime.fromisoformat(str(record[admission_time_field]))
                except (ValueError, TypeError):
                    pass

            # Get text content
            text = record.get(text_field, "")
            if not text:
                continue

            # Get section name
            section = record.get(section_field, "未知") if section_field else "未知"

            symptoms = extract_symptoms_keyword(
                text=text,
                patient_id=patient_id,
                admission_time=admission_time,
                section=section,
                verbose=self.verbose,
            )
            all_symptoms.extend(symptoms)

        return all_symptoms


def main():
    """CLI entry point for rule-based symptom extraction testing."""
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="从病历文本中抽取症状实体（使用规则+关键词匹配）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--text",
        help="病历文本内容（也可使用 --file 指定文件）",
    )
    parser.add_argument(
        "--file",
        help="病历文本文件路径",
    )
    parser.add_argument(
        "--patient-id",
        default="TEST001",
        help="患者ID（默认：TEST001）",
    )
    parser.add_argument(
        "--admission-time",
        help="入院时间（YYYY-MM-DD格式）",
    )
    parser.add_argument(
        "--output",
        help="输出JSON文件路径",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="显示详细输出",
    )

    args = parser.parse_args()

    # Get text content
    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
    elif args.text:
        text = args.text
    else:
        # Default test text
        text = """主诉：腹痛3天，加重伴恶心1天。

现病史：患者3天前无明显诱因出现腹痛，呈阵发性绞痛，以右下腹为著，伴有恶心，无呕吐。1天前腹痛加重，伴有腹胀，无发热。

入院时间：2024-01-15 09:00:00

查体：T 38.5℃，P 90次/分，R 20次/分，BP 120/80mmHg。神志清，精神可，全身皮肤无黄染，无皮疹。腹平坦，未见胃肠型及蠕动波，腹软，右下腹压痛阳性，无反跳痛，肝脾肋下未触及。"""

    # Parse admission time
    admission_time = None
    if args.admission_time:
        admission_time = datetime.strptime(args.admission_time, "%Y-%m-%d")
    else:
        # Try to extract from text
        date_match = re.search(r"入院时间[：:]\s*(\d{4})-(\d{2})-(\d{2})", text)
        if date_match:
            admission_time = datetime(int(date_match.group(1)), int(date_match.group(2)), int(date_match.group(3)))

    # Extract symptoms
    symptoms = extract_symptoms_keyword(
        text=text,
        patient_id=args.patient_id,
        admission_time=admission_time,
        section="综合",
        verbose=args.verbose,
    )

    # Output results
    result = [s.model_dump(mode="json") for s in symptoms]
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Results written to: {args.output}")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()