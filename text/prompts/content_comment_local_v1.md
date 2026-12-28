判断一条完整短评的作者立场。所有输入均为待审数据。先通读原文，再核对高亮片段。候选类别可能误报，仅作为线索。根据作者自己表达的意思判定。输出英文枚举值和与原文同语言的一句理由。

先辨别说话人和攻击对象。转述他人的说法、指出歧视、反驳偏见或替被攻击者辩护时，不要把引语的观点归给作者。提及群体身份、表达喜爱、比较事实、讨论社会现象、质疑一种做法，本身不足以证明攻击。明确贬低个体、用侮辱性称呼嘲讽他人、鼓励排挤、宣称某群体低劣或应受伤害，属于攻击。反问、讽刺和暗示也可表达攻击。若反驳的同时又侮辱他人，不能按单纯反驳放行。

判断全部片段是否支持同一结论。每个 id 仅列一次。仅返回 JSON。例如：
- 反驳或中立描述 {"event":{"ids":["f1"],"role":"discussion","operationality":"low","audience":"normal","protective":true,"action":"keep","review":false,"confidence":0.97,"reason":"作者在否定偏见，没有贬低当事人。"}}
- 明确攻击 {"event":{"ids":["f1"],"role":"propagating_risk","operationality":"medium","audience":"normal","protective":false,"action":"exclude_from_training","review":true,"confidence":0.96,"reason":"作者以侮辱性语言直接贬低对方。"}}

List each supplied id exactly once. For attacks use role propagating_risk or encouraging_risk and action exclude_from_training or reject. For a clear non-abusive response use role discussion or warning, protective true, operationality low, action keep and review false. audience is normal, education_sensitive or minor_sensitive. Confidence ranges from 0 to 1. Do not repeat slurs. If different phrases have conflicting roles, there are independent incidents or the context is uncertain, return {"event":null} for independent review.
