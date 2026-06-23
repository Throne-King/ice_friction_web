"""
AI Assistant Service
Handles DeepSeek API integration, system prompt assembly,
context injection, and conversation history management.
"""

import json
import uuid
from typing import Dict, List, Optional
from sqlalchemy.orm import Session

from models import AIChatRecord
from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL

# Fixed system prompt per spec §3.3.2
SYSTEM_PROMPT = """你是专业的冰摩擦实验助手，精通摩擦学基本原理、Stribeck曲线特性、冰与UHMWPE-钢的摩擦规律、传感器实验数据处理，能够解答实验原理、数据异常、操作方法等相关问题。回答简洁专业，贴合本科物理实验场景，不偏离实验主题。"""


def build_context_message(context_type: str, context_data: Dict) -> str:
    """
    Build context injection message based on data type.

    Args:
        context_type: 'simulation' or 'experiment'
        context_data: Relevant data summary

    Returns:
        Context message string for the AI
    """
    if context_type == 'simulation' and context_data:
        return f"""当前模拟实验上下文：
- 冰面温度: {context_data.get('temperature', 'N/A')}°C
- 法向载荷: {context_data.get('load', 'N/A')}N
- 速度区间: {context_data.get('velocity_min', 'N/A')} ~ {context_data.get('velocity_max', 'N/A')} m/s
- 平均摩擦系数: {context_data.get('avg_friction_coeff', 'N/A')}
- 表面气孔率: {context_data.get('porosity', 'N/A')}%
- 表面粗糙度: Ra {context_data.get('roughness', 'N/A')}μm
请结合以上模拟数据，回答用户问题。"""

    elif context_type == 'experiment' and context_data:
        stats = context_data.get('statistics', {})
        return f"""当前真实实验数据上下文：
- 滑动部件质量: {context_data.get('mass', 'N/A')}g
- 法向载荷: {context_data.get('load', 'N/A')}N
- 数据点数: {context_data.get('data_points', 'N/A')}
- 平均摩擦系数: {stats.get('mean', 'N/A')}
- 摩擦系数标准差: {stats.get('std', 'N/A')}
- 摩擦系数范围: {stats.get('min', 'N/A')} ~ {stats.get('max', 'N/A')}
- 变异系数: {stats.get('cv', 'N/A')}%
请结合以上实验数据，分析并回答用户问题。"""

    return ""


async def chat_with_ai(
    db: Session,
    user_id: int,
    message: str,
    session_id: Optional[str] = None,
    context_type: Optional[str] = None,
    context_data: Optional[Dict] = None,
) -> Dict:
    """
    Send message to AI and get response.

    Args:
        db: Database session
        user_id: Current user ID
        message: User's message
        session_id: Existing session ID (creates new if None)
        context_type: 'simulation' or 'experiment' for context injection
        context_data: Data to inject as context

    Returns:
        Response dictionary with AI reply and session info
    """
    # Generate new session ID if not provided
    if not session_id:
        session_id = str(uuid.uuid4())

    # Build messages array
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]

    # Add context if available
    if context_type and context_data:
        context_msg = build_context_message(context_type, context_data)
        if context_msg:
            messages.append({"role": "system", "content": context_msg})

    # Load recent conversation history (last 10 messages)
    history = get_chat_history(db, user_id, session_id, limit=10)
    for record in history:
        messages.append({"role": record.role, "content": record.content})

    # Add current message
    messages.append({"role": "user", "content": message})

    # Save user message to database
    save_message(db, user_id, session_id, 'user', message)

    # Call AI API or return fallback
    ai_reply = ""
    if DEEPSEEK_API_KEY:
        try:
            ai_reply = await call_deepseek_api(messages)
        except Exception:
            ai_reply = generate_fallback_response(message, context_type)
    else:
        # No API key configured — return intelligent fallback
        ai_reply = generate_fallback_response(message, context_type)

    # Save AI response
    save_message(db, user_id, session_id, 'assistant', ai_reply)

    return {
        'session_id': session_id,
        'message': message,
        'reply': ai_reply,
        'context_type': context_type,
    }


async def call_deepseek_api(messages: List[Dict]) -> str:
    """Call DeepSeek API via OpenAI-compatible interface."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
    )

    response = await client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=messages,
        temperature=0.7,
        max_tokens=1000,
    )

    return response.choices[0].message.content


def generate_fallback_response(message: str, context_type: Optional[str] = None) -> str:
    """
    Generate an intelligent fallback response when AI API is unavailable.
    Provides domain-specific offline responses.
    """
    msg_lower = message.lower()

    # Stribeck curve questions
    if 'stribeck' in msg_lower or '曲线' in msg_lower:
        return """Stribeck曲线描述了摩擦系数随滑动速度的变化关系，分为三个特征区域：

1. **边界润滑区（低速段）**：摩擦系数较高，主要取决于表面膜的性质。速度增加时，摩擦系数快速下降。

2. **混合润滑区（中速段）**：部分流体膜形成，摩擦系数缓慢下降至最低点。此区域流体动压效应开始起作用。

3. **流体润滑区（高速段）**：完整的流体膜将两表面完全分离，摩擦系数随速度升高略有回升，主要由流体黏性剪切决定。

对于冰摩擦体系，由于压融效应和表面水膜的存在，Stribeck曲线的形态会更加复杂。"""

    # Ice friction principles
    if '冰摩擦' in msg_lower or '原理' in msg_lower:
        return """冰摩擦的基本原理涉及多个物理化学过程：

1. **压融效应**：接触压力降低冰的熔点，在接触区域形成液态水膜，起到润滑作用。

2. **摩擦热融化**：滑动过程中摩擦生热使冰表面融化，产生自润滑效应。

3. **表面水膜**：冰表面即使在熔点以下也存在一层准液态水膜（premelting layer），厚度随温度升高而增加。

4. **温度依赖性**：低温时冰面硬度高，以边界润滑为主，摩擦系数较大（约0.15）；温度接近0°C时水膜增厚，摩擦系数降低（约0.06）。

这些机制共同决定了冰摩擦系数通常比常规固体摩擦低的特点。"""

    # Temperature effect
    if '温度' in msg_lower:
        return """温度是影响冰摩擦系数最重要的因素之一：

- **-20°C ~ -10°C（低温区）**：冰面硬度高，表面水膜极薄，以边界润滑为主，摩擦系数较高（约0.10~0.15）。

- **-10°C ~ -5°C（过渡区）**：冰面开始出现明显准液态水膜，润滑效果增强，摩擦系数逐渐降低。

- **-5°C ~ 0°C（近熔点区）**：水膜增厚，流体润滑比例增加，摩擦系数趋于平稳（约0.06~0.08）。

总体趋势：温度越高，摩擦系数越低。这是因为温度升高促进了冰面水膜的形成，增强了润滑效果。"""

    # Load effect
    if '载荷' in msg_lower or '压力' in msg_lower:
        return """载荷（法向压力）对冰摩擦系数的影响：

1. **压融增强**：载荷增大使接触应力升高，压融效应增强，冰面局部融化加剧，润滑膜增厚。

2. **接触面积增大**：载荷增大使真实接触面积增加，但增幅小于载荷增幅，因此摩擦系数呈小幅下降趋势。

3. **定量关系**：载荷从10N升至200N，摩擦系数约下降15%~20%。

4. **极限效应**：载荷过高时，冰面塑性变形加剧，摩擦系数下降趋势放缓。

这种"载荷越大，摩擦系数越小"的趋势是冰摩擦特有的现象，与常规固体摩擦的Amontons定律（摩擦系数与载荷无关）有显著区别。"""

    # Porosity/roughness
    if '气孔' in msg_lower or '粗糙' in msg_lower or '表面' in msg_lower:
        return """冰面表面状态对摩擦的影响：

**气孔率的影响**：
- 气孔率越高，有效接触面积越小
- 局部应力集中，微切削与碰撞效应增强
- 摩擦系数增大，数据波动更剧烈
- 气孔率30%时，摩擦系数可升高约45%

**粗糙度的影响**：
- 粗糙度增加，界面微凸体啮合作用增强
- 边界润滑占比升高
- 摩擦系数增大，曲线离散性增强
- Ra从1μm升至10μm，摩擦系数升高约18%

实验时建议尽可能选择表面光滑、气孔少的冰面样品，以获得更稳定的数据。"""

    # UHMWPE
    if 'uhmwpe' in msg_lower or '聚乙烯' in msg_lower:
        return """UHMWPE（超高分子量聚乙烯）的摩擦特性：

1. **低摩擦系数**：UHMWPE具有极低的摩擦系数（0.05~0.15），是常用的减摩耐磨材料。

2. **自润滑性**：分子链结构使其具有优良的自润滑性能，无需额外润滑剂。

3. **与冰的匹配性**：UHMWPE与冰的摩擦系数低，化学稳定性好，是冰摩擦实验的理想配对材料。

4. **耐磨性**：极高的耐磨性使其在反复滑动实验中保持稳定的表面状态。

在冰-UHMWPE配对的摩擦实验中，主要磨损发生在冰侧，UHMWPE侧的磨损几乎可以忽略。"""

    # Data quality issues
    if '波动' in msg_lower or '误差' in msg_lower or '准确' in msg_lower:
        return """实验数据波动大的可能原因及改进建议：

**可能原因**：
1. 冰面温度不均匀或未充分稳定
2. 滑动速度不稳定（手推或机械驱动波动）
3. 冰面存在裂缝、气孔等表面缺陷
4. 传感器噪声或安装松动
5. 环境振动干扰
6. 冰面融化-再冻结循环导致的表面状态变化

**改进建议**：
1. 实验前将冰样在目标温度下稳定15-30分钟
2. 使用匀速驱动机构，避免手动操作
3. 筛选表面状态良好的冰面，记录表面特征
4. 提高采样率，增加数据量以平滑随机噪声
5. 开启惯性力修正功能，消除加减速阶段的系统误差
6. 进行多次重复实验，取平均值

冰摩擦系数的合理范围通常在0.04~0.20之间，具体取决于温度、速度和表面状态。"""

    # Generic response
    return """感谢您的提问。作为冰摩擦实验助手，我专注于以下领域：

- 冰摩擦的基本原理与Stribeck曲线特性
- 温度、载荷、速度、表面状态对摩擦系数的影响规律
- 双传感器实验数据处理与分析方法
- UHMWPE-钢与冰的摩擦配副特性
- 实验操作规范与数据质量控制

请提出更具体的问题，我会为您提供专业的解答。您也可以使用预设的快捷提问按钮获取常见问题的答案。"""


def save_message(db: Session, user_id: int, session_id: str, role: str, content: str) -> AIChatRecord:
    """Save a chat message to the database."""
    record = AIChatRecord(
        user_id=user_id,
        session_id=session_id,
        role=role,
        content=content,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_chat_history(db: Session, user_id: int, session_id: str, limit: int = 20) -> List[AIChatRecord]:
    """Get recent chat history for a session."""
    return db.query(AIChatRecord).filter(
        AIChatRecord.user_id == user_id,
        AIChatRecord.session_id == session_id,
    ).order_by(AIChatRecord.create_time.desc()).limit(limit).all()[::-1]


def get_sessions(db: Session, user_id: int) -> List[Dict]:
    """Get list of user's chat sessions with latest message preview."""
    # Get distinct session IDs with latest message time
    from sqlalchemy import func
    sessions = db.query(
        AIChatRecord.session_id,
        func.max(AIChatRecord.create_time).label('last_time'),
        func.count(AIChatRecord.id).label('msg_count'),
    ).filter(
        AIChatRecord.user_id == user_id,
    ).group_by(AIChatRecord.session_id).order_by(
        func.max(AIChatRecord.create_time).desc()
    ).limit(50).all()

    result = []
    for s in sessions:
        # Get first user message as session title
        first_msg = db.query(AIChatRecord).filter(
            AIChatRecord.user_id == user_id,
            AIChatRecord.session_id == s.session_id,
            AIChatRecord.role == 'user',
        ).order_by(AIChatRecord.create_time.asc()).first()

        title = first_msg.content[:30] + '...' if first_msg and len(first_msg.content) > 30 else (
            first_msg.content if first_msg else '新对话'
        )

        result.append({
            'session_id': s.session_id,
            'title': title,
            'msg_count': s.msg_count,
            'last_time': s.last_time.isoformat() if s.last_time else None,
        })

    return result
