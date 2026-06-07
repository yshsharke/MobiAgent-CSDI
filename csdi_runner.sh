#!/usr/bin/env bash
# csdi_runner.sh — MobiAgent runner for OpenHarmony (CSDI branch)
#
# ── 服务端点配置说明 ──────────────────────────────────────────────────────────
#
# 本脚本支持两种方式指定大模型接口：
#
#   方式 A（自建/内网服务，原有方式）
#     --service_ip <host>  --decider_port <p>  --planner_port <p>  --grounder_port <p>
#     脚本内部会将其拼接为 http://<host>:<port>/v1
#
#   方式 B（外部 API 提供商，推荐用于无法访问内网时）
#     --base_url <完整URL>          三个服务共用同一 URL
#     --decider_base_url  <URL>     仅覆盖 decider
#     --grounder_base_url <URL>     仅覆盖 grounder
#     --planner_base_url  <URL>     仅覆盖 planner
#     --decider_model  <name>       指定 decider 使用的模型名
#     --grounder_model <name>       指定 grounder 使用的模型名
#     --planner_model  <name>       指定 planner  使用的模型名
#     --api_key <key>               三个服务共用同一 API Key
#     --decider_api_key  <key>      仅覆盖 decider  的 API Key
#     --grounder_api_key <key>      仅覆盖 grounder 的 API Key
#     --planner_api_key  <key>      仅覆盖 planner  的 API Key
#
# ── API Key 安全提示 ──────────────────────────────────────────────────────────
# 建议通过环境变量传入 Key，避免明文写入脚本：
#   export MOBIAGENT_API_KEY=sk-xxxxxxxx
#   然后在下方使用 ${MOBIAGENT_API_KEY}
#
# =============================================================================


# =============================================================================
# 选项 1：原内网服务（ipads.chat.gpt）
# =============================================================================
# python -m runner.mobiagent.mobiagent \
#   --service_ip ipads.chat.gpt \
#   --api_key    "${MOBIAGENT_API_KEY}" \
#   --planner_port  3006 \
#   --decider_port  3006 \
#   --grounder_port 3006 \
#   --device OpenHarmony \
#   --task_file csdi_task.json


# =============================================================================
# 选项 2：DeepSeek API
#   模型文档：https://platform.deepseek.com/docs
#   推荐模型：deepseek-chat（推理与对话）、deepseek-reasoner（深度推理）
# =============================================================================
# python -m runner.mobiagent.mobiagent \
#   --base_url   https://api.deepseek.com/v1 \
#   --api_key    "${DEEPSEEK_API_KEY}" \
#   --decider_model  deepseek-chat \
#   --grounder_model deepseek-chat \
#   --planner_model  deepseek-chat \
#   --device OpenHarmony \
#   --task_file csdi_task.json


# =============================================================================
# 选项 3：阿里云百炼 / Qwen API
#   模型文档：https://help.aliyun.com/zh/model-studio/
#   推荐模型：qwen-vl-max（多模态）、qwen-max（纯文本）
# =============================================================================
# python -m runner.mobiagent.mobiagent \
#   --base_url   https://dashscope.aliyuncs.com/compatible-mode/v1 \
#   --api_key    "${DASHSCOPE_API_KEY}" \
#   --decider_model  qwen-vl-max \
#   --grounder_model qwen-vl-max \
#   --planner_model  qwen-max \
#   --device OpenHarmony \
#   --task_file csdi_task.json


# =============================================================================
# 选项 4：智谱 AI（GLM）
#   模型文档：https://open.bigmodel.cn/dev/api
#   推荐模型：glm-4v-plus（多模态）、glm-4（纯文本）
# =============================================================================
# python -m runner.mobiagent.mobiagent \
#   --base_url   https://open.bigmodel.cn/api/paas/v4 \
#   --api_key    "${ZHIPU_API_KEY}" \
#   --decider_model  glm-4v-plus \
#   --grounder_model glm-4v-plus \
#   --planner_model  glm-4 \
#   --device OpenHarmony \
#   --task_file csdi_task.json


# =============================================================================
# 选项 5：OpenAI API
#   模型文档：https://platform.openai.com/docs/models
#   推荐模型：gpt-4o（多模态）、gpt-4o-mini（低成本）
# =============================================================================
# python -m runner.mobiagent.mobiagent \
#   --base_url   https://api.openai.com/v1 \
#   --api_key    "${OPENAI_API_KEY}" \
#   --decider_model  gpt-4o \
#   --grounder_model gpt-4o \
#   --planner_model  gpt-4o-mini \
#   --device OpenHarmony \
#   --task_file csdi_task.json


# =============================================================================
# 选项 6：混合配置（不同角色使用不同提供商）
#   例：planner 用低成本文本模型，decider/grounder 用多模态模型
# =============================================================================
# python -m runner.mobiagent.mobiagent \
#   --decider_base_url   https://api.deepseek.com/v1 \
#   --grounder_base_url  https://api.deepseek.com/v1 \
#   --planner_base_url   https://dashscope.aliyuncs.com/compatible-mode/v1 \
#   --decider_api_key    "${DEEPSEEK_API_KEY}" \
#   --grounder_api_key   "${DEEPSEEK_API_KEY}" \
#   --planner_api_key    "${DASHSCOPE_API_KEY}" \
#   --decider_model  deepseek-chat \
#   --grounder_model deepseek-chat \
#   --planner_model  qwen-max \
#   --device OpenHarmony \
#   --task_file csdi_task.json


# =============================================================================
# 当前激活配置（取消注释以下任意一段即可运行）
# =============================================================================

# ── 使用 阿里云 ──
python -m runner.mobiagent.mobiagent \
  --base_url   https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --api_key    "${DASHSCOPE_API_KEY}" \
  --decider_model  qwen-vl-max \
  --grounder_model qwen-vl-max \
  --planner_model  qwen-max \
  --device OpenHarmony \
  --task_file csdi_task.json
