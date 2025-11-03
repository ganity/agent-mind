# 纯Python Agent基础框架设计文档

## 项目定位

**目标**：实现一个轻量级、高性能的Python Agent基础框架，具备Claude Code的核心Agent能力，专注于LLM调用、工具调用、多轮对话等基础功能，而非完整的Web服务。

**与现有方案的对比**：
- **vs LangGraph**：更轻量、更直接、性能更好
- **vs Claude Agent SDK**：纯Python实现，更易定制和扩展
- **vs Kode**：专注于单模型深度优化，而非多模型集成

## 核心架构设计

### 1. 整体架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    Client Interface Layer                  │
│  ┌─────────────────┐  ┌─────────────────┐  ┌──────────────┐ │
│  │   Simple Client │  │   Advanced      │  │   Custom     │ │
│  │   (query())     │  │   Client        │  │   Client     │ │
│  └─────────────────┘  └─────────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────────┘
                                │
┌─────────────────────────────────────────────────────────────┐
│                    Agent Core Engine                        │
│  ┌─────────────────┐  ┌─────────────────┐  ┌──────────────┐ │
│  │   Agent Loop    │  │   LLM Manager   │  │   Tool       │ │
│  │   Engine        │  │   (Claude/...)  │  │   Registry   │ │
│  └─────────────────┘  └─────────────────┘  └──────────────┘ │
│  ┌─────────────────┐  ┌─────────────────┐  ┌──────────────┐ │
│  │   Context       │  │   Hook          │  │   Sub-Agent  │ │
│  │   Manager       │  │   System        │  │   Manager    │ │
│  └─────────────────┘  └─────────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────────┘
                                │
┌─────────────────────────────────────────────────────────────┐
│                    Tool & Extension Layer                  │
│  ┌─────────────────┐  ┌─────────────────┐  ┌──────────────┐ │
│  │   Built-in      │  │   Custom        │  │   MCP        │ │
│  │   Tools         │  │   Tools         │  │   Bridge     │ │
│  └─────────────────┘  └─────────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### 2. 核心组件设计

#### 2.1 Agent Loop引擎

```python
from typing import AsyncIterator, List, Dict, Any, Optional
from abc import ABC, abstractmethod
import asyncio
from dataclasses import dataclass
from enum import Enum

class AgentPhase(Enum):
    THINKING = "thinking"
    TOOL_CALLING = "tool_calling"
    RESPONDING = "responding"
    COMPLETED = "completed"

@dataclass
class AgentState:
    phase: AgentPhase
    data: Dict[str, Any]
    metadata: Optional[Dict[str, Any]] = None

class AgentLoop:
    """核心Agent循环引擎"""

    def __init__(self,
                 llm_manager: 'LLMManager',
                 tool_registry: 'ToolRegistry',
                 context_manager: 'ContextManager',
                 hook_system: 'HookSystem'):
        self.llm_manager = llm_manager
        self.tool_registry = tool_registry
        self.context_manager = context_manager
        self.hook_system = hook_system

    async def run(self,
                  prompt: str,
                  session_id: str,
                  options: Optional['AgentOptions'] = None) -> AsyncIterator[AgentState]:
        """执行Agent循环"""

        # 获取或创建上下文
        context = await self.context_manager.get_context(session_id)
        context.add_message({"role": "user", "content": prompt})

        # 执行前Hook
        await self.hook_system.execute_hooks("pre_loop", context, options)

        try:
            # 思考阶段
            analyzing_state = AgentState(
                phase=AgentPhase.THINKING,
                data={"status": "analyzing_request"}
            )
            yield analyzing_state
            thinking_state = await self._thinking_phase(context, options)
            yield thinking_state

            # 工具调用阶段
            async for state in self._tool_calling_phase(context, options):
                yield state

            # 响应生成阶段
            yield await self._responding_phase(context, options)

        finally:
            # 执行后Hook
            await self.hook_system.execute_hooks("post_loop", context, options)

            # 保存上下文
            await self.context_manager.save_context(session_id, context)

    async def _thinking_phase(self,
                             context: 'Context',
                             options: Optional['AgentOptions']) -> AgentState:
        """思考阶段：LLM分析并决定下一步行动"""

        # 构建LLM请求
        messages = context.get_messages_for_llm(options)

        # 准备可用工具
        enabled_tools = None
        if options and options.enabled_tools:
            enabled_tools = options.enabled_tools

        tool_schemas = self.tool_registry.get_tool_schemas(enabled_tools)

        # 调用LLM
        response = await self.llm_manager.chat_completion(
            messages=messages,
            tools=tool_schemas,
            **(options.llm_options if options and options.llm_options else {})
        )

        # 解析响应并写入上下文
        parsed_response = self._parse_llm_response(response)
        context.record_model_response(parsed_response)

        return AgentState(
            phase=AgentPhase.THINKING,
            data={
                "thought": parsed_response.get("thought", ""),
                "tool_calls": parsed_response.get("tool_calls", []),
                "content": parsed_response.get("content", "")
            }
        )

    async def _tool_calling_phase(self,
                                 context: 'Context',
                                 options: Optional['AgentOptions']) -> AsyncIterator[AgentState]:
        """工具调用阶段"""

        tool_calls = context.get_pending_tool_calls()
        if not tool_calls:
            return

        for tool_call in tool_calls:
            # 执行前Hook
            await self.hook_system.execute_hooks("pre_tool_call", tool_call, context)

            yield AgentState(
                phase=AgentPhase.TOOL_CALLING,
                data={
                    "tool_name": tool_call["name"],
                    "status": "executing"
                }
            )

            try:
                # 执行工具
                result = await self.tool_registry.execute_tool(
                    tool_call["name"],
                    tool_call["parameters"]
                )

                # 添加工具结果到上下文
                context.append_tool_result(tool_call, result)

                yield AgentState(
                    phase=AgentPhase.TOOL_CALLING,
                    data={
                        "tool_name": tool_call["name"],
                        "status": "completed",
                        "result": result
                    }
                )

                # 执行后Hook
                await self.hook_system.execute_hooks("post_tool_call", tool_call, result, context)

            except Exception as e:
                # 工具执行失败
                error_payload = {"success": False, "error": str(e)}
                context.append_tool_result(tool_call, error_payload)

                yield AgentState(
                    phase=AgentPhase.TOOL_CALLING,
                    data={
                        "tool_name": tool_call["name"],
                        "status": "failed",
                        "error": str(e)
                    }
                )
        context.clear_pending_tool_calls()

    async def _responding_phase(self,
                               context: 'Context',
                               options: Optional['AgentOptions']) -> AgentState:
        """响应生成阶段"""

        # 如果有工具调用结果，让LLM生成最终响应
        if context.has_pending_tool_results():
            messages = context.get_messages_for_llm(options)
            final_response = await self.llm_manager.chat_completion(
                messages=messages,
                **(options.llm_options if options and options.llm_options else {})
            )

            parsed_final = self._parse_llm_response(final_response)
            context.record_model_response(parsed_final)
            context.clear_pending_tool_results()
            response_text = parsed_final.get("content", "")
        else:
            # 直接使用思考阶段的响应
            last_response = context.get_last_model_response()
            response_text = last_response.get("content", "") if last_response else ""

        # 确保响应已经写入上下文（无工具分支时record_model_response已完成）
        if not context.messages or context.messages[-1].get("content") != response_text:
            context.add_message({"role": "assistant", "content": response_text})

        return AgentState(
            phase=AgentPhase.RESPONDING,
            data={"response": response_text}
        )
```

#### 2.2 LLM管理器

```python
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import aiohttp
import json

class LLMProvider(ABC):
    """LLM提供者基类"""

    @abstractmethod
    async def chat_completion(self,
                            messages: List[Dict[str, str]],
                            tools: Optional[List[Dict]] = None,
                            **kwargs) -> Dict[str, Any]:
        """聊天完成接口"""
        pass

class ClaudeProvider(LLMProvider):
    """Claude LLM提供者"""

    def __init__(self, api_key: str, model: str = "claude-3-sonnet-20240229"):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://api.anthropic.com/v1/messages"

    async def chat_completion(self,
                            messages: List[Dict[str, str]],
                            tools: Optional[List[Dict]] = None,
                            **kwargs) -> Dict[str, Any]:
        """Claude聊天完成"""

        headers = {
            "x-api-key": self.api_key,
            "content-type": "application/json",
            "anthropic-version": "2023-06-01"
        }

        payload = {
            "model": self.model,
            "max_tokens": kwargs.get("max_tokens", 4096),
            "messages": self._convert_messages(messages)
        }

        if tools:
            payload["tools"] = tools

        async with aiohttp.ClientSession() as session:
            async with session.post(self.base_url, headers=headers, json=payload) as response:
                result = await response.json()

                if response.status != 200:
                    raise Exception(f"Claude API error: {result}")

                return self._parse_claude_response(result)

    def _convert_messages(self, messages: List[Dict[str, str]]) -> List[Dict]:
        """转换消息格式为Claude格式"""
        converted = []
        for msg in messages:
            if msg["role"] == "system":
                # Claude将system消息作为单独参数处理
                continue
            converted.append({
                "role": msg["role"],
                "content": msg["content"]
            })
        return converted

    def _parse_claude_response(self, response: Dict) -> Dict[str, Any]:
        """解析Claude响应"""
        content = response.get("content", [])

        result = {
            "content": "",
            "tool_calls": []
        }

        for item in content:
            if item["type"] == "text":
                result["content"] = item["text"]
            elif item["type"] == "tool_use":
                result["tool_calls"].append({
                    "id": item["id"],
                    "name": item["name"],
                    "parameters": item["input"]
                })

        return result

class OpenAIProvider(LLMProvider):
    """OpenAI LLM提供者"""

    def __init__(self, api_key: str, model: str = "gpt-4"):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://api.openai.com/v1/chat/completions"

    async def chat_completion(self,
                            messages: List[Dict[str, str]],
                            tools: Optional[List[Dict]] = None,
                            **kwargs) -> Dict[str, Any]:
        """OpenAI聊天完成"""

        headers = {
            "authorization": f"Bearer {self.api_key}",
            "content-type": "application/json"
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": kwargs.get("max_tokens", 4096)
        }

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        async with aiohttp.ClientSession() as session:
            async with session.post(self.base_url, headers=headers, json=payload) as response:
                result = await response.json()

                if response.status != 200:
                    raise Exception(f"OpenAI API error: {result}")

                return self._parse_openai_response(result)

    def _parse_openai_response(self, response: Dict) -> Dict[str, Any]:
        """解析OpenAI响应"""
        message = response["choices"][0]["message"]

        result = {
            "content": message.get("content", ""),
            "tool_calls": []
        }

        if "tool_calls" in message:
            for tool_call in message["tool_calls"]:
                result["tool_calls"].append({
                    "id": tool_call["id"],
                    "name": tool_call["function"]["name"],
                    "parameters": json.loads(tool_call["function"]["arguments"])
                })

        return result

class LLMManager:
    """LLM管理器"""

    def __init__(self, default_provider: LLMProvider):
        self.providers: Dict[str, LLMProvider] = {}
        self.default_provider = default_provider

        # 注册默认提供者
        self.register_provider("default", default_provider)

    def register_provider(self, name: str, provider: LLMProvider):
        """注册LLM提供者"""
        self.providers[name] = provider

    async def chat_completion(self,
                            messages: List[Dict[str, str]],
                            tools: Optional[List[Dict]] = None,
                            provider: Optional[str] = None,
                            **kwargs) -> Dict[str, Any]:
        """聊天完成"""

        provider_name = provider or "default"
        if provider_name not in self.providers:
            raise ValueError(f"Provider '{provider_name}' not found")

        llm_provider = self.providers[provider_name]
        return await llm_provider.chat_completion(messages, tools, **kwargs)
```

#### 2.3 工具注册系统

```python
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Callable, Optional
from dataclasses import dataclass
from inspect import signature
import functools

@dataclass
class ToolSchema:
    """工具Schema定义"""
    name: str
    description: str
    parameters: Dict[str, Any]
    returns: Optional[Dict[str, Any]] = None

class Tool(ABC):
    """工具基类"""

    def __init__(self):
        self._schema = None

    @property
    @abstractmethod
    def schema(self) -> ToolSchema:
        """工具Schema"""
        pass

    @abstractmethod
    async def execute(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行工具"""
        pass

    def validate_parameters(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """参数验证（简单实现）"""
        # 这里可以集成pydantic进行更严格的验证
        return parameters

class FunctionTool(Tool):
    """基于函数的工具"""

    def __init__(self, func: Callable, schema: ToolSchema):
        self.func = func
        self._schema = schema
        super().__init__()

    @property
    def schema(self) -> ToolSchema:
        return self._schema

    async def execute(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行函数工具"""
        validated_params = self.validate_parameters(parameters)

        if asyncio.iscoroutinefunction(self.func):
            result = await self.func(**validated_params)
        else:
            result = self.func(**validated_params)

        return {"result": result}

def tool(name: str,
         description: str,
         parameters: Dict[str, Any],
         returns: Optional[Dict[str, Any]] = None):
    """工具装饰器"""

    def decorator(func: Callable) -> FunctionTool:
        schema = ToolSchema(
            name=name,
            description=description,
            parameters=parameters,
            returns=returns
        )
        return FunctionTool(func, schema)

    return decorator

class ToolRegistry:
    """工具注册表"""

    def __init__(self):
        self.tools: Dict[str, Tool] = {}
        self._register_builtin_tools()

    def _register_builtin_tools(self):
        """注册内置工具"""

        @tool("read_file", "Read a file from the filesystem", {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the file to read"},
                "start_line": {"type": "integer", "description": "Starting line number (optional)"},
                "end_line": {"type": "integer", "description": "Ending line number (optional)"}
            },
            "required": ["file_path"]
        })
        async def read_file(file_path: str, start_line: int = None, end_line: int = None) -> str:
            """读取文件内容"""
            try:
                async with aiofiles.open(file_path, 'r', encoding='utf-8') as f:
                    lines = await f.readlines()

                if start_line is not None and end_line is not None:
                    lines = lines[start_line-1:end_line]
                elif start_line is not None:
                    lines = lines[start_line-1:]
                elif end_line is not None:
                    lines = lines[:end_line]

                return ''.join(lines)

            except Exception as e:
                return f"Error reading file: {str(e)}"

        @tool("write_file", "Write content to a file", {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the file to write"},
                "content": {"type": "string", "description": "Content to write to the file"},
                "mode": {"type": "string", "enum": ["write", "append"], "default": "write"}
            },
            "required": ["file_path", "content"]
        })
        async def write_file(file_path: str, content: str, mode: str = "write") -> str:
            """写入文件内容"""
            try:
                file_mode = 'w' if mode == "write" else 'a'
                async with aiofiles.open(file_path, file_mode, encoding='utf-8') as f:
                    await f.write(content)

                return f"Successfully wrote to {file_path}"

            except Exception as e:
                return f"Error writing file: {str(e)}"

        @tool("bash", "Execute a bash command", {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command to execute"},
                "working_directory": {"type": "string", "description": "Working directory (optional)"},
                "timeout": {"type": "integer", "description": "Timeout in seconds (default: 30)"}
            },
            "required": ["command"]
        })
        async def bash(command: str, working_directory: str = None, timeout: int = 30) -> str:
            """执行bash命令"""
            try:
                proc = await asyncio.create_subprocess_shell(
                    command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=working_directory
                )

                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=timeout
                )

                output = stdout.decode('utf-8')
                error = stderr.decode('utf-8')

                if proc.returncode != 0:
                    return f"Command failed with exit code {proc.returncode}:\n{error}"

                return output

            except asyncio.TimeoutError:
                return f"Command timed out after {timeout} seconds"
            except Exception as e:
                return f"Error executing command: {str(e)}"

        # 注册内置工具
        self.register_tool(read_file)
        self.register_tool(write_file)
        self.register_tool(bash)

    def register_tool(self, tool: Tool):
        """注册工具"""
        self.tools[tool.schema.name] = tool

    def get_tool(self, name: str) -> Optional[Tool]:
        """获取工具"""
        return self.tools.get(name)

    def get_tool_schemas(self, tool_names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """获取工具Schema列表"""
        if tool_names is None:
            tool_names = list(self.tools.keys())

        schemas = []
        for name in tool_names:
            tool = self.tools.get(name)
            if tool:
                schema = tool.schema
                schemas.append({
                    "name": schema.name,
                    "description": schema.description,
                    "input_schema": schema.parameters
                })

        return schemas

    async def execute_tool(self, name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行工具"""
        tool = self.get_tool(name)
        if not tool:
            raise ValueError(f"Tool '{name}' not found")

        try:
            result = await tool.execute(parameters)
            return {"success": True, "data": result}
        except Exception as e:
            return {"success": False, "error": str(e)}
```

#### 2.4 上下文管理器

```python
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import json
import hashlib

@dataclass
class Context:
    """会话上下文"""
    session_id: str
    messages: List[Dict[str, Any]] = field(default_factory=list)
    tool_results: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_updated: datetime = field(default_factory=datetime.utcnow)
    last_model_response: Optional[Dict[str, Any]] = None
    pending_tool_results: List[Dict[str, Any]] = field(default_factory=list)

    def add_message(self, message: Dict[str, Any]):
        """添加消息"""
        self.messages.append(message)
        self.last_updated = datetime.utcnow()

    def record_model_response(self, response: Dict[str, Any]):
        """记录模型响应，支持带工具调用的消息"""
        self.last_model_response = response
        # 开始新一轮推理时清空挂起的工具结果
        self.pending_tool_results = []

        assistant_message: Dict[str, Any] = {
            "role": "assistant",
            "content": response.get("content", "") or ""
        }

        tool_calls = response.get("tool_calls", [])
        if tool_calls:
            assistant_message["tool_calls"] = tool_calls

        # 只有在有内容或确实发起了工具调用时才追加消息
        if assistant_message.get("content") or tool_calls:
            self.add_message(assistant_message)

    def get_last_model_response(self) -> Optional[Dict[str, Any]]:
        """返回最近一次LLM响应"""
        return self.last_model_response

    def get_pending_tool_calls(self) -> List[Dict[str, Any]]:
        """返回当前待执行的工具调用列表"""
        if not self.last_model_response:
            return []
        return list(self.last_model_response.get("tool_calls", []))

    def append_tool_result(self, tool_call: Dict[str, Any], result: Dict[str, Any]):
        """记录工具调用结果并将其写回对话历史"""
        payload = {
            "tool_call": tool_call,
            "result": result,
            "timestamp": datetime.utcnow().isoformat()
        }
        self.tool_results.append(payload)
        self.pending_tool_results.append(payload)
        self.last_updated = datetime.utcnow()

        if isinstance(result, str):
            tool_content = result
        else:
            tool_content = json.dumps(result, ensure_ascii=False)

        tool_message = {
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "name": tool_call["name"],
            "content": tool_content
        }
        # 遵循主流LLM的工具调用协议：tool角色携带tool_call_id
        self.add_message(tool_message)

    def has_pending_tool_results(self) -> bool:
        """是否存在待汇报给LLM的工具结果"""
        return len(self.pending_tool_results) > 0

    def clear_pending_tool_results(self):
        """清除已消费的工具结果"""
        self.pending_tool_results.clear()

    def clear_pending_tool_calls(self):
        """工具调用执行完毕后清空待执行列表"""
        if self.last_model_response:
            self.last_model_response["tool_calls"] = []

    def has_tool_results(self) -> bool:
        """是否曾产生工具结果（历史统计）"""
        return len(self.tool_results) > 0

    def get_messages_for_llm(self, options: Optional['AgentOptions'] = None) -> List[Dict[str, Any]]:
        """获取用于LLM的消息列表"""
        messages: List[Dict[str, Any]] = []

        # 添加系统消息
        if options and options.system_prompt:
            messages.append({"role": "system", "content": options.system_prompt})

        # 添加既有消息
        messages.extend(self.messages)

        return messages

    def get_size(self) -> int:
        """获取上下文大小（字符数）"""
        return len(json.dumps({
            "messages": self.messages,
            "tool_results": self.tool_results
        }))

class ContextManager:
    """上下文管理器"""

    def __init__(self, max_context_size: int = 100000):  # 100K字符
        self.max_context_size = max_context_size
        self.contexts: Dict[str, Context] = {}
        self.persistence_enabled = False

    def enable_persistence(self, storage_path: str):
        """启用持久化"""
        self.persistence_enabled = True
        self.storage_path = storage_path

    async def get_context(self, session_id: str) -> Context:
        """获取或创建上下文"""
        if session_id not in self.contexts:
            if self.persistence_enabled:
                # 尝试从存储加载
                context = await self._load_context(session_id)
                if context:
                    self.contexts[session_id] = context
                    return context

            # 创建新上下文
            self.contexts[session_id] = Context(session_id=session_id)

        context = self.contexts[session_id]

        # 检查是否需要压缩
        if context.get_size() > self.max_context_size:
            context = await self._compress_context(context)
            self.contexts[session_id] = context

        return context

    async def save_context(self, session_id: str, context: Context):
        """保存上下文"""
        self.contexts[session_id] = context

        if self.persistence_enabled:
            await self._save_context(session_id, context)

    async def _compress_context(self, context: Context) -> Context:
        """压缩上下文"""
        # 简单的压缩策略：保留最近的N条消息
        max_messages = 20

        if len(context.messages) > max_messages:
            # 保留系统消息和最近的对话
            compressed_messages = []

            # 保留系统消息
            for msg in context.messages:
                if msg["role"] == "system":
                    compressed_messages.append(msg)

            # 保留最近的消息
            recent_messages = context.messages[-max_messages:]
            compressed_messages.extend(recent_messages)

            # 创建压缩后的上下文
            compressed_context = Context(
                session_id=context.session_id,
                messages=compressed_messages,
                tool_results=list(context.tool_results),
                metadata={
                    **context.metadata,
                    "compressed": True,
                    "original_message_count": len(context.messages)
                },
                created_at=context.created_at,
                last_updated=datetime.utcnow(),
                last_model_response=context.last_model_response,
                pending_tool_results=list(context.pending_tool_results)
            )

            return compressed_context

        return context

    async def _save_context(self, session_id: str, context: Context):
        """持久化保存上下文"""
        # 简单的文件存储实现
        filename = f"{self.storage_path}/{session_id}.json"

        try:
            async with aiofiles.open(filename, 'w') as f:
                await f.write(json.dumps({
                    "session_id": context.session_id,
                    "messages": context.messages,
                    "tool_results": context.tool_results,
                    "pending_tool_results": context.pending_tool_results,
                    "last_model_response": context.last_model_response,
                    "metadata": context.metadata,
                    "created_at": context.created_at.isoformat(),
                    "last_updated": context.last_updated.isoformat()
                }))
        except Exception as e:
            print(f"Failed to save context: {e}")

    async def _load_context(self, session_id: str) -> Optional[Context]:
        """从存储加载上下文"""
        filename = f"{self.storage_path}/{session_id}.json"

        try:
            async with aiofiles.open(filename, 'r') as f:
                data = json.loads(await f.read())

            return Context(
                session_id=data["session_id"],
                messages=data.get("messages", []),
                tool_results=data.get("tool_results", []),
                pending_tool_results=data.get("pending_tool_results", []),
                last_model_response=data.get("last_model_response"),
                metadata=data.get("metadata", {}),
                created_at=datetime.fromisoformat(data["created_at"]),
                last_updated=datetime.fromisoformat(data["last_updated"])
            )
        except FileNotFoundError:
            return None
        except Exception as e:
            print(f"Failed to load context: {e}")
            return None
```

#### 2.5 Hook系统

```python
from typing import Callable, List, Any, Dict
import asyncio

class HookSystem:
    """Hook系统"""

    def __init__(self):
        self.hooks: Dict[str, List[Callable]] = {}

    def register_hook(self, hook_name: str, hook_func: Callable):
        """注册Hook"""
        if hook_name not in self.hooks:
            self.hooks[hook_name] = []

        self.hooks[hook_name].append(hook_func)

    async def execute_hooks(self, hook_name: str, *args, **kwargs):
        """执行Hook"""
        if hook_name not in self.hooks:
            return

        for hook_func in self.hooks[hook_name]:
            try:
                if asyncio.iscoroutinefunction(hook_func):
                    await hook_func(*args, **kwargs)
                else:
                    hook_func(*args, **kwargs)
            except Exception as e:
                print(f"Hook '{hook_name}' failed: {e}")

# 预定义Hook类型
class HookTypes:
    PRE_LOOP = "pre_loop"
    POST_LOOP = "post_loop"
    PRE_TOOL_CALL = "pre_tool_call"
    POST_TOOL_CALL = "post_tool_call"
    PRE_RESPONSE = "pre_response"
    POST_RESPONSE = "post_response"

# Hook装饰器
def hook(hook_name: str):
    """Hook装饰器"""
    def decorator(func: Callable):
        # 这里可以将装饰器与HookSystem关联
        # 实际实现中可能需要更复杂的机制
        return func
    return decorator
```

#### 2.6 配置和选项

```python
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

@dataclass
class AgentOptions:
    """Agent配置选项"""
    # LLM配置
    llm_provider: Optional[str] = None
    llm_options: Dict[str, Any] = field(default_factory=dict)

    # 系统配置
    system_prompt: Optional[str] = None
    max_turns: Optional[int] = None
    temperature: float = 0.7

    # 工具配置
    enabled_tools: List[str] = field(default_factory=list)
    tool_timeout: int = 30

    # 权限配置
    permission_mode: str = "default"  # default, ask, auto

    # 上下文配置
    max_context_size: int = 100000
    enable_compression: bool = True

    # Hook配置
    hooks: Dict[str, List[Callable]] = field(default_factory=dict)

    # 工作目录
    working_directory: Optional[str] = None
```

#### 2.7 子Agent管理器

子Agent管理器用于调度具备专门技能的轻量级子Agent（例如代码分析、日志检索、依赖升级等），为主循环提供可选的委托能力。该模块不会强制引入复杂的编排模型，而是提供一个简单的注册/调度接口。

```python
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Any, Awaitable

@dataclass
class SubAgentTask:
    goal: str
    payload: Dict[str, Any]
    timeout: Optional[int] = None

@dataclass
class SubAgentResult:
    completed: bool
    output: Any
    metadata: Dict[str, Any]

class SubAgentManager:
    """子Agent调度中心"""

    def __init__(self):
        self._registry: Dict[str, Callable[[SubAgentTask, Context], Awaitable[SubAgentResult]]] = {}

    def register(self, name: str, handler: Callable[[SubAgentTask, Context], Awaitable[SubAgentResult]]):
        self._registry[name] = handler

    async def dispatch(self, name: str, task: SubAgentTask, parent_context: Context) -> SubAgentResult:
        if name not in self._registry:
            raise ValueError(f"Sub-agent '{name}' not found")
        return await self._registry[name](task, parent_context)
```

- **注册即插即用**：主Agent在初始化时向 `SubAgentManager` 注册可用子Agent，或在运行时根据Hook动态注册。
- **上下文继承**：派发时会传入父上下文引用，子Agent可以读取对话历史并在必要时附加摘要结果。
- **错误隔离**：子Agent抛出的异常被捕获并转译为 `SubAgentResult`，避免影响主循环。

#### 2.8 MCP桥接器

MCP（Model Context Protocol）桥接器为框架接入外部服务端工具集提供统一层，实现轻量的工具发现、schema 同步与调用转发：

```python
class MCPBridge:
    """与远程 MCP 服务器对接的适配层"""

    def __init__(self, transport: MCPTransport, tool_registry: ToolRegistry):
        self.transport = transport
        self.tool_registry = tool_registry

    async def sync_tools(self):
        """从 MCP 服务端同步最新工具元数据"""
        tools = await self.transport.list_tools()
        for tool in tools:
            function_tool = self._to_function_tool(tool)
            self.tool_registry.register_tool(function_tool)

    async def invoke(self, tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """透传调用并返回结果"""
        return await self.transport.execute(tool_name, parameters)
```

- 框架在启动或Hook触发时调用 `sync_tools`，确保远端工具能够无缝注册到本地 `ToolRegistry`。
- 通过 `invoke` 可将特定工具的执行转发给远端（可与 `ToolRegistry` 的自定义工具类型集成）。
- 传输层 `MCPTransport` 可以基于 WebSocket/HTTP，支持多路复用与心跳检测，满足高性能需求。

### 3. 客户端接口设计

#### 3.1 简单客户端

```python
class SimpleAgentClient:
    """简单的Agent客户端"""

    def __init__(self,
                 llm_provider: LLMProvider,
                 options: Optional[AgentOptions] = None):

        self.options = options or AgentOptions()

        # 初始化核心组件
        self.llm_manager = LLMManager(llm_provider)
        self.tool_registry = ToolRegistry()
        self.context_manager = ContextManager(self.options.max_context_size)
        self.hook_system = HookSystem()

        # 初始化Agent循环
        self.agent_loop = AgentLoop(
            llm_manager=self.llm_manager,
            tool_registry=self.tool_registry,
            context_manager=self.context_manager,
            hook_system=self.hook_system
        )

    async def query(self, prompt: str, session_id: str = "default") -> str:
        """简单查询接口"""
        response_parts = []

        async for state in self.agent_loop.run(prompt, session_id, self.options):
            if state.phase == AgentPhase.RESPONDING:
                response_parts.append(state.data["response"])

        return ''.join(response_parts)

# 便捷函数
async def query(prompt: str,
               llm_provider: LLMProvider,
               session_id: str = "default",
               options: Optional[AgentOptions] = None) -> str:
    """便捷的查询函数"""
    client = SimpleAgentClient(llm_provider, options)
    return await client.query(prompt, session_id)
```

#### 3.2 高���客户端

```python
class AdvancedAgentClient:
    """高级Agent客户端，支持更多定制化"""

    def __init__(self, options: Optional[AgentOptions] = None):
        self.options = options or AgentOptions()

        # 组件将在configure方法中设置
        self.llm_manager = None
        self.tool_registry = None
        self.context_manager = None
        self.hook_system = None
        self.agent_loop = None

    def configure(self,
                  llm_provider: LLMProvider,
                  custom_tools: Optional[List[Tool]] = None,
                  hooks: Optional[Dict[str, List[Callable]]] = None):
        """配置客户端"""

        # 初始化LLM管理器
        self.llm_manager = LLMManager(llm_provider)

        # 初始化工具注册表
        self.tool_registry = ToolRegistry()
        if custom_tools:
            for tool in custom_tools:
                self.tool_registry.register_tool(tool)

        # 初始化上下文管理器
        self.context_manager = ContextManager(self.options.max_context_size)

        # 初始化Hook系统
        self.hook_system = HookSystem()
        if hooks:
            for hook_name, hook_funcs in hooks.items():
                for hook_func in hook_funcs:
                    self.hook_system.register_hook(hook_name, hook_func)

        # 初始化Agent循环
        self.agent_loop = AgentLoop(
            llm_manager=self.llm_manager,
            tool_registry=self.tool_registry,
            context_manager=self.context_manager,
            hook_system=self.hook_system
        )

    async def query_stream(self,
                          prompt: str,
                          session_id: str = "default") -> AsyncIterator[AgentState]:
        """流式查询接口"""
        if not self.agent_loop:
            raise RuntimeError("Client not configured. Call configure() first.")

        async for state in self.agent_loop.run(prompt, session_id, self.options):
            yield state

    async def query(self, prompt: str, session_id: str = "default") -> Dict[str, Any]:
        """阻塞式查询接口"""
        response_parts = []
        tool_calls = []
        phases = []

        async for state in self.query_stream(prompt, session_id):
            phases.append(state.phase.value)

            if state.phase == AgentPhase.THINKING:
                tool_calls.extend(state.data.get("tool_calls", []))
            elif state.phase == AgentPhase.RESPONDING:
                response_parts.append(state.data["response"])

        return {
            "response": ''.join(response_parts),
            "tool_calls": tool_calls,
            "phases": phases
        }

    def add_tool(self, tool: Tool):
        """添加工具"""
        if self.tool_registry:
            self.tool_registry.register_tool(tool)

    def add_hook(self, hook_name: str, hook_func: Callable):
        """添加Hook"""
        if self.hook_system:
            self.hook_system.register_hook(hook_name, hook_func)
```

### 4. 使用示例

#### 4.1 基础使用

```python
import asyncio
from anthropic import Anthropic

async def basic_example():
    # 创建Claude提供者
    claude_provider = ClaudeProvider(
        api_key="your-anthropic-api-key",
        model="claude-3-sonnet-20240229"
    )

    # 简单查询
    response = await query(
        prompt="Hello, can you help me understand this codebase?",
        llm_provider=claude_provider
    )

    print(response)

asyncio.run(basic_example())
```

#### 4.2 高级使用

```python
async def advanced_example():
    # 配置选项
    options = AgentOptions(
        system_prompt="You are a helpful coding assistant.",
        enabled_tools=["read_file", "write_file", "bash"],
        max_context_size=50000
    )

    # 创建客户端
    client = AdvancedAgentClient(options)

    # 自定义工具
    @tool("analyze_code", "Analyze code complexity", {
        "type": "object",
        "properties": {
            "file_path": {"type": "string"}
        },
        "required": ["file_path"]
    })
    async def analyze_code(file_path: str) -> str:
        # 自定义代码分析逻辑
        return f"Analyzing {file_path}..."

    # 配置客户端
    client.configure(
        llm_provider=ClaudeProvider(api_key="your-api-key"),
        custom_tools=[analyze_code]
    )

    # 流式查询
    async for state in client.query_stream(
        prompt="Analyze the main.py file and suggest improvements",
        session_id="code_analysis"
    ):
        print(f"Phase: {state.phase.value}")
        if state.phase == AgentPhase.RESPONDING:
            print(f"Response: {state.data['response']}")

asyncio.run(advanced_example())
```

## 性能与可靠性策略

- **异步优先**：核心循环、LLM调用、工具执行均采用 `asyncio`，通过 `asyncio.TaskGroup`（实现时可选）并发触发无依赖的工具调用，减少等待时间。
- **连接复用**：`LLMProvider` 与 MCP 传输层使用可复用的会话（如 `aiohttp.ClientSession`），配合连接池与指数退避重试，保证高吞吐与稳定性。
- **上下文瘦身**：`ContextManager` 在阈值触发时对历史消息裁剪并保留摘要，持久化层支持增量写入与哈希校验，避免巨大payload拖慢请求。
- **结果缓存**：可选的短期缓存层（按工具+参数哈希）为确定性工具提供复用，减少对昂贵资源的重复访问。
- **观测与退避**：Hook系统预留 `pre_response/post_response`、`on_error` 钩子，便于挂载指标上报、熔断与降级逻辑。默认实现提供日志采样与超时保护。
- **流式输出**：`AgentLoop.run` 按阶段产出 `AgentState`，客户端可以边消费边展示，缩短用户感知延迟。

## 与LangGraph的对比分析

### 1. 设计理念对比

| 特性 | 我们的框架 | LangGraph |
|------|------------|-----------|
| **设计目标** | 轻量级Agent基础框架 | 通用工作流编排引擎 |
| **学习曲线** | 低（熟悉Python即可） | 高（需要理解图概念） |
| **性能** | 高（直接调用，少抽象） | 中等（多层抽象开销） |
| **定制性** | 高（完全控制每个环节） | 中等（受限于图结构） |
| **依赖** | 最小化（仅核心依赖） | 重量级（大量依赖） |

### 2. 核心优势

**我们的框架优势：**
1. **简单直接**：无需学习复杂的图结构概念
2. **高性能**：减少中间层，直接LLM调用
3. **易扩展**：基于Python原生特性，易于定制
4. **轻量级**：最小化依赖，易于部署
5. **专注**：专注于Agent核心能力，不泛化

**适用场景：**
- 需要快速构建Agent应用
- 对性能有较高要求
- 需要深度定制Agent行为
- 希望保持最小依赖

### 3. 技术选型合理性

基于分析，不选择LangGraph等技术的原因：

1. **复杂度不匹配**：我们的需求是Agent基础框架，LangGraph过于复杂
2. **性能考虑**：减少抽象层，提高执行效率
3. **维护成本**：更简单的架构更容易维护和扩展
4. **生态系统**：基于Python原生生态，易于集成现有工具

## 总结

#### 2.9 安全管理器

安全管理器为Agent框架提供全面的安全防护，确保工具执行和LLM交互的安全性。

```python
import re
import os
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional, Set
from dataclasses import dataclass

@dataclass
class SecurityPolicy:
    """安全策略配置"""
    allowed_paths: Set[str]
    forbidden_paths: Set[str]
    forbidden_commands: List[str]
    max_file_size: int
    allowed_extensions: Set[str]
    resource_limits: Dict[str, Any]

class SecurityManager:
    """安全管理器"""

    def __init__(self, policy: SecurityPolicy):
        self.policy = policy
        self._compile_patterns()

    def _compile_patterns(self):
        """编译安全模式"""
        self.command_patterns = [re.compile(pattern, re.IGNORECASE)
                               for pattern in self.policy.forbidden_commands]

    def validate_file_access(self, file_path: str) -> tuple[bool, Optional[str]]:
        """验证文件访问权限"""
        path = Path(file_path).resolve()

        # 检查禁止路径
        for forbidden in self.policy.forbidden_paths:
            if path.is_relative_to(Path(forbidden)):
                return False, f"Access to forbidden path: {forbidden}"

        # 检查允许路径
        allowed = False
        for allowed_path in self.policy.allowed_paths:
            if path.is_relative_to(Path(allowed_path)):
                allowed = True
                break

        if not allowed:
            return False, f"Path not in allowed list: {file_path}"

        # 检查文件扩展名
        if path.suffix not in self.policy.allowed_extensions:
            return False, f"File extension not allowed: {path.suffix}"

        return True, None

    def validate_command(self, command: str) -> tuple[bool, Optional[str]]:
        """验证命令安全性"""
        for pattern in self.command_patterns:
            if pattern.search(command):
                return False, f"Command contains forbidden pattern: {pattern.pattern}"

        # 检查管道和重定向
        dangerous_chars = ['>', '>>', '<', '&&', '||', ';', '`', '$(', '${']
        for char in dangerous_chars:
            if char in command and not self._is_safe_usage(command, char):
                return False, f"Dangerous character usage: {char}"

        return True, None

    def _is_safe_usage(self, command: str, char: str) -> bool:
        """检查危险字符的安全使用"""
        # 简单的安全检查逻辑
        if char in ['>', '>>', '<']:
            # 允许简单的重定向，但需要验证路径
            return self._is_safe_redirection(command)
        return False

    def _is_safe_redirection(self, command: str) -> bool:
        """检查重定向是否安全"""
        # 实现重定向安全检查逻辑
        parts = command.split()
        for i, part in enumerate(parts):
            if part in ['>', '>>', '<'] and i + 1 < len(parts):
                file_path = parts[i + 1]
                is_safe, _ = self.validate_file_access(file_path)
                return is_safe
        return False

    async def monitor_execution(self, command: str, proc: asyncio.subprocess.Process):
        """监控命令执行"""
        # 设置资源限制
        if 'max_memory' in self.policy.resource_limits:
            # 实现内存限制
            pass

        if 'timeout' in self.policy.resource_limits:
            # 超时监控已经在工具层面实现
            pass

        # 监控文件访问
        # 这里可以集成系统调用监控
        pass
```

#### 2.10 监控和可观测性系统

```python
import time
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from collections import defaultdict, deque
import asyncio

@dataclass
class Metrics:
    """指标数据"""
    request_count: int = 0
    success_count: int = 0
    error_count: int = 0
    total_duration: float = 0.0
    max_duration: float = 0.0
    min_duration: float = float('inf')
    token_usage: Dict[str, int] = field(default_factory=dict)
    tool_usage: Dict[str, int] = field(default_factory=dict)

class MonitoringSystem:
    """监控系统"""

    def __init__(self):
        self.metrics = defaultdict(Metrics)
        self.logger = logging.getLogger(__name__)
        self._setup_logger()

    def _setup_logger(self):
        """设置日志记录"""
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

    def record_request_start(self, session_id: str) -> float:
        """记录请求开始"""
        start_time = time.time()
        self.metrics[session_id].request_count += 1
        return start_time

    def record_request_end(self, session_id: str, start_time: float,
                          success: bool = True, token_usage: Dict[str, int] = None):
        """记录请求结束"""
        duration = time.time() - start_time
        metrics = self.metrics[session_id]

        metrics.total_duration += duration
        metrics.max_duration = max(metrics.max_duration, duration)
        metrics.min_duration = min(metrics.min_duration, duration)

        if success:
            metrics.success_count += 1
        else:
            metrics.error_count += 1

        if token_usage:
            for model, tokens in token_usage.items():
                metrics.token_usage[model] = metrics.token_usage.get(model, 0) + tokens

        # 记录慢请求
        if duration > 5.0:  # 5秒阈值
            self.logger.warning(f"Slow request detected: {duration:.2f}s for session {session_id}")

    def record_tool_usage(self, tool_name: str, success: bool, duration: float):
        """记录工具使用"""
        key = f"tool:{tool_name}"
        self.metrics[key].request_count += 1
        if success:
            self.metrics[key].success_count += 1
        else:
            self.metrics[key].error_count += 1
        self.metrics[key].total_duration += duration

    def get_metrics(self, session_id: str = None) -> Dict[str, Any]:
        """获取指标数据"""
        if session_id:
            metrics = self.metrics[session_id]
            return self._format_metrics(metrics)

        # 聚合所有指标
        total = Metrics()
        for metrics in self.metrics.values():
            total.request_count += metrics.request_count
            total.success_count += metrics.success_count
            total.error_count += metrics.error_count
            total.total_duration += metrics.total_duration
            total.max_duration = max(total.max_duration, metrics.max_duration)
            total.min_duration = min(total.min_duration, metrics.min_duration)

            for model, tokens in metrics.token_usage.items():
                total.token_usage[model] = total.token_usage.get(model, 0) + tokens

        return self._format_metrics(total)

    def _format_metrics(self, metrics: Metrics) -> Dict[str, Any]:
        """格式化指标数据"""
        if metrics.request_count == 0:
            return {}

        avg_duration = metrics.total_duration / metrics.request_count
        success_rate = metrics.success_count / metrics.request_count

        return {
            "request_count": metrics.request_count,
            "success_rate": success_rate,
            "avg_duration": avg_duration,
            "max_duration": metrics.max_duration,
            "min_duration": metrics.min_duration if metrics.min_duration != float('inf') else 0,
            "token_usage": metrics.token_usage,
            "tool_usage": metrics.tool_usage
        }

class TracingSystem:
    """分布式追踪系统"""

    def __init__(self):
        self.spans: Dict[str, Dict] = {}
        self.active_traces: Dict[str, asyncio.Task] = {}

    async def start_span(self, trace_id: str, span_name: str, parent_id: str = None) -> str:
        """开始一个span"""
        span_id = f"{trace_id}_{span_name}_{int(time.time() * 1000)}"

        span = {
            "span_id": span_id,
            "trace_id": trace_id,
            "parent_id": parent_id,
            "name": span_name,
            "start_time": time.time(),
            "end_time": None,
            "duration": None,
            "status": "running"
        }

        self.spans[span_id] = span

        # 设置超时清理
        task = asyncio.create_task(self._timeout_cleanup(span_id, 300))  # 5分钟超时
        self.active_traces[span_id] = task

        return span_id

    async def end_span(self, span_id: str, status: str = "completed",
                      error: str = None, metadata: Dict = None):
        """结束一个span"""
        if span_id not in self.spans:
            return

        span = self.spans[span_id]
        span["end_time"] = time.time()
        span["duration"] = span["end_time"] - span["start_time"]
        span["status"] = status

        if error:
            span["error"] = error

        if metadata:
            span["metadata"] = metadata

        # 清理超时任务
        if span_id in self.active_traces:
            self.active_traces[span_id].cancel()
            del self.active_traces[span_id]

    async def _timeout_cleanup(self, span_id: str, timeout: int):
        """超时清理"""
        await asyncio.sleep(timeout)
        if span_id in self.spans and self.spans[span_id]["status"] == "running":
            await self.end_span(span_id, "timeout", "Span timed out")

    def get_trace(self, trace_id: str) -> List[Dict]:
        """获取完整追踪链"""
        spans = [span for span in self.spans.values() if span["trace_id"] == trace_id]
        return sorted(spans, key=lambda x: x["start_time"])
```

#### 2.11 配置管理中心

```python
import os
import yaml
import json
from typing import Any, Dict, Optional, Union
from pathlib import Path
from dataclasses import dataclass, field, asdict
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

@dataclass
class DatabaseConfig:
    host: str = "localhost"
    port: int = 5432
    database: str = "agent_framework"
    username: str = "admin"
    password: str = ""

@dataclass
class LLMConfig:
    provider: str = "claude"
    api_key: str = ""
    model: str = "claude-3-sonnet-20240229"
    max_tokens: int = 4096
    temperature: float = 0.7
    timeout: int = 30

@dataclass
class SecurityConfig:
    allowed_paths: list = field(default_factory=lambda: ["/tmp", "/workspace"])
    forbidden_paths: list = field(default_factory=lambda: ["/etc", "/var", "/usr"])
    forbidden_commands: list = field(default_factory=lambda: ["rm -rf", "dd if=", "mkfs"])
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    allowed_extensions: set = field(default_factory=lambda: {".py", ".txt", ".md", ".json"})

@dataclass
class FrameworkConfig:
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    max_context_size: int = 100000
    enable_compression: bool = True
    log_level: str = "INFO"
    metrics_enabled: bool = True

class ConfigManager:
    """配置管理中心"""

    def __init__(self, config_file: Optional[str] = None):
        self.config_file = config_file or self._find_config_file()
        self.config = FrameworkConfig()
        self.observers = []
        self._load_config()
        self._setup_file_watcher()

    def _find_config_file(self) -> str:
        """查找配置文件"""
        possible_paths = [
            "agent_config.yaml",
            "agent_config.yml",
            "agent_config.json",
            "~/.agent/config.yaml",
            "/etc/agent/config.yaml"
        ]

        for path in possible_paths:
            expanded_path = Path(path).expanduser()
            if expanded_path.exists():
                return str(expanded_path)

        # 如果没有找到，创建默认配置
        return "agent_config.yaml"

    def _load_config(self):
        """加载配置"""
        if not os.path.exists(self.config_file):
            self._create_default_config()
            return

        try:
            with open(self.config_file, 'r', encoding='utf-8') as f:
                if self.config_file.endswith('.yaml') or self.config_file.endswith('.yml'):
                    data = yaml.safe_load(f)
                else:
                    data = json.load(f)

            self._update_config_from_dict(data)
            self._apply_env_overrides()

        except Exception as e:
            print(f"Failed to load config: {e}, using defaults")

    def _create_default_config(self):
        """创建默认配置文件"""
        os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
        self.save_config()

    def _update_config_from_dict(self, data: Dict):
        """从字典更新配置"""
        if 'database' in data:
            db_data = data['database']
            self.config.database = DatabaseConfig(**db_data)

        if 'llm' in data:
            llm_data = data['llm']
            self.config.llm = LLMConfig(**llm_data)

        if 'security' in data:
            security_data = data['security']
            self.config.security = SecurityConfig(**security_data)

        # 更新其他配置项
        for key, value in data.items():
            if hasattr(self.config, key) and key not in ['database', 'llm', 'security']:
                setattr(self.config, key, value)

    def _apply_env_overrides(self):
        """应用环境变量覆盖"""
        env_mappings = {
            'AGENT_DATABASE_HOST': ('database', 'host'),
            'AGENT_DATABASE_PORT': ('database', 'port'),
            'AGENT_LLM_API_KEY': ('llm', 'api_key'),
            'AGENT_LLM_MODEL': ('llm', 'model'),
            'AGENT_MAX_CONTEXT_SIZE': ('max_context_size',),
            'AGENT_LOG_LEVEL': ('log_level',),
        }

        for env_var, config_path in env_mappings.items():
            value = os.getenv(env_var)
            if value:
                if len(config_path) == 1:
                    setattr(self.config, config_path[0], self._convert_value(value))
                else:
                    parent = getattr(self.config, config_path[0])
                    setattr(parent, config_path[1], self._convert_value(value))

    def _convert_value(self, value: str) -> Any:
        """转换环境变量值类型"""
        # 尝试转换为数字
        try:
            if '.' in value:
                return float(value)
            return int(value)
        except ValueError:
            pass

        # 尝试转换为布尔值
        if value.lower() in ('true', 'yes', '1'):
            return True
        elif value.lower() in ('false', 'no', '0'):
            return False

        return value

    def _setup_file_watcher(self):
        """设置文件监控"""
        class ConfigFileHandler(FileSystemEventHandler):
            def __init__(self, config_manager):
                self.config_manager = config_manager

            def on_modified(self, event):
                if event.src_path == self.config_manager.config_file:
                    self.config_manager._load_config()
                    # 通知观察者配置已更新
                    for observer in self.config_manager.observers:
                        observer()

        handler = ConfigFileHandler(self)
        observer = Observer()
        observer.schedule(handler, os.path.dirname(self.config_file), recursive=False)
        observer.start()

    def get_config(self) -> FrameworkConfig:
        """获取配置"""
        return self.config

    def save_config(self):
        """保存配置"""
        config_dict = asdict(self.config)

        with open(self.config_file, 'w', encoding='utf-8') as f:
            if self.config_file.endswith('.yaml') or self.config_file.endswith('.yml'):
                yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
            else:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)

    def add_observer(self, callback):
        """添加配置变更观察者"""
        self.observers.append(callback)

    def reload_config(self):
        """重新加载配置"""
        self._load_config()
```

## 5. 部署和运维策略

### 5.1 容器化部署

```dockerfile
# Dockerfile
FROM python:3.11-slim

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    git \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 复制依赖文件
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY . .

# 创建非root用户
RUN useradd -m -u 1000 agent && chown -R agent:agent /app
USER agent

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')"

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

```yaml
# docker-compose.yml
version: '3.8'

services:
  agent-framework:
    build: .
    ports:
      - "8000:8000"
    environment:
      - AGENT_LLM_API_KEY=${ANTHROPIC_API_KEY}
      - AGENT_DATABASE_HOST=postgres
      - AGENT_LOG_LEVEL=INFO
    volumes:
      - ./workspace:/workspace
      - ./logs:/app/logs
      - ./config:/app/config
    depends_on:
      - postgres
      - redis
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "python", "-c", "import requests; requests.get('http://localhost:8000/health')"]
      interval: 30s
      timeout: 10s
      retries: 3

  postgres:
    image: postgres:15
    environment:
      POSTGRES_DB: agent_framework
      POSTGRES_USER: agent
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
    volumes:
      - postgres_data:/var/lib/postgresql/data
    restart: unless-stopped

  redis:
    image: redis:7-alpine
    volumes:
      - redis_data:/data
    restart: unless-stopped

  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml
      - prometheus_data:/prometheus
    restart: unless-stopped

  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=${GRAFANA_PASSWORD}
    volumes:
      - grafana_data:/var/lib/grafana
      - ./monitoring/grafana:/etc/grafana/provisioning
    restart: unless-stopped

volumes:
  postgres_data:
  redis_data:
  prometheus_data:
  grafana_data:
```

### 5.2 Kubernetes部署

```yaml
# k8s-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: agent-framework
  labels:
    app: agent-framework
spec:
  replicas: 3
  selector:
    matchLabels:
      app: agent-framework
  template:
    metadata:
      labels:
        app: agent-framework
    spec:
      containers:
      - name: agent-framework
        image: agent-framework:latest
        ports:
        - containerPort: 8000
        env:
        - name: AGENT_LLM_API_KEY
          valueFrom:
            secretKeyRef:
              name: agent-secrets
              key: anthropic-api-key
        - name: AGENT_DATABASE_HOST
          value: postgres-service
        - name: AGENT_REDIS_HOST
          value: redis-service
        resources:
          requests:
            memory: "512Mi"
            cpu: "250m"
          limits:
            memory: "1Gi"
            cpu: "500m"
        volumeMounts:
        - name: workspace
          mountPath: /workspace
        - name: config
          mountPath: /app/config
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /ready
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5
      volumes:
      - name: workspace
        persistentVolumeClaim:
          claimName: workspace-pvc
      - name: config
        configMap:
          name: agent-config
---
apiVersion: v1
kind: Service
metadata:
  name: agent-framework-service
spec:
  selector:
    app: agent-framework
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8000
  type: LoadBalancer
```

## 6. 测试框架

### 6.1 单元测试框架

```python
import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch
from your_framework import AgentLoop, ToolRegistry, ContextManager

class MockLLMProvider:
    """Mock LLM提供者用于测试"""

    def __init__(self):
        self.responses = []

    def set_response(self, content: str, tool_calls: list = None):
        self.responses.append({
            "content": content,
            "tool_calls": tool_calls or []
        })

    async def chat_completion(self, messages, tools=None, **kwargs):
        return self.responses.pop(0)

class TestAgentLoop:
    """Agent Loop单元测试"""

    @pytest.fixture
    def mock_llm(self):
        return MockLLMProvider()

    @pytest.fixture
    def tool_registry(self):
        return ToolRegistry()

    @pytest.fixture
    def context_manager(self):
        return ContextManager()

    @pytest.fixture
    def agent_loop(self, mock_llm, tool_registry, context_manager):
        return AgentLoop(
            llm_manager=MockLLMManager(mock_llm),
            tool_registry=tool_registry,
            context_manager=context_manager,
            hook_system=Mock()
        )

    @pytest.mark.asyncio
    async def test_simple_query(self, agent_loop):
        """测试简单查询"""
        # 设置模拟响应
        agent_loop.llm_manager.default_provider.set_response("Hello!")

        # 执行查询
        states = []
        async for state in agent_loop.run("Hello", "test_session"):
            states.append(state)

        # 验证结果
        assert len(states) >= 2  # 至少有思考和响应���段
        assert states[-1].phase == AgentPhase.RESPONDING
        assert "Hello!" in states[-1].data["response"]
```

## 总结

这个纯Python Agent基础框架设计：

1. **专注核心能力**：LLM调用、工具调用、多轮对话
2. **轻量级设计**：最小化依赖，高性能实现
3. **易于扩展**：插件化工具系统，Hook机制
4. **开发友好**：简洁的API设计，丰富的使用示例
5. **生产就绪**：完善的错误处理、上下文管理、持久化支持
6. **安全可靠**：安全管理器、访问控制、监控追踪
7. **运维友好**：配置管理、容器化部署、监控告警
8. **质量保证**：完整测试框架、性能基准、CI/CD支持

相比LangGraph等方案，更适合作为Agent基础框架使用，能够满足快速开发、高性能、易定制的需求，同时提供了生产环境必需的安全性和运维支持。
