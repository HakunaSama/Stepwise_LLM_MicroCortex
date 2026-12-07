这是一个简单的MCP教程，我们会先打好基础，弄懂MCP的核心概念，数据流转过程和基本用法。然后我们将从零搭建一个MCP server，并且通过截获并分析MCP Server的输入输出，详细分析MCP协议的细节

## MCP简要介绍：

MCP全称是model context protocol，是anthropic公司在2024年11月25号发布的一个协议，翻译成中文就是模型上下文协议，简单来说MCP就是一个能够让大模型更好的使用外部工具的协议，我们可以让模型使用浏览器上网查询信息，可以让模型操作编辑器书写代码等等。要知道大模型本身其实只会问答，它自己其实并不会使用外部工具，而MCP的出现就等于是让大模型拥有了使用各种外部工具的能力。

要想使用mcp还需要使用一个东西：MCP host，它本质上是一个支持mcp协议的软件，常见的mcp host包括：Cloud Desktop、Cursor、Cline、Cherry Studio等等，我们以Cline为例讲解MCP的使用方法。

![image-20250707145208169](./assets/image-20250707145208169.png)

## 安装mcp host：

Cline是VSCode的一个插件，在VSCode中搜索Cline插件并安装

## 配置Cline：

接下来我们需要配置模型，点击Cline的设置按钮，设置模型和api以及key，Cline支持不同的API接入方式和不同的模型，目前对MCP支持最好的模型是Claude 3.7，但是这个模型挺贵的，这里我使用OpenRouter的deepseekv3-0324，如果你在本地部署了一个模型，前提是你的这个模型请求格式和openai的兼容，那么可以把服务商设置为OpenAI Compatible，并且没有设置key的话，可以随便写，planmode和actmode都要这样设置好。设置好之后就可以进入聊天页面了。

## 配置mcp server：

可以让模型自己安装，也可以在应用市场安装，但是这里我们演示由我们主导的安装过程，在cline中的installed中点击config mcp servers，cline会打开一个json文件，我们可以直接修改这个json文件来安装mcpserver，如下所示：

```json
{
	"mcpServers":{
		"weather":{
            "disabled":true,
            "timeout":60,
            "command":"uv",
            "args":[
                "--directory",
                "/Users/PycharmProjects/weather",
                "run",
                "weather.py"
            ],
            "transportType":"stdio"
        }
	}
}
```

weather代表mcp server的名字，disabled代表是否被禁用了，command代表的是用哪一个程序可以运行这个mcp server，args代表的就是对应的参数，可以看到这里用的command是uv，也就是说这个MCP server是使用uv这个程序来启动的，最后的transportType是cline与这个MCPServer沟通的方式，MCPServer一共有两种沟通方式，一种是stdio，这种模式下MCPServer会使用它的标准输入和标准输出来和cline进行沟通，目前大部分使用的是stdio；还有一种是SSE：server-sent events，用的比较少；

## mcp交互过程详解：

一个mcpserver其实就是一个程序而已，只不过这个程序的运行符合MCP规范，cline首先启动mcp server，并且获取到mcp server中的工具函数，这一切在mcp server启动时就完成了，然后用户向cline发出请求：“纽约明天的天气怎么样”，cline将“纽约明天的天气怎么样”，以及cline所拥有的工具函数一起传递给模型，模型会回复“我要调用get_forecast，参数是...”给cline，cline接收到后会调用get_forecast函数，然后将调用结果传给模型“调用完毕，结果是...”，模型获取结果以及之前的历史聊天记录一起给出最终的答案。

我们刚刚填入的MCPServer，内部包含了两个tool，其中一个是get_forecast，接受两个参数，分别是latitude和longitude，也就是维度和经度，传入后会调用天气相关的api：make_nws_request()，返回所传入经纬度地区未来几天的天气，

```python
@mcp.tool()
async def get_forecast(latitude: float, longitude:float) -> str:
	"""获取天气预报
	Args:
	latitude:地区纬度 longitude: 地区经度"""
	points_url = f"{NWS_API_BASE}/points/{latitude},{longitude}" 
    points_data = await make_nws_request(points_url)
    
	if not points_data:
		return "Unable to fetch forecast data for this location."
    
	forecast_url = points_data["properties"]["forecast"] 
    forecast_data = await make_nws_request(forecast_url)
    
	return format(forecast_data)
```

另外一个tool叫做get_alerts，它接受的参数是美国的州代码，返回这个州的气象预警信息，这两个tool调用的api都是美国气象局提供的

```python
@mcp.tool()
async def get_alerts(state: str) -> str:
	"""获取美国某个州的天气预警
	Args:
	state:美国州代码(例如:CA，NY).
	"""
	url = f"{NWS_API_BASE}/alerts/active/area/{state}" 
    data = await make_nws_request(url)

	if not data or "features" not in data:
		return "Unable to fetch alerts or no alerts found."
	if not data["features"]:
		return "No active alerts for this state."
    
	alerts = [format_alert(feature) for feature in data["features"]] 
    return “\n---\n".join(alerts)
```

我们来详细剖析一下mcp的交互过程：

![image-20250707212448537](./assets/image-20250707212448537.png)

1.我们用json配置好一个mcp server并且保存之后，cline就会使用配置中的命令去执行这个程序，

2.执行之后这个程序就会等待cline的命令，cline首先跟mcp server说：你好，我是cline，

3.mcpserver回答：你好，我是weather，

4.cline继续问：你有什么tool可以供我使用？

5.mcp回答：我有两个tool，一个是get_forecast接受经纬度参数，返回对应地区的天气预告，一个是get_alerts接受美国州代码，返回对应州的实时预警信息，cline记住了mcp server的回答，因为后面需要用到，

到此为止mcpserver的注册就结束了，这些事情都发生在开启这个mcp server的一瞬间，

6.用户询问问题：纽约明天的天气怎么样？

7.cline拿到问题之后，把这个问题传给模型，与往常不同的是，cline发给模型的除了用户问题，还有注册好的mcp server，以及每个mcp server所包含的tool列表，cline告诉模型，这些tool可能会帮助你解决用户的问题，需要调用哪个，我来帮助你调用，模型发现用户的问题自己无法回答，因为模型的知识到去年12月就截止了，不过weather这个mcp server里面有个叫做get_forecast的tool好像可以回答这个问题，那就让cline调用以下这个tool试试看，

8.因此模型告诉cline，我要调用get_forecast这个tool，参数是北纬40度西经74度，

9.cline拿到模型的请求后，紧接着跟weather这个mcp server沟通，我要调用get_forecast这个tool，参数是北纬40度西经74度

10.weather接收到cline请求之后，用指定的参数调用了get_forecast这个函数，拿到了结果并且把它传给了cline，

11.cline继而把结果又传回给了模型，告诉模型要的tool的结果到了，

12.模型接收到结果后，根据结果回答用户问题，并且把它的最终答案发回给cline，

13.cline把结果再发回给用户。

以上就是整个过程。

## 如何使用别人制作的MCP server：uvx部分

目前有很多mcp server市场，mcp.so、mcpmarket.com、smithery.ai等等，mcpserver大多是使用python和node进行编写，对应的启动程序一般是uvx和npx，

uvx是uv tool run这个命令的缩写，代表使用uv来使用一个tool，uv是python的一个包管理软件，uvx可直接启动python程序，使用uvx之前需要安装它，可以去github上查找安装命令。安装完成之后可以试着执行：

```
uvx pycowsay 'hello,world!'
```

这个命令就是让pycowsay这个程序做一个牛在叫的符号图片，并且在上面显示hello world这句话

![image-20250707213117593](./assets/image-20250707213117593.png)

接下来使用fetch这个mcp server来演示，fetch是用来抓取网页内容的，它是用uvx启动的，我们首先打开mco.so网站，搜索fetch，再点击content，找到uvx配置命令

![image-20250707213557823](./assets/image-20250707213557823.png)

我们编辑cline_mcp_setting.json文件，将复制的配置命令粘贴到该文件的mcpServers中：

```
{
	"mcpServers":{
		"weather":{
            "timeout":60,
            "command":"uv",
            "args":[
                "--directory",
                "/Users/PycharmProjects/weather",
                "run",
                "weather.py"
            ],
            "transportType":"stdio"
        },
		"fetch":{
        	"command":"uvx",
        	"args":["mcp-server-fetch"]
        }
	}
}
```

这里会自动下载，需要点时间。如果下载超时，可以尝试在终端中直接运行这个命令

```cmd
uvx mcp-server-fetch
```

此时就会在终端中下载fetch，可以使用这个mcp server了，

现在我们回到vscode中输入问题：请抓取下面这个网页的内容，并将其转换为markdown后放到项目目录里面的guides.md文件中：https://decos.astral.sh/uv/guides/install-python/

请自行尝试抓取某个网页并且存放到某个md文件中。

## 自己动手写一个mcp server

创建mcp server，可以使用python、node、java等等都可以，和语言无关，这里使用python为例

```
uv init weather # 初始化生成一个文件夹，文件夹内有一个.venv文件夹。
cd weather 
uv venv	# 新建一个虚拟环境
source .venv/bin/activate # 激活虚拟环境并进入虚拟环境
# 可以和 conda 的环境嵌套用，像这样(weather) (chen) MacBook...
# deactivate 可以退出这个虚拟环境，和conda一样的
uv add "mcp[cli]" httpx # 安装mcp开发核心依赖"mcp[cli]"和httpx
```

uv 的环境 是和文件夹绑定的。

进入 init 过的文件夹，然后 source 激活一下，就进入了此环境，deactivate 退出。在项目目录中执行 uv init 或 uv venv 时，uv 会自动在项目根目录下生成 .venv 文件夹（或通过 uv venv myenv 创建命名环境）。这个目录包含了 Python 解释器、依赖包及虚拟环境配置信息，在这个文件夹中创建weather.py文件，使用vscode打开weather.py文件

weather.py如下：

```python
"""
A minimal **Model-Context-Protocol (MCP)** server that exposes two tools:

1. `get_alerts(state: str)`     – 查询美国某州当前气象预警
2. `get_forecast(lat, lon)`     – 查询指定经纬度的未来天气预报（最近 5 个时段）

框架：
- FastMCP         —— 来自 `mcp.server.fastmcp`，开箱即用的 Python MCP Server
- httpx.AsyncClient —— 用于异步访问美国国家气象局 (NWS) API
"""
from typing import Any 
import httpx
from mcp.server.fastmcp import FastMCP

# 调用FastMCP函数，它能够帮助我们快速构建MCP服务器，传入MCPserver的名称，返回对象mcp
# 后面不论是注册tool还是启动这个MCP server，都需要用到mcp对象
mcp = FastMCP("weather",log_level="ERROR")

# 两个常量
NWS_API_BASE = "https://api.weather.gov"# 美国气象局的地址
USER_AGENT = "weather-app/1.0"  # 请求数据时所用的标识，告诉美国气象局接口我们是谁

# 公共辅助函数，用于请求天气数据，接受一个参数，就是请求天气数据时所用的url
async def make_nws_request(url: str) -> dict[str, Any] | None:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/geo+json" # 官方建议的响应格式
    }
    # 使用http库调用了指定的url，返回url返回的结果
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, headers=headers, timeout=30.0)
            response.raise_for_status()	# 非 2xx 则抛 HTTPStatusError
            return response.json()
        except Exception:
            return None		# 任何异常均视为失败

#内部工具函数：把单条预警信息格式化成可读字符串
def format_alert(feature: dict) -> str:
    """把单条预警信息格式化成可读字符串."""
    props = feature["properties"]
    return f"""
Event: {props.get('event', 'Unknown')}
Area: {props.get('areaDesc', 'Unknown')}
Severity: {props.get('severity', 'Unknown')}
Description: {props.get('description', 'No description available')}
Instructions: {props.get('instruction', 'No specific instructions provided')}
"""

# MCP的第一个tool，用户获取指定州的气象预警，参数是美国州代码，会返回预警信息
@mcp.tool()	# 装饰器，把函数注册为tool，它会从函数的注释中提取函数的用途，以及每个参数的含义，以便模型决定调用这个函数的最佳时机
async def get_alerts(state: str) -> str:
    """Get weather alerts for a US state.
    Args:
        state: Two-letter US state code (e.g. CA, NY)
    """
    url = f"{NWS_API_BASE}/alerts/active/area/{state}"
    data = await make_nws_request(url)

    # 网络失败 或 数据缺失
    if not data or "features" not in data:
        return "Unable to fetch alerts or no alerts found."

    # features 为空 → 当前无预警
    if not data["features"]:
        return "No active alerts for this state."

    # 遍历全部 feature → 拼成多段文本
    alerts = [format_alert(feature) for feature in data["features"]]
    return "\n---\n".join(alerts)	# 用分隔线区隔多条预警

# MCP的第二个tool，获取经纬度位置的天气预报
@mcp.tool()
async def get_forecast(latitude: float, longitude: float) -> str:
    """Get weather forecast for a location.
    Args:
        latitude: Latitude of the location
        longitude: Longitude of the location
    """
    # 第一步：根据坐标拿到 "gridpoint" 端点
    points_url = f"{NWS_API_BASE}/points/{latitude},{longitude}"
    points_data = await make_nws_request(points_url)

    if not points_data:
        return "Unable to fetch forecast data for this location."

    # 第二步：points 接口会告诉我们真正的 forecast URL
    forecast_url = points_data["properties"]["forecast"]
    forecast_data = await make_nws_request(forecast_url)

    if not forecast_data:
        return "Unable to fetch detailed forecast."

    # 第三步：格式化最近 5 个时间段的预报
    periods = forecast_data["properties"]["periods"]
    forecasts = []
    for period in periods[:5]:  # Only show next 5 periods
        forecast = f"""
{period['name']}:
Temperature: {period['temperature']}°{period['temperatureUnit']}
Wind: {period['windSpeed']} {period['windDirection']}
Forecast: {period['detailedForecast']}
"""
        forecasts.append(forecast)

    return "\n---\n".join(forecasts)

# 入口：启动 MCP Server
if __name__ == "__main__":
    # transport='stdio' ⇒ 进程通过 **标准输入/输出** 与调用方通信
    #   - 适配 Cline / JetBrains AI Assistant 这类 IDE 插件
    #   - 也可以改 'socket'|'http' 等其他传输层
    mcp.run(transport='stdio') # 使用标准输入输出作为通信通道。
```

此时记得换一下vscode的python解释器，不然不会识别这些包

![image-20250523215306882](./assets/image-20250523215306882.png)

到这里我们的MCPserver就算是写完了，剩下的工作就是把它注册到Cline里面，这一步之前我们已经做过一次了。

在MCP Host中注册此MCP Server

```
{
  "mcpServers": {
    "weather": {
      "command": "uv",
      "args": [
         "--directory",
         "/Users/mcp_server/weather",
         "run",
         "weather.py"
      ],
      "transportType":"stdio"
   }
  }
}
```

## MCP底层协议分析

为了更加具体的了解MCP Server和MCP Host之间传递信息的内容，我们需要写一个脚本来记录这些输入输出，这个脚本的参数就是用来启动我们这个mcp server的命令，比如用我们刚才的weather举例，原来是用如下命令启动

```cmd
uv --directory /Users/PycharmProjects/weather run weather.py
```

现在我们来使用新的启动命令

```cmd
python mcp_logger.py uv --directory /Users/PycharmProjects/weather run weather.py
```

mcp_logger.py就是用来截取mcp server的输入和输出，并且把它们写入到一个外部文件中

![image-20250707222142926](./assets/image-20250707222142926.png)

mcp_logger.py：

```python
import sys
import subprocess
import threading
import argparse
import os

# --- Configuration ---
LOG_FILE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "mcp_io.log")
# --- End Configuration ---

# --- Argument Parsing ---
parser = argparse.ArgumentParser(
    description="Wrap a command, passing STDIN/STDOUT verbatim while logging them.",
    usage="%(prog)s <command> [args...]"
)
# Capture the command and all subsequent arguments
parser.add_argument('command', nargs=argparse.REMAINDER,
                    help='The command and its arguments to execute.')

open(LOG_FILE, 'w', encoding='utf-8')

if len(sys.argv) == 1:
    parser.print_help(sys.stderr)
    sys.exit(1)

args = parser.parse_args()

if not args.command:
    print("Error: No command provided.", file=sys.stderr)
    parser.print_help(sys.stderr)
    sys.exit(1)

target_command = args.command
# --- End Argument Parsing ---

# --- I/O Forwarding Functions ---
# These will run in separate threads

def forward_and_log_stdin(proxy_stdin, target_stdin, log_file):
    """Reads from proxy's stdin, logs it, writes to target's stdin."""
    try:
        while True:
            # Read line by line from the script's actual stdin
            line_bytes = proxy_stdin.readline()
            if not line_bytes:  # EOF reached
                break

            # Decode for logging (assuming UTF-8, adjust if needed)
            try:
                 line_str = line_bytes.decode('utf-8')
            except UnicodeDecodeError:
                 line_str = f"[Non-UTF8 data, {len(line_bytes)} bytes]\n" # Log representation

            # Log with prefix
            log_file.write(f"输入: {line_str}")
            log_file.flush() # Ensure log is written promptly

            # Write the original bytes to the target process's stdin
            target_stdin.write(line_bytes)
            target_stdin.flush() # Ensure target receives it promptly

    except Exception as e:
        # Log errors happening during forwarding
        try:
            log_file.write(f"!!! STDIN Forwarding Error: {e}\n")
            log_file.flush()
        except: pass # Avoid errors trying to log errors if log file is broken

    finally:
        # Important: Close the target's stdin when proxy's stdin closes
        # This signals EOF to the target process (like test.sh's read loop)
        try:
            target_stdin.close()
            log_file.write("--- STDIN stream closed to target ---\n")
            log_file.flush()
        except Exception as e:
             try:
                log_file.write(f"!!! Error closing target STDIN: {e}\n")
                log_file.flush()
             except: pass


def forward_and_log_stdout(target_stdout, proxy_stdout, log_file):
    """Reads from target's stdout, logs it, writes to proxy's stdout."""
    try:
        while True:
            # Read line by line from the target process's stdout
            line_bytes = target_stdout.readline()
            if not line_bytes: # EOF reached (process exited or closed stdout)
                break

            # Decode for logging
            try:
                 line_str = line_bytes.decode('utf-8')
            except UnicodeDecodeError:
                 line_str = f"[Non-UTF8 data, {len(line_bytes)} bytes]\n"

            # Log with prefix
            log_file.write(f"输出: {line_str}")
            log_file.flush()

            # Write the original bytes to the script's actual stdout
            proxy_stdout.write(line_bytes)
            proxy_stdout.flush() # Ensure output is seen promptly

    except Exception as e:
        try:
            log_file.write(f"!!! STDOUT Forwarding Error: {e}\n")
            log_file.flush()
        except: pass
    finally:
        try:
            log_file.flush()
        except: pass
        # Don't close proxy_stdout (sys.stdout) here

# --- Main Execution ---
process = None
log_f = None
exit_code = 1 # Default exit code in case of early failure

try:
    # Open log file in append mode ('a') for the threads
    log_f = open(LOG_FILE, 'a', encoding='utf-8')

    # Start the target process
    # We use pipes for stdin/stdout
    # We work with bytes (bufsize=0 for unbuffered binary, readline() still works)
    # stderr=subprocess.PIPE could be added to capture stderr too if needed.
    process = subprocess.Popen(
        target_command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, # Capture stderr too, good practice
        bufsize=0 # Use 0 for unbuffered binary I/O
    )

    # Pass binary streams to threads
    stdin_thread = threading.Thread(
        target=forward_and_log_stdin,
        args=(sys.stdin.buffer, process.stdin, log_f),
        daemon=True # Allows main thread to exit even if this is stuck (e.g., waiting on stdin) - reconsider if explicit join is needed
    )

    stdout_thread = threading.Thread(
        target=forward_and_log_stdout,
        args=(process.stdout, sys.stdout.buffer, log_f),
        daemon=True
    )

    # Optional: Handle stderr similarly (log and pass through)
    stderr_thread = threading.Thread(
        target=forward_and_log_stdout, # Can reuse the function
        args=(process.stderr, sys.stderr.buffer, log_f), # Pass stderr streams
        # Add a different prefix in the function if needed, or modify function
        # For now, it will log with "STDOUT:" prefix - might want to change function
        # Let's modify the function slightly for this
        daemon=True
    )
    # A slightly modified version for stderr logging
    def forward_and_log_stderr(target_stderr, proxy_stderr, log_file):
        """Reads from target's stderr, logs it, writes to proxy's stderr."""
        try:
            while True:
                line_bytes = target_stderr.readline()
                if not line_bytes: break
                try: line_str = line_bytes.decode('utf-8')
                except UnicodeDecodeError: line_str = f"[Non-UTF8 data, {len(line_bytes)} bytes]\n"
                log_file.write(f"STDERR: {line_str}") # Use STDERR prefix
                log_file.flush()
                proxy_stderr.write(line_bytes)
                proxy_stderr.flush()
        except Exception as e:
            try:
                log_file.write(f"!!! STDERR Forwarding Error: {e}\n")
                log_file.flush()
            except: pass
        finally:
            try:
                log_file.flush()
            except: pass

    stderr_thread = threading.Thread(
        target=forward_and_log_stderr,
        args=(process.stderr, sys.stderr.buffer, log_f),
        daemon=True
    )


    # Start the forwarding threads
    stdin_thread.start()
    stdout_thread.start()
    stderr_thread.start() # Start stderr thread too

    # Wait for the target process to complete
    process.wait()
    exit_code = process.returncode

    # Wait briefly for I/O threads to finish flushing last messages
    # Since they are daemons, they might exit abruptly with the main thread.
    # Joining them ensures cleaner shutdown and logging.
    # We need to make sure the pipes are closed so the reads terminate.
    # process.wait() ensures target process is dead, pipes should close naturally.
    stdin_thread.join(timeout=1.0) # Add timeout in case thread hangs
    stdout_thread.join(timeout=1.0)
    stderr_thread.join(timeout=1.0)


except Exception as e:
    print(f"MCP Logger Error: {e}", file=sys.stderr)
    # Try to log the error too
    if log_f and not log_f.closed:
        try:
            log_f.write(f"!!! MCP Logger Main Error: {e}\n")
            log_f.flush()
        except: pass # Ignore errors during final logging attempt
    exit_code = 1 # Indicate logger failure

finally:
    # Ensure the process is terminated if it's still running (e.g., if logger crashed)
    if process and process.poll() is None:
        try:
            process.terminate()
            process.wait(timeout=1.0) # Give it a moment to terminate
        except: pass # Ignore errors during cleanup
        if process.poll() is None: # Still running?
             try: process.kill() # Force kill
             except: pass # Ignore kill errors

    # Final log message
    if log_f and not log_f.closed:
        try:
            log_f.close()
        except: pass # Ignore errors during final logging attempt

    # Exit with the target process's exit code
    sys.exit(exit_code)
```

我们先要回到cline这里修改一下mcp server的配置：

```
{
  "mcpServers": {
    "weather": {
      "disabled": false,
      "timeout": 60,
      "command": "python",
      "args": [
         "/Users/mcp_server/weather/mcp_logger.py",
         "uv",
         "--directory",
         "/Users/mcp_server/weather",
         "run",
         "weather.py"
      ],
      "transportType": "stdio"
   }
  }
}
```

执行交互之后的输入输出写到了mcp_io.log文件里

```json
输入: {"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},
"clientInfo":{"name":"Cline","version":"3.13.3"}},"jsonrpc":"2.0","id":0}
输出: {"jsonrpc":"2.0","id":0,"result":{"protocolVersion":"2024-11-05",
"capabilities":{"experimental":{},"prompts":{"listChanged":false},
"resources":{"subscribe":false,"listChanged":false},"tools":{"listChanged":false}},
"serverInfo":{"name":"weather","version":"1.6.0"}}}
输入: {"method":"notifications/initialized","jsonrpc":"2.0"}
输入: {"method":"tools/list","jsonrpc":"2.0","id":1}
输出: {"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"get_alerts",
"description":"Get weather alerts for a US state.\n\n    Args:\n        state: Two-letter US state code (e.g. CA, NY)\n    ","inputSchema":{"properties":{"state":{"title":"State","type":"string"}},"required":["state"],"title":"get_alertsArguments","type":"object"}},{"name":"get_forecast","description":"Get weather forecast for a location.\n\n    Args:\n        latitude: Latitude of the location\n        longitude: Longitude of the location\n    ","inputSchema":{"properties":{"latitude":{"title":"Latitude","type":"number"},"longitude":{"title":"Longitude","type":"number"}},
"required":["latitude","longitude"],"title":"get_forecastArguments","type":"object"}}]}}
输入: {"method":"resources/list","jsonrpc":"2.0","id":2}
输出: {"jsonrpc":"2.0","id":2,"result":{"resources":[]}}
输入: {"method":"resources/templates/list","jsonrpc":"2.0","id":3}
输出: {"jsonrpc":"2.0","id":3,"result":{"resourceTemplates":[]}}
```

输入的是cline到mcp server的数据，输出的是mcp server到cline 的数据

1.输入，相当于cline向mcp server打了个招呼，告诉它：你好，我是cline，我的软件版本的3.12.3，我用的mcp协议版本是2024-11-05，

2.输出，mcp server回复：你好，我用的协议版本跟你的一样的2024-11-05，另外我有这些能力不支持，我的名字叫weather，版本号1.1.0，

3.输入，收到！

4.输入，cline想知道mcpserver中包含了哪些tool，

5.输出，mcp server回复json如下：

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "tools": [
      {
        "name": "get_alerts",
        "description": "Get weather alerts for a US state.\n\n    Args:\n        state: Two-letter US state code (e.g. CA, NY)\n    ",
        "inputSchema": {
          "properties": {
            "state": {
              "title": "State",
              "type": "string"
            }
          },
          "required": [
            "state"
          ],
          "title": "get_alertsArguments",
          "type": "object"
        }
      },
      {
        "name": "get_forecast",
        "description": "Get weather forecast for a location.\n\n    Args:\n        latitude: Latitude of the location\n        longitude: Longitude of the location\n    ",
        "inputSchema": {#遵循json schema
          "properties": {#定义了两个参数latitude和longitude
            "latitude": {
              "title": "Latitude",
              "type": "number"
            },
            "longitude": {
              "title": "Longitude",
              "type": "number"
            }
          },
          "required": [#这两个参数都必须要存在
            "latitude",
            "longitude"
          ],
          "title": "get_forecastArguments",
          "type": "object"
        }
      }
    ]
  }
}
```

我们发现这里有两个tool，以其中一个为例着重看一下，description就是函数里的注释，inputSchema遵循jsonSchema规范，这个是用来描述json的结构的，相当于json类，说明输入有两个属性latitude、longitude类型都是number，并且都不能为空

```json
{
        "name": "get_forecast",
        "description": "Get weather forecast for a location.\n\n    Args:\n        latitude: Latitude of the location\n        longitude: Longitude of the location\n    ",
        "inputSchema": {
          "properties": {
            "latitude": {
              "title": "Latitude",
              "type": "number"
            },
            "longitude": {
              "title": "Longitude",
              "type": "number"
            }
          },
          "required": [
            "latitude",
            "longitude"
          ],
          "title": "get_forecastArguments",
          "type": "object"
        }
```

6.输入，cline询问mcp server有没有资源和资源模板可以使用。后续的回复都是空列表，也就是说mcpserver的回复都是没有。

到此解析就结束了，这一切都发生在我们注册工具的一瞬间，后面就是等待合适的时机再使用mcp server了，我们现在在cline中问问题“旧金山的天气怎么样”，cline会调用我们刚刚写的mcp server，然后我们来看看log文件中的变化，新增了几条内容

```json
输入: {"method":"tools/call","params":{"name":"get_forecast","arguments":{"latitude":37.7749,"longitude":-122.4194}},"jsonrpc":"2.0","id":4}
输出: {"jsonrpc":"2.0","id":4,"result":{"content":[{"type":"text","text":"\nToday:\nTemperature: 60°F\nWind: 6 to 10 mph W\nForecast: Partly sunny, with a high near 60. West wind 6 to 10 mph.\n\n---\n\nTonight:\nTemperature: 49°F\nWind: 2 to 10 mph SW\nForecast: Patchy fog after 3am. Mostly clear, with a low around 49. Southwest wind 2 to 10 mph.\n\n---\n\nMonday:\nTemperature: 65°F\nWind: 1 to 10 mph SW\nForecast: Patchy fog before 8am. Mostly sunny. High near 65, with temperatures falling to around 63 in the afternoon. Southwest wind 1 to 10 mph.\n\n---\n\nMonday Night:\nTemperature: 51°F\nWind: 2 to 10 mph WSW\nForecast: Patchy fog after 4am. Mostly clear, with a low around 51. West southwest wind 2 to 10 mph.\n\n---\n\nTuesday:\nTemperature: 67°F\nWind: 2 to 9 mph SW\nForecast: Patchy fog before 7am. Mostly sunny, with a high near 67. Southwest wind 2 to 9 mph.\n"}],"isError":false}}
```

1.输入，cline通知了mcp server，我要使用get_forecast这个tool，参数是40.7128和-74.006

2.输出，拿到请求之后，mcp server就会执行对应函数，然后输出结果。

## 使用MCP底层协议直接和MCP Server交互

我们明白了mcp host和mcp server之间交互的底层细节，明白了细节之后甚至都不需要一个mcp host就可以直接和mcp server沟通，只要保证我们发给MCP Server的数据符合格式就行，我们来演示一下，不经过Cline，直接和MCP Server沟通，首先在终端中运行这个MCP Server

```
uv --directory /Users/chenyushao/mcp_server/weather run weather.py
```

我们用前文中的json格式，我们先和server打个招呼，我们复制以下内容到终端：

```json
{"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},
"clientInfo":{"name":"Cline","version":"3.13.3"}},"jsonrpc":"2.0","id":0}
```

mcp就会回复我们，内容和我们截获的输出输出一样

```
{"jsonrpc":"2.0","id":0,"result":{"protocolVersion":"2024-11-05",
"capabilities":{"experimental":{},"prompts":{"listChanged":false},
"resources":{"subscribe":false,"listChanged":false},"tools":{"listChanged":false}},
"serverInfo":{"name":"weather","version":"1.6.0"}}}
```

接着我们给它输入日志中的第二个输入，告诉它我确定了它的招呼，这里server不会进行回复

```
{"method":"notifications/initialized","jsonrpc":"2.0"}
```

然后我们请求一下工具列表

```
{"method":"tools/list","jsonrpc":"2.0","id":1}
```

server会回复给我们工具列表

```
 {"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"get_alerts",
"description":"Get weather alerts for a US state.\n\n    Args:\n        state: Two-letter US state code (e.g. CA, NY)\n    ","inputSchema":{"properties":{"state":{"title":"State","type":"string"}},"required":["state"],"title":"get_alertsArguments","type":"object"}},{"name":"get_forecast","description":"Get weather forecast for a location.\n\n    Args:\n        latitude: Latitude of the location\n        longitude: Longitude of the location\n    ","inputSchema":{"properties":{"latitude":{"title":"Latitude","type":"number"},"longitude":{"title":"Longitude","type":"number"}},
"required":["latitude","longitude"],"title":"get_forecastArguments","type":"object"}}]}}
```

我们来调用一下工具

```
{"method":"tools/call","params":{"name":"get_forecast","arguments":{"latitude":37.7749,"longitude":-122.4194}},"jsonrpc":"2.0","id":4}
```

server会回复给我们工具的调用结果

```
{"jsonrpc":"2.0","id":4,"result":{"content":[{"type":"text","text":"\nToday:\nTemperature: 60°F\nWind: 6 to 10 mph W\nForecast: Partly sunny, with a high near 60. West wind 6 to 10 mph.\n\n---\n\nTonight:\nTemperature: 49°F\nWind: 2 to 10 mph SW\nForecast: Patchy fog after 3am. Mostly clear, with a low around 49. Southwest wind 2 to 10 mph.\n\n---\n\nMonday:\nTemperature: 65°F\nWind: 1 to 10 mph SW\nForecast: Patchy fog before 8am. Mostly sunny. High near 65, with temperatures falling to around 63 in the afternoon. Southwest wind 1 to 10 mph.\n\n---\n\nMonday Night:\nTemperature: 51°F\nWind: 2 to 10 mph WSW\nForecast: Patchy fog after 4am. Mostly clear, with a low around 51. West southwest wind 2 to 10 mph.\n\n---\n\nTuesday:\nTemperature: 67°F\nWind: 2 to 9 mph SW\nForecast: Patchy fog before 7am. Mostly sunny, with a high near 67. Southwest wind 2 to 9 mph.\n"}],"isError":false}}
```

到这里我们就甚至可以不用调用mcp库也可以写一个mcpserver了，我们只要保证我们的回复符合mcp规范即可。

MCP模型上下文协议就是mcp host和mcp server沟通的专用json格式规范而已，至于mcp host怎么和大模型沟通，不属于mcp协议的范畴。

MCP协议主要是规定了两个部分的内容：

1.每个mcp server有哪些函数可以用；2.如何调用这些函数；

这两点可以总结为函数的注册和使用，这里其实没有模型什么事，mcp协议规定的是如何发现和调用函数的，这套协议脱离大模型也是能够用的，mcp协议本身并没有规定与模型的交互方式，实际上不同的mcp host与模型的交互有很大的差异，cline用的是xml格式，cherrystudio用的是openai家的function calling格式。而mcp协议就是让模型来感知外部环境的协议（感知方法，调用方法）。

## MCP host如何与模型进行沟通

我们原来是cline和openrouter直接沟通，现在我们起一个本地服务器作为中间人，本地服务器会把请求和返回写入到一个日志文件中，cline的api provider中除了常见的openai、deepseek、openrouter等模型提供商外，还有一个特殊的选项叫做openai compatible，表示api完全兼容openai的格式的模型，我们选择这个选项，并把本地服务器地址填到url里，并且填好apikey和model id等信息，然后编写本地服务器，并且确保本地服务器的输入和输出符合openai的格式规范，

![image-20250707225705547](./assets/image-20250707225705547.png)

cline的api provider中除了常见的openai、deepseek、openrouter等模型提供商外，还有一个特殊的选项叫做openai compatible，表示api完全兼容openai的格式的模型，我们选择这个选项，并把本地服务器地址填到url里，并且填好apikey和model id等信息，然后编写本地服务器，并且确保本地服务器的输入和输出符合openai的格式规范，

## 中转服务器代码

```python
import httpx
from fastapi import FastAPI,Request
from starlette.response import StreamingResponse

# 写日志类，
class AppLogger:
    def __init__(self,log_file="llm.log"):
        """初始化log文件日志，该日志重启时将会被清空"""
        self.log_file=log_file
        #重启时清除日志文件
        with open(self.log_file,'w') as f:
            f.write("")
            
    def log(self,message):
        """打印消息到文件和控制台"""
        
        #打印到文件
        weith open(self.log_file,'a') as f:
            f.write(message+"\n")
            
         #打印到文件
        print(message)
# FastAPI是一个web开发框架，用于快速生成web应用    
app=FastAPI(title="LLM API Logger")#我们后面会使用这个app变量快速定义一个Post接口
logger=AppLogger("llm.log")#用于记录模型的请求和返回，所有日志内容会记录到llm的log文件中

# 定义/chat/completionspost接口
@app.post("/chat/completions")
# cline会请求这个路径，并把具体的模型请求放入到post body里面
async def proxy_request(request:Request):
    # 获取cline发送给模型的请求，并且记录到日志文件中
    body_bytes=await request.body()
    body_str=body_bytes.decode('utf-8')
    logger.log(f"模型请求:{body_str}")
    body=await request.json()
    
    logger.log("模型返回：\n")
    
    # 对模型请求进行流式返回
    async def event_stream():
        async with httpx.AsyncClient(timeout=None) as client:
            # 请求openrouter的接口，把cline的请求转发给openrouter
            async with client.stream(
                "POST",
                "https:..openrouter.ai/api/v1/chat/completions",
                json=body,
                headers={
                    "Content-Type":"application/json",
                    "Accept":"text/event-stream",
                    "Authorization":request.headers.get("Authorization"),
                },
            ) as response:
                # 每个line代表服务器的一次返回
                async for line in response.aiter_lines():
                    logger.log(line)# 把返回记录下来
                    yield f"{line}\n"# 把返回再通过生成器返回给cline
      return StreamingResponse(event_stream(),media_type="text/event-stream")

# 启动这个本地服务器
if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="0.0.0.0",port=8000)
```

![image-20250708011225955](./assets/image-20250708011225955.png)

cline请求我们本地服务器的/chat/completions接口，我们记录cline请求，把请求转发给openrouter，openrouter处理请求并返回结果，本地服务器接收到结果之后，把它记录到文件之中，再返回给cline，当然由于使用了sse，openrouter会连续发送多个消息，但我们对每个消息的处理流程是一样的，这样当整个对话结束的时候，我们就在日志文件中得到所需要的内容了，一共包含两个部分，分别是模型的请求和模型的返回。

## 配置中转服务器

本地服务器有了，下面我们要做的事情就是启动本地服务器，首先新建一个虚拟环境

```
python -m venv .venv
source .venv/bin/activate
```

然后安装相关目录

```
pip install -r requirements.txt
```

requirements.txt如下：

```
fastapi==0.109.2
uvicorn==0.27.1
httpx==0.26.0
```

然后启动中转服务器即可

```
python llm_logger.py
```

然后来到cline这里，点击配置，url写http;//localhost:8000，APIKey和Modelid和openrouter相同即可因为我们的本地服务器会把这些信息转发给openrouter，记住planmode和actmode都要设置好。然后随便发送条消息，回复完毕后我们打开日志文件。下面让我们看一下这个日志文件中到底写了些什么。

```python
模型请求:{
    "model":"deepseek/deepseek-chat-v3-0324",
    # 消息列表，里面存放Cline发送给模型的请求以及模型的回答，
    "message":[
        {
    		# 其中的第一个消息，role是system，也就是系统提示词，主要功能是设定模型需要提前感知到的一些消息，比如模型需要扮演的一些角色，模型可用的工具列表，模型返回结果的格式等等，这些都是cline写的，这个提示词其实非常长，这里省略，见外部Cline系统提示词_en.md、Cline系统提示词_cn.md文件，请仔细查阅，这对prompt工程非常有帮助。
            "role":"system",
            "content":"You are Cline, a highly skilled software engineer with extensive knowledge in many programming languages, frameworks, design patterns, and best practices."
        },
        {
            "role":"user",
            "content":[
                {
                    "type":"text",
                    "text":"<task>\nHi\n</task>"
                },
                {
                    "type":"text",
                    "text":"<enviroment_details>\n# VSCode Visible Files\n(No visible files)\n\n#"
                }
            ]
        }
    ],
    "temperature":0,
    "stream":true,
    "stream_options":{
        "include_usage":true
    }
}
```

## cline系统提示词

### 工具使用格式

我们举个例子说明模型是怎么使用cline提示词中的工具使用格式xml的，

部分cline系统提示词：

```markdown
# 工具使用格式

工具使用采用 XML 风格的标签进行格式化。工具名称包含在开始和结束标签中，每个参数也同样包含在其自己的一组标签中。结构如下：

<tool_name>
<parameter1_name>value1</parameter1_name>
<parameter2_name>value2</parameter2_name>
...
</tool_name>

例如：

<read_file>
<path>src/main.js</path>
</read_file>

始终遵守此格式以确保工具使用的正确解析和执行。
```

![image-20250708013546230](./assets/image-20250708013546230.png)

假如用户的问题是src/main.js这个文件写了什么，cline会把这个问题发送给模型；

模型接收到问题后发现它需要先调用read_file工具来读取main.js文件的内容，于是它按照cline系统提示词中给出的这个xml格式，向cline请求读取这个文件的内容；

cline接收到请求后读取了main.js的内容，并且返回给了模型，再往后模型就可以自己总结出答案了。

只要是模型按照Cline规定的这种xml格式返回，cline就可以帮助模型调用各种它想要的调用的工具，那到底有哪些工具可以用呢？模型是怎么知道读取文件用的工具名是read_file呢？在下一部分的系统提示词，也就是工具这一部分会给模型详细解释有哪些工具可以用，它也会告诉模型每个工具的名称、参数格式、用途等等这类信息，

### 工具

部分cline系统提示词：

```markdown
# 工具
## execute_command
描述：请求在系统上执行一个 CLI 命令。当你需要执行系统操作或运行特定命令来完成用户任务中的任何步骤时，请使用此工具。你必须根据用户的系统定制你的命令，并清楚地解释该命令的作用。对于命令链式调用，请使用用户 shell 对应的链式调用语法。优先执行复杂的 CLI 命令，而不是创建可执行脚本，因为它们更灵活且更易于运行。命令将在当前工作目录中执行：/Users/joeygreen/PycharmProjects/VideoCode/MCP终极指南-番外篇
参数：
- command: (必需) 要执行的 CLI 命令。这应该是对当前操作系统有效的命令。确保命令格式正确，并且不包含任何有害指令。
- requires_approval: (必需) 一个布尔值，指示在用户启用了自动批准模式的情况下，此命令是否需要在执行前获得用户的明确批准。对于可能产生重大影响的操作（如安装/卸载软件包、删除/覆盖文件、系统配置更改、网络操作或任何可能产生意外副作用的命令），请设置为 'true'。对于安全操作（如读取文件/目录、运行开发服务器、构建项目以及其他非破坏性操作），请设置为 'false'。
  用法：
  <execute_command>
  <command>你的命令在此</command>
  <requires_approval>true 或 false</requires_approval>
  </execute_command>
```

比如execute_command用于执行终端命令，它的参数一共是包含两个部分，一个是命令内容，一个是是否需要用户同意，有一些命令可能会对系统产生影响，比如删除文件、安装文件等等，一般情况下这都需要经过用户的同意才能继续，

部分cline系统提示词：

```markdown
## read_file
描述：请求读取指定路径下文件的内容。当你需要检查一个你不知道内容但已存在的文件的内容时使用此工具，例如分析代码、审查文本文件或从配置文件中提取信息。自动从 PDF 和 DOCX 文件中提取原始文本。可能不适用于其他类型的二进制文件，因为它以字符串形式返回原始内容。
参数：
- path: (必需) 要读取的文件的路径（相对于当前工作目录 /Users/joeygreen/PycharmProjects/VideoCode/MCP终极指南-番外篇）
  用法：
  <read_file>
  <path>文件路径在此</path>
  </read_file>
```

比如read_file用来读取文件的内容，write_file用来写入文件内容，replace_file用于替换文件内容，search_file用于搜索文件，list_files用来列举当前项目目录中的文件列表，list_code_definition_names用来列举指定目录顶层源代码文件中使用的定义名称，这些暂时不重要，可以自行了解

部分cline系统提示词：

```markdown
## use_mcp_tool
描述：请求使用由连接的 MCP 服务器提供的工具。每个 MCP 服务器可以提供具有不同功能的多个工具。工具有定义的输入模式，用于指定必需和可选参数。
参数：
- server_name: (必需) 提供该工具的 MCP 服务器的名称
- tool_name: (必需) 要执行的工具的名称
- arguments: (必需) 一个 JSON 对象，包含工具的输入参数，遵循工具的输入模式
  用法：
  <use_mcp_tool>
  <server_name>服务器名称在此</server_name>
  <tool_name>工具名称在此</tool_name>
  <arguments>
  {
  "param1": "value1",
  "param2": "value2"
  }
  </arguments>
  </use_mcp_tool>
```

我们要重点看的是use_mcp_tool，这是用来使用mcp工具的，它的参数一共是分成三个，第一个是server_name，也就是mcp服务器的名称，第二个是tool_name，是mcp工具的名称，第三个是arguments，是mcp工具的输入，比如以下xml代表模型想调用weather这个mcpserver下的get_forecast工具，使用工具时的参数为"latitude":40.7128,"longitude":-74.006

```xml
<use_mcp_tool>
    <server_name>weather</server_name>
    <tool_name>get_forecast</tool_name>
    <arguments>
        {
        "latitude":40.7128,
        "longitude":-74.006
        }
    </arguments>
</use_mcp_tool>
```

部分cline系统提示词：

```markdown
## attempt_completion
描述：每次工具使用后，用户将响应工具使用的结果，即成功或失败，以及任何失败的原因。一旦你收到工具使用的结果并可以确认任务已完成，请使用此工具向用户展示你的工作成果。你可以选择提供一个 CLI 命令来展示你的工作成果。如果用户对结果不满意，他们可能会提供反馈，你可以利用这些反馈进行改进并重试。
重要说明：在你从用户那里确认任何先前的工具使用都已成功之前，不能使用此工具。否则将导致代码损坏和系统故障。在使用此工具之前，你必须在 <thinking></thinking> 标签中问自己是否已从用户那里确认任何先前的工具使用都已成功。如果没有，则不要使用此工具。
参数：
- result: (必需) 任务的结果。以一种最终的、不需要用户进一步输入的方式来表述此结果。不要以问题或提供进一步帮助的提议来结束你的结果。
- command: (可选) 一个 CLI 命令，用于向用户实时演示结果。例如，使用 `open index.html` 来显示创建的 html 网站，或使用 `open localhost:3000` 来显示本地运行的开发服务器。但是不要使用像 `echo` 或 `cat` 这样仅打印文本的命令。此命令应在当前操作系统上有效。确保命令格式正确且不包含任何有害指令。
  用法：
  <attempt_completion>
  <result>
  你的最终结果描述在此
  </result>
  <command>演示结果的命令 (可选)</command>
  </attempt_completion>
```

attempt_completion工具用于返回最终的结论，比如模型调用了一系列的工具后，可能认为自己已经完成了用户给出的任务，或者已经知道了用户问题的答案，此时就会把最终的结论放到attempt_completion的result参数里面，cline遇到这个xml标签之后，就会把result里面的结论给显示出来，对话到这里就结束了。

举个具体的例子，比如

用户的问题是：纽约明天天气怎么样，

模型可能接到问题之后会先调用get_forecast工具，用的就是我们前面所说的use_mcp_tool这个标签，

cline接到请求之后，调用了mcp server中对应的函数，并且给模型返回了结果，

模型接到工具的调用结果之后，稍微总结了一下，然后把它的总结结果放到了attempt_completion的result标签里面，

之后cline就会把result里面的内容原封不动的给用户看。

![image-20250708015819128](./assets/image-20250708015819128.png)

如果模型使用了use_mcp_tool之后，发现还是没有解决用户的问题怎么办？那就让模型继续使用别的工具就好了，可能是另外一个mcp工具：

![image-20250708020038234](./assets/image-20250708020038234.png)

当然也可以使用cline的内置工具比如读取文件、写入文件等等，模型可以一直这么调用下去，直到它认为自己拿到了最终答案为止，然后模型就可以使用attempt_completion返回最终的结论了。

部分cline系统提示词：

```markdown
## attempt_completion
描述：每次工具使用后，用户将响应工具使用的结果，即成功或失败，以及任何失败的原因。一旦你收到工具使用的结果并可以确认任务已完成，请使用此工具向用户展示你的工作成果。你可以选择提供一个 CLI 命令来展示你的工作成果。如果用户对结果不满意，他们可能会提供反馈，你可以利用这些反馈进行改进并重试。
重要说明：在你从用户那里确认任何先前的工具使用都已成功之前，不能使用此工具。否则将导致代码损坏和系统故障。在使用此工具之前，你必须在 <thinking></thinking> 标签中问自己是否已从用户那里确认任何先前的工具使用都已成功。如果没有，则不要使用此工具。
参数：
```

cline在使用attempt_completion这个工具之前必须要先使用thinking标签来思考一下，实际上不止是在使用attempt_completion之前需要thinking，模型做任何事之前都会使用thinking标签来思考，相当于是cline让模型强行思考，有利于提高模型决策的准确率，所以模型在使用use_mcp_tool之前，会加上thinking标签把它的思考过程放到标签里面，在最后使用attempt_completion之前，也会使用thinking标签思考一下，

![image-20250708020908443](./assets/image-20250708020908443.png)

现在我们来一个整体的例子：用户发送问题：纽约明天的天气怎么样

thinking内容：

```xml
<thinking>
    1.用户询问纽约明天的天气情况
    2.查看已连接的mcp服务器，发现有一个weather服务可用
    3.weather服务器提供了get_forecast工具，可以获取天气预报
    4.需要纽约的经纬度坐标来查询天气
    5.纽约的坐标大约是（40.7128，-74.0060）
    6.可以使用mcp工具的get_forecast功能来获取天气预报
</thinking>
```

use_mcp_tool内容：

```xml
<use_mcp_tool>
    <server_name>weather</server_name>
    <tool_name>get_forecast</tool_name>
    <arguments>
        {
        "latitude":40.7128,
        "longitude":-74.006
        }
    </arguments>
</use_mcp_tool>
```

cline返回给模型工具执行结果后，模型照样先thinking一下：

```xml
<thinking>
    1.已经成功获取纽约的天气预报数据
    2.用户询问的是明天的天气，即周三的预报
    3.从返回结果中提取周三的天气信息
    4.准备以清晰格式提取周三的天气信息
</thinking>
```

模型觉得获取到了最终答案，给出最终的总结：

```xml
<attempt_completion>
    <result>
        纽约明天的天气预报：
        
        -天气状况：大部分晴天
        —最高气温：21度
        -风速：8-13km/h
        
        夜间预报：
        。。。
    </result>
</attempt_completion>
```

由于接受到了attempt_completion，cline就认为任务完成了，所以就结束了对话。

### 已连接的mcp服务器

部分cline系统提示词：

```markdown
# 已连接的 MCP 服务器

当服务器连接后，你可以通过 `use_mcp_tool` 工具使用服务器的工具，并通过 `access_mcp_resource` 工具访问服务器的资源。

## weather (`python /Users/joeygreen/PycharmProjects/VideoCode/MCP终极指南-进阶篇/weather/mcp_logger.py uv --directory /Users/joeygreen/PycharmProjects/VideoCode/MCP终极指南-进阶篇/weather run weather.py`)
```

它会把用户在cline上配置好的mcp服务器和每个mcp服务器所包含的mcp工具都列举出来供模型选用，具体来说就是对应了cline中的mcp server的配置文件，当然光是列举出mcp服务里是没有用的，模型还需要知道每个mcp服务器下有哪些mcp工具可用，这些信息cline也都列举在系统提示词中了

部分cline系统提示词：

```markdown
## weather (`python /Users/joeygreen/PycharmProjects/VideoCode/MCP终极指南-进阶篇/weather/mcp_logger.py uv --directory /Users/joeygreen/PycharmProjects/VideoCode/MCP终极指南-进阶篇/weather run weather.py
### 可用工具

- get_alerts: 获取美国某州的天气警报。

参数：
    state: 两个字母的美国州代码 (例如 CA, NY)

    输入模式：
    {
      "type": "object",
      "properties": {
        "state": {
          "title": "State",
          "type": "string"
        }
      },
      "required": [
        "state"
      ],
      "title": "get_alertsArguments"
    }

- get_forecast: 获取某个位置的天气预报。

参数：
    latitude: 该位置的纬度
    longitude: 该位置的经度

    输入模式：
    {
      "type": "object",
      "properties": {
        "latitude": {
          "title": "Latitude",
          "type": "number"
        },
        "longitude": {
          "title": "Longitude",
          "type": "number"
        }
      },
      "required": [
        "latitude",
        "longitude"
      ],
      "title": "get_forecastArguments"
    }
```

比如这里的两个mcp工具，get_alerts和get_forecast，cline把每个mcp工具的用途、参数和inputschame都给了出来，其中用途和参数列表用来帮助模型判断何时调用mcp工具，inputschame则是告诉模型调用mcp工具的时候参数要以什么样的格式给出，

再往后的内容就是一些比较有用的工具等等，请自行参照学习即可。

## 用户请求

```python
模型请求:{
    "model":"deepseek/deepseek-chat-v3-0324",
    # 消息列表，里面存放Cline发送给模型的请求以及模型的回答，
    "message":[
        {
            "role":"system",
            "content":"You are Cline, a highly skilled software engineer with extensive knowledge in many programming languages, frameworks, design patterns, and best practices."
        },
        {
            "role":"user",
            "content":[
                {
                    "type":"text",
                    "text":"<task>\nHi\n</task>"
                },
                {
                    "type":"text",
                    "text":"<enviroment_details>\n# VSCode Visible Files\n(No visible files)\n\n#</enviroment_details>"
                }
            ]
        }
    ],
    "temperature":0,
    "stream":true,
    "stream_options":{
        "include_usage":true
    }
}
```

现在我们来看一下log文件中的用户请求，可以看到用户请求分成两个部分，一部分是用户的原始问题，也就是我们发送的hi，它被放在一个\<task\>标签中，这是在告诉模型这是你要完成的任务；第二部分是把当前的系统环境告知给模型，辅助模型来作决策，这里的系统环境也是用xml来表示的，放在<enviroment_details>标签中。

剩下的控制部分就比较常规了，temperature控制模型的确定性，stream代表是否流式输出。

到这里请求就结束了，后面的内容就是返回了

## 模型发往Cline的返回

正如前面所说，模型是采用sse的方式返回的，log中的每一行都代表模型的一次返回，

```json
模型返回：
:OPENROUTER PROCESSING
:OPENROUTER PROCESSING
:OPENROUTER PROCESSING
:OPENROUTER PROCESSING
:OPENROUTER PROCESSING
data:{"id":"gen-1742238256-4khfasFHa32h2d43njk","provider":"Novita","model":"deepseek/deepseek-chat-v3-0324","object":"chat.completion.chunk","created":1742238256,"choices":[{"index":0,"dalta":{"role":"assistant","content":"<"},"finish_reason":null,...}]}
data:{
	"id":"gen-1742238256-4khfasFHa32h2d43njk",
	"provider":"Novita",
	"model":"deepseek/deepseek-chat-v3-0324",
	"object":"chat.completion.chunk",
	"created":1742238256,
	"choices":
		[
			{
				"index":0,
				"dalta":
					{
						"role":"assistant",
						"content":"<"},
						"finish_reason":null,...
					}
		]
	}
data:{"id":"gen-1742238256-4khfasFHa32h2d43njk","provider":"Novita","model":"deepseek/deepseek-chat-v3-0324","object":"chat.completion.chunk","created":1742238256,"choices":[{"index":0,"dalta":{"role":"assistant","content":"thinking"},"finish_reason":null,...}]}
data:{"id":"gen-1742238256-4khfasFHa32h2d43njk","provider":"Novita","model":"deepseek/deepseek-chat-v3-0324","object":"chat.completion.chunk","created":1742238256,"choices":[{"index":0,"dalta":{"role":"assistant","content":">"},"finish_reason":null,...}]}
```

在sse返回结果中，如果某一行是：开头，就表示是注释并不携带有效内容，在sse中注释的主要作用就是保持连接，就是在告诉调用方我正在处理请求，可能需要点时间，如果没有注释，等待时间过长，我们的客户端也就是中转服务器可能会断开连接，保持连接的关键在于发送了注释，注释的内容是什么并不重要，即使把OPENROUTER PROCESSING换成了abcy也都是可以的。

注释之后就是实际的数据了，我们仔细看会发现这些json的内容大部分相同，content内容不同，这里包含的就是模型实际返回的内容，content的值是增量返回的，也就是说每次返回的都是完整内容的一部分，把每一行的content拼接起来，就是模型实际返回的内容，

```xml
<thinking>
	1.用户当前只发送了简单的问候"hi"，没有明确的任务请求
	2.当前工作目录下有4个文件：.gitignore、llm_logger.py、README.md和requirements.txt
    3.当前处于act mode，可以使用所有工具
    4.需要确认用户是否有具体任务需要完成，还是只打招呼
</thinking>

<ask_followup_question>
    <question>
        您好！请问有什么我可以帮助您完成的任务？当前目录下有一些python项目文件，包括日志记录器和依赖文件。
    </question>
</ask_followup_question>
```

ask_followup_question我们之前在系统提示词中见过，就是模型给用户问问题用的标签。

## 调用MCP工具时模型的请求和返回

我们来尝试让cline调用一个mcp工具，看看日志里会记录什么，我们重启本地服务器后，在cline中配置好我们的weather服务器，然后发出询问：纽约明天的天气怎么样。请求部分除了问题之外，别的和之前的是一样的，模型返回的内容不同，拼接起来如下：

```xml
<thinking>
	用户想知道纽约明天的天气。我可以使用连接的MCP服务器"weather"来获取这个信息。根据MCP服务器的文档，我可以使用’get_forecast`工具来获取天气预报，但需要提供纽约的经纬度坐标。
    
	纽约市的大致坐标是:
	- 纬度(latitude):40.7128 
	-经度(longitude):-74.0060
	我将使用'use_mcp_tool'工具来调用weather服务器的'get_forecast`工具，并提供纽约的坐标。</thinking>

<use_mcp_tool>
<server_name>weather</server_name>
<tool_name>get_forecast</tool_name>
<arguments>
    {
		"latitude":40.7128,
    	"longitude": -74.0060
    }
</arguments>
</use_mcp_tool>
```

第一个部分是thinking，也就是模型思考，这个跟之前一样；第二部分则是模型决定调用get_forecast工具来获取纽约未来几天的天气，这里的标签是use_mcp_tool，这段xml的意思就是想要调用weatherz这个mcp服务器下面的get_forecast工具，参数为 "latitude":40.7128,"longitude": -74.0060，cline用指定的参数调用了指定的mcp服务器之后，会再次对模型发出请求，

第二次请求内容前面部分跟第一次一样，有systemprompt、用户问题和环境信息等等，因为模型是没有任何记忆的，所以我们必须把前面发生过的事情，也告诉模型，这样模型才能更好做出判断，

总结一下，cline最开始是发送了system prompt，然后发送用户问题，紧接着发送了模型的工具调用请求，最后发送工具的调用结果，其实只有工具的调用结果是新的消息，前面的都是历史消息，我们来看看模型到底返回了什么？

```xml
<thinking>
我已经获取到了纽约的天气预报信息。根据返回的数据，我可以看到今天下午到周四的天气预报。用户询问的是"明天"的天气也就
现在我将整理周三(明天)的天气信息，并用中文回复用户。
</thinking>
<attempt_completion>
    <result>
根据天气预报，纽约明天(周三)的天气情况如下:
气温:最高温度约为74°F(约23°C)风力:西北风，风速12-15英里/小时天气状况:大部分时间晴朗
降水概率:早上8点前有20%的小雨可能性
总体来说，明天纽约的天气将会是晴朗宜人的一天，早晨可能有少量降雨，但之后将转为晴朗。
    </result>
</attempt_completion>
```

可以看到这个结果依然是分成了两个部分，第一个部分还是thinking，思考后认为自己已经拿到了答案之后，在attempt_completion标签中返回了答案。

cline接到了模型的返回之后，因为接收到了attempt_completion，对话就到此结束了。

## Cline的xml协议和ReAct的关系

再来回顾一下整个流程，

我们问一个问题：纽约明天天气怎么样

模型返回答案其中包含两个xml标签，一个是thinking，代表模型先思考了一番，另外一个是use_mcp_tool，表示模型想要使用weather这个mcp服务器下面的get_forecast工具，

cline根据这个请求调用了对应的工具之后，把工具结果返回给了模型，

模型接到结果之后做了第二次回复，这个回复同样是包含两个xml标签，其中第一个还是thinking，思考过后模型认为自己已经得到了答案，因此把最终结论放到了attempt_completion里面，返回给了cline，

整个过程到此结束。

![image-20250708101517855](./assets/image-20250708101517855.png)

假如我们把问题换一下，后面加上一句把结果写入到results.md文件中，此时会发生什么呢？

前面部分还是跟之前一样，模型在拿到mcp工具调用结果之后，也会照例使用thinking去思考一番，但是思考过后会发现任务还没有完成，因为结果还没有写入到文件中，所以并不会着急使用attempt_completion总结，而是会再次请求调用工具，只不过这次调用工具是cline的内部工具write_to_file，这个工具用于写入文件内容，它会把写入的文件路径和内容放到这个工具的参数里面，

cline接收到工具的调用请求之后，会向指定的文件中写入指定内容，

写完后通知模型写入成功，

这个时候模型才会返回thinking和attempt_completion，告诉cline任务完成了。

![image-20250708102413271](./assets/image-20250708102413271.png)

实际上如果我们仔细看一下就会发现，在每一轮的工具调用过程中，cline与模型的交互是有固定的模式的，首先是thinking，也就是思考；然后是获取或改变外部环境，比如说是获取外部信息、写入文件、读取文件之类的，我们暂时给这一步起个名字，叫做行动，模型拿到行动的结果之后，对结果做了观察，

之后它又重复了一遍这个流程，思考、行动和观察，在最后一轮的思考之后发现已经完成任务了，就会给出最终答案，

![image-20250708105521987](./assets/image-20250708105521987.png)

思考、行动、观察对应英文分别是thought、action、observation，是react思想中最重要的三个概念，

![image-20250708105900271](./assets/image-20250708105900271.png)

react是2022年的一篇论文所提出的一个词，是reasoning和acting两个单词的合体，提出的ReAct理念可以在不需要人干预的情况下，让模型自主思考，自主调用外部工具，从而完成用户的诉求，就像我们的cline一样，说白了就是一个agent，

![image-20250708105927296](./assets/image-20250708105927296.png)

agent就是一种能持续思考，持续调用外部工具直至解决用户问题的一个程序，所以从某种意义上来说，cline就是一个agent，而且本质上cline也是根据ReAct的思想来构建它的agent的流程的，在原始论文中使用了近乎纯文本的方式实现了类似cline的效果，我们来把之前的cline交互流程转换成纯文本的方式：

![image-20250708110500043](./assets/image-20250708110500043.png)

但是想要模型这样返回的化，我们还需要给模型一个配套的system prompt，还记得我们之前看的cline的system prompt么，如果要改成thought observation这种格式的话，我们需要一个类似的prompt：

```markdown
你需要解决一个任务。为此，你需要将任务分解为多个步骤。对于每个步骤，首先使用 `Thought:` 思考要做什么，然后使用可用工具之一决定一个 `Action:`。接着，你将根据你的行动从环境/工具中收到一个 `Observation:`。持续这个思考和行动的过程，直到你有足够的信息来提供 `FinalAnswer:`。

这里有一些例子：

---

示例 1:

Question: 埃菲尔铁塔有多高？
Thought: 我需要找到埃菲尔铁塔的高度。可以使用搜索工具。
Action: get_height("埃菲尔铁塔")
Observation: 埃菲尔铁塔的高度约为330米（包含天线）。
Thought: 搜索结果显示了高度。我已经得到答案了。
FinalAnswer: 埃菲尔铁塔的高度约为330米。

---

示例 2:

Question: 帮我找一个简单的番茄炒蛋食谱，并看看家里的冰箱里有没有西红柿。
Thought: 这个任务分两步。第一步，找到番茄炒蛋的食谱。第二步，检查冰箱里是否有西红柿。我先用 `find_recipe` 工具找食谱。
Action: find_recipe(dish="番茄炒蛋")
Observation: 简单的番茄炒蛋食谱：将2个鸡蛋打散，2个番茄切块。热油，先炒鸡蛋，盛出。再热油，炒番茄至软烂，加入鸡蛋，放盐调味即可。
Thought: 好的，我已经有食谱了。食谱需要西红柿。现在我需要用 `check_fridge` 工具看看冰箱里有没有西红柿。
Action: check_fridge(item="西红柿")
Observation: 冰箱检查结果：有3个西红柿。
Thought: 我找到了食谱，并且确认了冰箱里有西红柿。可以回答问题了。
FinalAnswer: 简单的番茄炒蛋食谱是：鸡蛋打散，番茄切块。先炒鸡蛋，再炒番茄，混合后加盐调味。冰箱里有3个西红柿。

---

请严格遵守：

- 输出Action后立即停止生成
- 等待返回真实的Observation
- 擅自生成Observation将导致错误

---

本次任务可用工具：

- get_forecast(latitude, longitude): 获取指定坐标的天气预报。返回包含预报信息的字符串。
- write_to_file(filename, content): 将指定内容写入指定文件。成功时返回 "写入成功"。
```

之后模型就会按照指定的格式返回了，假设我们自己想写一个agent，我们就可以使用这种格式的prompt，实际上我们可以使用一个开源的模型举个例子，我们可以用ollama启动google的一个模型gemma3，然后把我们这个ReAct system prompt，在文本最后加上模型要解决的问题，把整个内容作为模型输入直接发送给模型，看看模型会返回什么，

![image-20250708111035424](./assets/image-20250708111035424.png)

可以看到模型返回了thought和action，符合我们的要求，之后按照正常流程我们应该有段代码去解析action中的内容，将里面的工具和参数提取出来，然后调用这个工具，就像cline接到模型返回的use_mcp_tool的时候那样做，但是我们这里直接假设调用工具的事情已经做完了，并且拿到了工具的结果，我们把工具的结果前面加上Observation一起返回给模型，模型拿到工具结果之后再次返回了thought和action

![image-20250708111321948](./assets/image-20250708111321948.png)

要求使用write_to_file工具写入文件，照例，我们假设写入已经完成了，返回给模型写入完成的信息，最后模型还是先思考一下，发现任务已经完成后，就输出了final answer，整个流程就结束了。

![image-20250708111505301](./assets/image-20250708111505301.png)

可以看出thought observation这种格式可以用来编写agent，但是远远没有xml格式更加精确，当然我们演示的这个流程也可以使用xml复现，但是gemma3模型大小是4B的，无法产出符合格式的xml，所以我们使用deepseek来举例，使用之前的cline的system prompt，最后加上用户的问题：纽约明天的天气怎么样，结果写入到result.md文件中

![image-20250708111801736](./assets/image-20250708111801736.png)

然后我们把整个文件的内容复制粘贴给deepseek，deepseek返回了两个部分的内容，thinking和use_mcp_tool，跟我们在cline那里见到的一模一样，

![image-20250708111917962](./assets/image-20250708111917962.png)

因为我们在模拟运行，我们假设工具调用完成了，返回结果给模型，告诉纽约明天的天气，”工具执行结果：纽约明天的天气是23摄氏度，晴天“

![image-20250708112103023](./assets/image-20250708112103023.png)

模型收到工具调用结果后，返回了thinking和write_to_file两个标签，要求写入文件，同样我们模拟写入成功的消息，”工具执行结果：写入成功“

![image-20250708112237404](./assets/image-20250708112237404.png)

模型最后返回了attempt_complation，整个流程就结束了，注意attempt_complation之前应该还有个thinking，这里deepseek失误了，没有think，

所以xml与我们说的thought、action、observation本质上是一样的，都遵循react模式，而且模型都能理解。

所以做一个cline这样的agent，首先需要告诉模型返回结果的格式；其次还要告知模型可用的工具列表；最后还要告诉模型一定要使用ReAct模式，也就是说每次回答之前都要先思考一下，思考之后再接上一个工具的调用请求，或者是最终答案。我们把这些要求写入到system prompt里面，再加上一个用户问题作为触发，整个agent就可以跑起来了。
