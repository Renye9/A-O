import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL_NAME", "gpt-4-turbo"),
    temperature=0.2 # 降低随机性，确保技术严谨
)

# --- 模拟 GitHub 专用工具 ---
def mock_github_trends():
    return "GitHub 当前趋势：Rust 编写的开发工具受到热捧，开发者正寻找比 Webpack 更快的构建方案。"

# --- 第一部分：定义 GitHub 专用智能体 ---

# 1. 技术猎头 Agent (Technical Scout)
tech_scout = Agent(
    role='开源技术分析官',
    goal='识别 GitHub 上特定领域的技术缺口和开发者关注点',
    backstory='你是一名资深架构师，能一眼看出某个库之所以流行是因为解决了什么底层的工程痛点。',
    llm=llm,
    verbose=True
)

# 2. 技术文案 Agent (DevRel Copywriter)
dev_writer = Agent(
    role='开发者关系(DevRel)专家',
    goal='撰写硬核、简洁、无废话的技术推广文案和 README',
    backstory='你深知开发者厌恶过度包装。你的文字逻辑严密，专注于 Code Snippets 和性能数据。',
    llm=llm,
    verbose=True
)

# 3. 极客视觉 Agent (Geek Visualist)
geek_designer = Agent(
    role='技术视觉设计师',
    goal='生成符合开发者审美的 Repo Banner 和架构图提示词',
    backstory='你擅长暗黑模式、极简线条以及赛博朋克风格。你设计的视觉效果能让程序员一眼看出这是个高端工具。',
    llm=llm,
    verbose=True
)

# --- 第二部分：定义任务 ---

task_repo_analysis = Task(
    description=f"分析当前开发者社区对构建工具的诉求。参考背景：{mock_github_trends()}",
    expected_output="一份包含核心技术卖点、对标项目（Competitors）的分析报告。",
    agent=tech_scout
)

task_readme_crafting = Task(
    description="基于分析报告，为我们的新工具撰写一段 README 介绍。包含：Problem, Solution, Quick Start (代码块)。",
    expected_output="一段 Markdown 格式的技术文案，要求极简、硬核。",
    agent=dev_writer
)

task_asset_gen = Task(
    description="为该项目设计一个 GitHub Repo Header 的生成提示词。风格要求：Dark Mode, Schematic, Technical.",
    expected_output="一组高精度的 Image Generation Prompts。",
    agent=geek_designer
)

# --- 第三部分：构建协作链条 ---

github_launch_crew = Crew(
    agents=[tech_scout, dev_writer, geek_designer],
    tasks=[task_repo_analysis, task_readme_crafting, task_asset_gen],
    process=Process.sequential,
    verbose=True
)

if __name__ == "__main__":
    print("### GitHub 开发者工具投放 Agent 启动 ###")
    result = github_launch_crew.kickoff(inputs={
        'tech_stack': 'Rust/Next.js',
        'target_audience': 'Senior Software Engineers'
    })
    
    print("\n" + "="*30)
    print("### 最终生成的 GitHub 投放方案 ###")
    print(result)