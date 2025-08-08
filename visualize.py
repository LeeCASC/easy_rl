import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import time

from environment import PathPlanningEnv
from agent import QLearningAgent

def visualize_path(agent, env, episode_length=50, save_animation=False):
    """
    可视化智能体的路径规划
    
    Args:
        agent: 训练好的智能体
        env: 环境
        episode_length: 动画长度
        save_animation: 是否保存动画
    """
    state = env.reset()
    done = False
    path = [env.agent_pos.copy()]
    
    # 收集路径
    while not done and len(path) < episode_length:
        action = agent.get_action(state)
        state, reward, done, _ = env.step(action)
        path.append(env.agent_pos.copy())
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # 绘制网格
    grid_size = env.grid_size
    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_aspect('equal')
    
    # 绘制障碍物
    for i in range(grid_size):
        for j in range(grid_size):
            if env.grid[i, j] == 1:
                rect = patches.Rectangle((j, grid_size-1-i), 1, 1, 
                                       facecolor='gray', edgecolor='black')
                ax.add_patch(rect)
    
    # 绘制起点和终点
    start_rect = patches.Rectangle((env.start_pos[1], grid_size-1-env.start_pos[0]), 
                                  1, 1, facecolor='green', alpha=0.7)
    goal_rect = patches.Rectangle((env.goal_pos[1], grid_size-1-env.goal_pos[0]), 
                                 1, 1, facecolor='red', alpha=0.7)
    ax.add_patch(start_rect)
    ax.add_patch(goal_rect)
    
    # 添加标签
    ax.text(env.start_pos[1] + 0.5, grid_size-1-env.start_pos[0] + 0.5, 
            '起点', ha='center', va='center', fontsize=12, weight='bold')
    ax.text(env.goal_pos[1] + 0.5, grid_size-1-env.goal_pos[0] + 0.5, 
            '终点', ha='center', va='center', fontsize=12, weight='bold')
    
    # 绘制网格线
    for i in range(grid_size + 1):
        ax.axhline(y=i, color='black', linewidth=0.5)
        ax.axvline(x=i, color='black', linewidth=0.5)
    
    # 智能体位置
    agent_point, = ax.plot([], [], 'bo', markersize=20, label='智能体')
    path_line, = ax.plot([], [], 'b-', linewidth=2, alpha=0.7, label='路径')
    
    ax.set_title('路径规划可视化', fontsize=16)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    def animate(frame):
        if frame < len(path):
            # 更新智能体位置
            x, y = path[frame][1], grid_size-1-path[frame][0]
            agent_point.set_data([x + 0.5], [y + 0.5])
            
            # 更新路径线
            if frame > 0:
                path_x = [p[1] + 0.5 for p in path[:frame+1]]
                path_y = [grid_size-1-p[0] + 0.5 for p in path[:frame+1]]
                path_line.set_data(path_x, path_y)
        
        return agent_point, path_line
    
    anim = FuncAnimation(fig, animate, frames=len(path), 
                        interval=500, blit=True, repeat=True)
    
    if save_animation:
        anim.save('path_planning.gif', writer='pillow', fps=2)
    
    plt.show()
    return anim

def compare_agents(agents, agent_names, env, episodes=5):
    """
    比较多个智能体的性能
    
    Args:
        agents: 智能体列表
        agent_names: 智能体名称列表
        env: 环境
        episodes: 测试回合数
    """
    results = {}
    
    for agent, name in zip(agents, agent_names):
        print(f"\n测试智能体: {name}")
        success_count = 0
        total_rewards = []
        path_lengths = []
        
        for episode in range(episodes):
            state = env.reset()
            total_reward = 0
            path_length = 0
            done = False
            
            while not done:
                action = agent.get_action(state)
                state, reward, done, _ = env.step(action)
                total_reward += reward
                path_length += 1
            
            total_rewards.append(total_reward)
            path_lengths.append(path_length)
            
            if total_reward > 0:
                success_count += 1
        
        success_rate = success_count / episodes
        avg_reward = np.mean(total_rewards)
        avg_path_length = np.mean(path_lengths)
        
        results[name] = {
            'success_rate': success_rate,
            'avg_reward': avg_reward,
            'avg_path_length': avg_path_length
        }
        
        print(f"成功率: {success_rate:.2f}")
        print(f"平均奖励: {avg_reward:.2f}")
        print(f"平均路径长度: {avg_path_length:.1f}")
    
    # 绘制比较结果
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    names = list(results.keys())
    success_rates = [results[name]['success_rate'] for name in names]
    avg_rewards = [results[name]['avg_reward'] for name in names]
    avg_path_lengths = [results[name]['avg_path_length'] for name in names]
    
    # 成功率比较
    axes[0].bar(names, success_rates, color='skyblue')
    axes[0].set_title('成功率比较')
    axes[0].set_ylabel('成功率')
    axes[0].set_ylim(0, 1)
    
    # 平均奖励比较
    axes[1].bar(names, avg_rewards, color='lightgreen')
    axes[1].set_title('平均奖励比较')
    axes[1].set_ylabel('平均奖励')
    
    # 平均路径长度比较
    axes[2].bar(names, avg_path_lengths, color='lightcoral')
    axes[2].set_title('平均路径长度比较')
    axes[2].set_ylabel('平均路径长度')
    
    plt.tight_layout()
    plt.savefig('agent_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return results

def interactive_demo(agent, env):
    """
    交互式演示
    
    Args:
        agent: 训练好的智能体
        env: 环境
    """
    print("交互式路径规划演示")
    print("按回车键观看智能体规划路径...")
    
    while True:
        input()
        
        state = env.reset()
        done = False
        step_count = 0
        
        print(f"\n开始新的路径规划...")
        env.render()
        
        while not done and step_count < 50:
            time.sleep(0.5)  # 暂停0.5秒
            
            action = agent.get_action(state)
            state, reward, done, _ = env.step(action)
            step_count += 1
            
            # 清屏并重新渲染
            import os
            os.system('cls' if os.name == 'nt' else 'clear')
            env.render()
            
            if done:
                if reward > 0:
                    print("🎉 成功到达目标！")
                else:
                    print("❌ 未能到达目标")
                break
        
        choice = input("\n继续演示？(y/n): ")
        if choice.lower() != 'y':
            break

if __name__ == "__main__":
    # 加载训练好的智能体
    agent = QLearningAgent(state_size=4, action_size=4)
    
    try:
        agent.load_q_table('models/q_table_final.npy')
        print("成功加载训练好的模型")
    except FileNotFoundError:
        print("未找到训练好的模型，请先运行 train.py")
        exit(1)
    
    # 创建环境
    env = PathPlanningEnv(grid_size=8, max_steps=100)
    
    # 可视化路径
    print("显示路径规划可视化...")
    visualize_path(agent, env, save_animation=True)
    
    # 交互式演示
    print("\n开始交互式演示...")
    interactive_demo(agent, env) 