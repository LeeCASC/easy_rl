import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

from environment import PathPlanningEnv
from agent import QLearningAgent

def train_agent(episodes=1000, grid_size=10, max_steps=100, 
                learning_rate=0.1, discount_factor=0.95, 
                epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01,
                render_every=100, save_every=100):
    """
    训练Q-learning智能体
    
    Args:
        episodes: 训练回合数
        grid_size: 网格大小
        max_steps: 每回合最大步数
        learning_rate: 学习率
        discount_factor: 折扣因子
        epsilon: 初始探索率
        epsilon_decay: 探索率衰减
        epsilon_min: 最小探索率
        render_every: 每隔多少回合渲染一次
        save_every: 每隔多少回合保存一次模型
    """
    
    # 创建环境
    env = PathPlanningEnv(grid_size=grid_size, max_steps=max_steps)
    
    # 创建智能体
    agent = QLearningAgent(
        state_size=4,  # 智能体x, y, 目标x, y
        action_size=4,  # 上、下、左、右
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min
    )
    
    # 记录训练数据
    episode_rewards = []
    episode_lengths = []
    success_rate = []
    recent_successes = 0
    
    print(f"开始训练 {episodes} 回合...")
    print(f"网格大小: {grid_size}x{grid_size}")
    print(f"学习率: {learning_rate}")
    print(f"折扣因子: {discount_factor}")
    print(f"初始探索率: {epsilon}")
    print("-" * 50)
    
    for episode in tqdm(range(episodes), desc="训练进度"):
        state = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        while not done:
            # 选择动作
            action = agent.get_action(state)
            
            # 执行动作
            next_state, reward, done, _ = env.step(action)
            
            # 学习
            agent.learn(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            steps += 1
        
        # 记录数据
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        
        # 计算成功率（最近100回合）
        if total_reward > 0:  # 成功到达目标
            recent_successes += 1
        
        if (episode + 1) % 100 == 0:
            current_success_rate = recent_successes / 100
            success_rate.append(current_success_rate)
            recent_successes = 0
            
            print(f"回合 {episode + 1}: 平均奖励={np.mean(episode_rewards[-100]):.2f}, "
                  f"成功率={current_success_rate:.2f}, ε={agent.epsilon:.3f}")
        
        # 渲染环境
        if (episode + 1) % render_every == 0:
            print(f"\n回合 {episode + 1} 的最终状态:")
            env.render()
        
        # 保存模型
        if (episode + 1) % save_every == 0:
            if not os.path.exists('models'):
                os.makedirs('models')
            agent.save_q_table(f'models/q_table_episode_{episode + 1}.npy')
    
    # 保存最终模型
    if not os.path.exists('models'):
        os.makedirs('models')
    agent.save_q_table('models/q_table_final.npy')
    
    print(f"\n训练完成！")
    print(f"最终探索率: {agent.epsilon:.3f}")
    print(f"Q表大小: {agent.get_q_table_size()}")
    
    return agent, episode_rewards, episode_lengths, success_rate

def plot_training_results(episode_rewards, episode_lengths, success_rate):
    """绘制训练结果"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 绘制奖励曲线
    axes[0, 0].plot(episode_rewards)
    axes[0, 0].set_title('每回合奖励')
    axes[0, 0].set_xlabel('回合')
    axes[0, 0].set_ylabel('奖励')
    axes[0, 0].grid(True)
    
    # 绘制平均奖励曲线（滑动窗口）
    window_size = 100
    if len(episode_rewards) >= window_size:
        moving_avg = np.convolve(episode_rewards, np.ones(window_size)/window_size, mode='valid')
        axes[0, 1].plot(range(window_size-1, len(episode_rewards)), moving_avg)
        axes[0, 1].set_title(f'平均奖励 (滑动窗口={window_size})')
        axes[0, 1].set_xlabel('回合')
        axes[0, 1].set_ylabel('平均奖励')
        axes[0, 1].grid(True)
    
    # 绘制步数曲线
    axes[1, 0].plot(episode_lengths)
    axes[1, 0].set_title('每回合步数')
    axes[1, 0].set_xlabel('回合')
    axes[1, 0].set_ylabel('步数')
    axes[1, 0].grid(True)
    
    # 绘制成功率曲线
    if success_rate:
        axes[1, 1].plot(range(100, len(episode_rewards) + 1, 100), success_rate)
        axes[1, 1].set_title('成功率 (每100回合)')
        axes[1, 1].set_xlabel('回合')
        axes[1, 1].set_ylabel('成功率')
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def test_agent(agent, env, episodes=10):
    """测试训练好的智能体"""
    print(f"\n测试智能体 {episodes} 回合...")
    
    success_count = 0
    total_rewards = []
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            # 使用训练好的策略（不探索）
            action = agent.get_action(state)
            state, reward, done, _ = env.step(action)
            total_reward += reward
        
        total_rewards.append(total_reward)
        if total_reward > 0:
            success_count += 1
        
        print(f"测试回合 {episode + 1}: 奖励={total_reward:.2f}")
    
    success_rate = success_count / episodes
    avg_reward = np.mean(total_rewards)
    
    print(f"\n测试结果:")
    print(f"成功率: {success_rate:.2f} ({success_count}/{episodes})")
    print(f"平均奖励: {avg_reward:.2f}")
    
    return success_rate, avg_reward

if __name__ == "__main__":
    # 训练参数
    EPISODES = 2000
    GRID_SIZE = 8
    MAX_STEPS = 100
    LEARNING_RATE = 0.1
    DISCOUNT_FACTOR = 0.95
    EPSILON = 1.0
    EPSILON_DECAY = 0.999
    EPSILON_MIN = 0.01
    
    # 开始训练
    agent, rewards, lengths, success_rate = train_agent(
        episodes=EPISODES,
        grid_size=GRID_SIZE,
        max_steps=MAX_STEPS,
        learning_rate=LEARNING_RATE,
        discount_factor=DISCOUNT_FACTOR,
        epsilon=EPSILON,
        epsilon_decay=EPSILON_DECAY,
        epsilon_min=EPSILON_MIN,
        render_every=500,
        save_every=500
    )
    
    # 绘制训练结果
    plot_training_results(rewards, lengths, success_rate)
    
    # 测试智能体
    env = PathPlanningEnv(grid_size=GRID_SIZE, max_steps=MAX_STEPS)
    test_agent(agent, env, episodes=10) 