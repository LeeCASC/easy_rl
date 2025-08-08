#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试训练好的智能体
"""

import numpy as np
from environment import PathPlanningEnv
from agent import QLearningAgent

def test_trained_agent():
    """测试训练好的智能体"""
    print("🤖 测试训练好的Q-learning智能体")
    print("=" * 50)
    
    # 创建智能体
    agent = QLearningAgent(state_size=4, action_size=4)
    
    try:
        # 加载训练好的模型
        agent.load_q_table('models/q_table_final.npy')
        print("✅ 成功加载训练好的模型")
        print(f"Q表大小: {agent.get_q_table_size()}")
    except FileNotFoundError:
        print("❌ 未找到训练好的模型，请先运行训练")
        return
    
    # 创建环境
    env = PathPlanningEnv(grid_size=6, max_steps=50)
    
    print(f"\n🎯 开始测试 (10回合)...")
    print("-" * 30)
    
    success_count = 0
    total_rewards = []
    path_lengths = []
    
    for episode in range(10):
        state = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        print(f"\n回合 {episode + 1}:")
        print("初始状态:")
        env.render()
        
        while not done and steps < 30:
            # 选择动作（不探索，只利用学到的策略）
            action = agent.get_action(state)
            state, reward, done, _ = env.step(action)
            total_reward += reward
            steps += 1
            
            if done:
                if reward > 0:
                    print(f"✅ 成功到达目标！步数: {steps}, 奖励: {total_reward:.2f}")
                    success_count += 1
                else:
                    print(f"❌ 未能到达目标。步数: {steps}, 奖励: {total_reward:.2f}")
                break
        
        total_rewards.append(total_reward)
        path_lengths.append(steps)
    
    # 计算统计结果
    success_rate = success_count / 10
    avg_reward = np.mean(total_rewards)
    avg_steps = np.mean(path_lengths)
    
    print(f"\n📊 测试结果统计:")
    print(f"成功率: {success_rate:.1%} ({success_count}/10)")
    print(f"平均奖励: {avg_reward:.2f}")
    print(f"平均步数: {avg_steps:.1f}")
    
    if success_rate >= 0.5:
        print("🎉 智能体表现优秀！")
    elif success_rate >= 0.3:
        print("👍 智能体表现良好！")
    elif success_rate >= 0.1:
        print("👌 智能体表现一般，可以继续训练")
    else:
        print("🤔 智能体需要更多训练")

def show_single_episode():
    """展示单个回合的详细过程"""
    print("\n🎬 展示单个回合的详细过程")
    print("=" * 50)
    
    # 创建智能体和环境
    agent = QLearningAgent(state_size=4, action_size=4)
    agent.load_q_table('models/q_table_final.npy')
    env = PathPlanningEnv(grid_size=6, max_steps=50)
    
    state = env.reset()
    total_reward = 0
    steps = 0
    done = False
    
    print("初始状态:")
    env.render()
    
    while not done and steps < 20:
        action = agent.get_action(state)
        state, reward, done, _ = env.step(action)
        total_reward += reward
        steps += 1
        
        print(f"\n步骤 {steps}: 动作={action} (上/下/左/右), 奖励={reward:.2f}")
        env.render()
        
        if done:
            if reward > 0:
                print(f"🎉 成功到达目标！总奖励: {total_reward:.2f}")
            else:
                print(f"❌ 游戏结束。总奖励: {total_reward:.2f}")
            break

if __name__ == "__main__":
    test_trained_agent()
    
    choice = input("\n是否查看单个回合的详细过程？(y/n): ")
    if choice.lower() == 'y':
        show_single_episode() 