#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
强化学习路径规划演示脚本
快速体验项目功能
"""

import numpy as np
from environment import PathPlanningEnv
from agent import QLearningAgent

def quick_demo():
    """快速演示"""
    print("🚀 强化学习路径规划演示")
    print("=" * 50)
    
    # 创建环境
    env = PathPlanningEnv(grid_size=6, max_steps=50)
    
    # 创建智能体
    agent = QLearningAgent(
        state_size=4,
        action_size=4,
        learning_rate=0.2,
        discount_factor=0.9,
        epsilon=1.0,
        epsilon_decay=0.99,
        epsilon_min=0.1
    )
    
    print("📊 开始训练...")
    print("网格大小: 6x6")
    print("训练回合: 500")
    print("-" * 30)
    
    # 快速训练
    for episode in range(500):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.get_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
        
        # 每100回合显示进度
        if (episode + 1) % 100 == 0:
            print(f"回合 {episode + 1}: 探索率={agent.epsilon:.3f}")
    
    print("\n✅ 训练完成！")
    print(f"最终探索率: {agent.epsilon:.3f}")
    print(f"Q表大小: {agent.get_q_table_size()}")
    
    # 演示智能体表现
    print("\n🎯 演示智能体表现...")
    print("-" * 30)
    
    success_count = 0
    for i in range(5):
        state = env.reset()
        done = False
        steps = 0
        
        print(f"\n演示 {i+1}:")
        env.render()
        
        while not done and steps < 30:
            action = agent.get_action(state)
            state, reward, done, _ = env.step(action)
            steps += 1
            
            if done:
                if reward > 0:
                    print(f"✅ 成功到达目标！步数: {steps}")
                    success_count += 1
                else:
                    print(f"❌ 未能到达目标。步数: {steps}")
                break
    
    success_rate = success_count / 5
    print(f"\n📈 演示结果:")
    print(f"成功率: {success_rate:.1%} ({success_count}/5)")
    
    if success_rate >= 0.6:
        print("🎉 智能体表现良好！")
    elif success_rate >= 0.4:
        print("👍 智能体表现一般，可以增加训练回合数")
    else:
        print("🤔 智能体需要更多训练")

def interactive_test():
    """交互式测试"""
    print("\n🎮 交互式测试模式")
    print("按回车键观看智能体规划路径...")
    
    # 创建环境和智能体
    env = PathPlanningEnv(grid_size=8, max_steps=100)
    agent = QLearningAgent(state_size=4, action_size=4)
    
    # 尝试加载训练好的模型
    try:
        agent.load_q_table('models/q_table_final.npy')
        print("✅ 加载了训练好的模型")
    except FileNotFoundError:
        print("⚠️  未找到训练好的模型，使用随机策略")
    
    while True:
        input("\n按回车键开始新的路径规划...")
        
        state = env.reset()
        done = False
        step_count = 0
        
        print("开始路径规划...")
        env.render()
        
        while not done and step_count < 50:
            import time
            time.sleep(0.3)
            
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
        
        choice = input("\n继续测试？(y/n): ")
        if choice.lower() != 'y':
            break

if __name__ == "__main__":
    print("选择演示模式:")
    print("1. 快速演示 (训练500回合)")
    print("2. 交互式测试 (需要先训练)")
    print("3. 退出")
    
    choice = input("请输入选择 (1-3): ")
    
    if choice == "1":
        quick_demo()
    elif choice == "2":
        interactive_test()
    elif choice == "3":
        print("再见！")
    else:
        print("无效选择，运行快速演示...")
        quick_demo() 