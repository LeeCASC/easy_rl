import numpy as np
import random

class QLearningAgent:
    """
    Q-learning智能体
    使用Q-learning算法学习最优策略
    """
    
    def __init__(self, state_size, action_size, learning_rate=0.1, 
                 discount_factor=0.95, epsilon=1.0, epsilon_decay=0.995, 
                 epsilon_min=0.01):
        """
        初始化Q-learning智能体
        
        Args:
            state_size: 状态空间大小
            action_size: 动作空间大小
            learning_rate: 学习率
            discount_factor: 折扣因子
            epsilon: 探索率
            epsilon_decay: 探索率衰减
            epsilon_min: 最小探索率
        """
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # 初始化Q表
        self.q_table = {}
    
    def _get_state_key(self, state):
        """将状态转换为字符串键"""
        return tuple(state)
    
    def get_action(self, state):
        """
        根据当前状态选择动作
        
        Args:
            state: 当前状态
            
        Returns:
            action: 选择的动作
        """
        state_key = self._get_state_key(state)
        
        # 如果状态不在Q表中，初始化它
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_size)
        
        # ε-贪婪策略
        if random.random() < self.epsilon:
            # 探索：随机选择动作
            action = random.randrange(self.action_size)
        else:
            # 利用：选择Q值最大的动作
            action = np.argmax(self.q_table[state_key])
        
        return action
    
    def learn(self, state, action, reward, next_state, done):
        """
        更新Q值
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一个状态
            done: 是否结束
        """
        state_key = self._get_state_key(state)
        next_state_key = self._get_state_key(next_state)
        
        # 如果状态不在Q表中，初始化它
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_size)
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(self.action_size)
        
        # Q-learning更新公式
        current_q = self.q_table[state_key][action]
        
        if done:
            # 如果游戏结束，没有下一个状态的最大Q值
            max_next_q = 0
        else:
            # 下一个状态的最大Q值
            max_next_q = np.max(self.q_table[next_state_key])
        
        # Q-learning更新规则
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * max_next_q - current_q
        )
        
        self.q_table[state_key][action] = new_q
        
        # 更新探索率
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def save_q_table(self, filename):
        """保存Q表到文件"""
        np.save(filename, self.q_table)
    
    def load_q_table(self, filename):
        """从文件加载Q表"""
        self.q_table = np.load(filename, allow_pickle=True).item()
    
    def get_q_table_size(self):
        """获取Q表大小"""
        return len(self.q_table) 