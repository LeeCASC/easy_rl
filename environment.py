import numpy as np
import gym
from gym import spaces

class PathPlanningEnv(gym.Env):
    """
    路径规划环境
    智能体需要从起点到达终点，避开障碍物
    """
    
    def __init__(self, grid_size=10, max_steps=100):
        super(PathPlanningEnv, self).__init__()
        
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.current_step = 0
        
        # 定义动作空间：上、下、左、右
        self.action_space = spaces.Discrete(4)
        
        # 定义观察空间：当前位置和目标位置
        self.observation_space = spaces.Box(
            low=0, high=grid_size-1, shape=(4,), dtype=np.int32
        )
        
        # 动作映射
        self.actions = {
            0: (-1, 0),  # 上
            1: (1, 0),   # 下
            2: (0, -1),  # 左
            3: (0, 1)    # 右
        }
        
        # 初始化环境
        self.reset()
    
    def reset(self):
        """重置环境"""
        self.current_step = 0
        
        # 创建网格
        self.grid = np.zeros((self.grid_size, self.grid_size))
        
        # 随机放置障碍物（20%的格子）
        num_obstacles = int(self.grid_size * self.grid_size * 0.2)
        obstacle_positions = np.random.choice(
            self.grid_size * self.grid_size, 
            num_obstacles, 
            replace=False
        )
        
        for pos in obstacle_positions:
            row, col = pos // self.grid_size, pos % self.grid_size
            self.grid[row, col] = 1  # 1表示障碍物
        
        # 设置起点和终点
        self.start_pos = (0, 0)
        self.goal_pos = (self.grid_size-1, self.grid_size-1)
        
        # 确保起点和终点不是障碍物
        self.grid[self.start_pos] = 0
        self.grid[self.goal_pos] = 0
        
        # 设置智能体位置
        self.agent_pos = list(self.start_pos)
        
        return self._get_observation()
    
    def _get_observation(self):
        """获取当前状态观察"""
        return np.array([
            self.agent_pos[0], self.agent_pos[1],
            self.goal_pos[0], self.goal_pos[1]
        ], dtype=np.int32)
    
    def step(self, action):
        """执行一步动作"""
        self.current_step += 1
        
        # 获取动作对应的移动方向
        dx, dy = self.actions[action]
        new_x = self.agent_pos[0] + dx
        new_y = self.agent_pos[1] + dy
        
        # 检查是否超出边界
        if (new_x < 0 or new_x >= self.grid_size or 
            new_y < 0 or new_y >= self.grid_size):
            reward = -10  # 撞墙惩罚
            done = False
        # 检查是否撞到障碍物
        elif self.grid[new_x, new_y] == 1:
            reward = -10  # 撞障碍物惩罚
            done = False
        else:
            # 更新智能体位置
            self.agent_pos = [new_x, new_y]
            
            # 检查是否到达目标
            if self.agent_pos == list(self.goal_pos):
                reward = 100  # 到达目标奖励
                done = True
            else:
                # 计算到目标的距离奖励
                distance = abs(new_x - self.goal_pos[0]) + abs(new_y - self.goal_pos[1])
                reward = -distance * 0.1  # 距离越近奖励越高
                done = False
        
        # 检查是否超过最大步数
        if self.current_step >= self.max_steps:
            done = True
            reward = -50  # 超时惩罚
        
        return self._get_observation(), reward, done, {}
    
    def render(self, mode='human'):
        """渲染环境"""
        grid_display = self.grid.copy()
        grid_display[self.agent_pos[0], self.agent_pos[1]] = 2  # 智能体位置
        grid_display[self.goal_pos[0], self.goal_pos[1]] = 3    # 目标位置
        
        print("=" * (self.grid_size * 2 + 1))
        for row in grid_display:
            print("|", end="")
            for cell in row:
                if cell == 0:
                    print(" |", end="")
                elif cell == 1:
                    print("█|", end="")
                elif cell == 2:
                    print("A|", end="")
                elif cell == 3:
                    print("G|", end="")
            print()
        print("=" * (self.grid_size * 2 + 1))
        print(f"智能体位置: {self.agent_pos}")
        print(f"目标位置: {self.goal_pos}")
        print(f"步数: {self.current_step}")
        print() 