import numpy as np
import matplotlib.pyplot as plt

class Bandit:
    def __init__(self, num_arms):

        self.num_arms = num_arms
        self.arms = np.random.rand(num_arms)*3
        self.best_arm = np.argmax(self.arms)

    def sample(self, arm):
        return np.random.normal(self.arms[arm], 1)

def epsilon_solve(bandit: Bandit, episodes: int, epsilon: float) -> tuple[list[float], list[int]]:

    rewards = []
    best_arms = []

    arm_values = np.zeros_like(bandit.arms)
    arm_counts = np.zeros_like(bandit.arms)

    for _ in range(episodes):

        cut = np.random.uniform() > epsilon

        if cut:
            chosen_arm = np.argmax(arm_values)

        else:
            chosen_arm = np.random.randint(0, bandit.num_arms)

        reward = bandit.sample(chosen_arm)

        n = arm_counts[chosen_arm]

        arm_values[chosen_arm] *= n/(n+1)
        arm_values[chosen_arm] += reward/(n+1)

        arm_counts[chosen_arm] += 1

        rewards.append(reward)
        best_arms.append(chosen_arm == bandit.best_arm)

    return np.array(rewards), np.array(best_arms)

def decaying_epsilon_solve(bandit: Bandit, episodes: int, epsilon_0: float = 0.5, decaying_function: function = lambda epsilon, t: 1/np.sqrt(t)) -> tuple[list[float], list[int]]:

    rewards = []
    best_arms = []

    arm_values = np.zeros_like(bandit.arms)
    arm_counts = np.zeros_like(bandit.arms)

    epsilon = epsilon_0

    for t in range(episodes):

        cut = np.random.uniform() > epsilon

        if cut:

            chosen_arm = np.argmax(arm_values)

        else:

            chosen_arm = np.random.randint(0, bandit.num_arms)

        reward = bandit.sample(chosen_arm)

        n = arm_counts[chosen_arm]

        arm_values[chosen_arm] *= n/(n+1)
        arm_values[chosen_arm] += reward/(n+1)

        arm_counts[chosen_arm] += 1

        rewards.append(reward)
        best_arms.append(chosen_arm == bandit.best_arm)

        epsilon = decaying_function(epsilon, t)

    return np.array(rewards), np.array(best_arms)
         
def ucb_solve(bandit: Bandit, episodes: int, confidence_level: float = 2.5) -> tuple[list[float], list[int]]:

    rewards = []
    best_arms = []

    arm_values = np.zeros_like(bandit.arms)
    arm_counts = np.zeros_like(bandit.arms)

    for t in range(episodes):

        ucb = arm_values + confidence_level*np.sqrt(np.log(t)/arm_counts)

        chosen_arm = np.argmax(ucb)

        reward = bandit.sample(chosen_arm)

        n = arm_counts[chosen_arm]

        arm_values[chosen_arm] *= n/(n+1)
        arm_values[chosen_arm] += reward/(n+1)

        arm_counts[chosen_arm] += 1

        rewards.append(reward)
        best_arms.append(chosen_arm == bandit.best_arm)

    return np.array(rewards), np.array(best_arms)

def gradient_solve(bandit: Bandit, episodes: int, step_size: float = 0.01) -> tuple[list[float], list[int]]:

    rewards = []
    best_arms = []

    avg_reward = 0
    arm_preferences = np.zeros_like(bandit.arms)
    arm_idxs = range(bandit.num_arms)

    for t in range(episodes):

        total_exp = sum(np.exp(arm_preferences))
        probs = np.exp(arm_preferences)/total_exp

        chosen_arm = np.random.choice(arm_idxs, p=probs)

        reward = bandit.sample(chosen_arm)

        avg_reward *= t/(t+1)
        avg_reward += reward/(t+1)

        for arm in arm_idxs:
            if arm == chosen_arm:
                arm_preferences[arm] += step_size * (reward - avg_reward) * (1 - probs[arm])
            else:
                arm_preferences[arm] -= step_size * (reward - avg_reward) * probs[arm]

        rewards.append(reward)
        best_arms.append(chosen_arm == bandit.best_arm)

    return np.array(rewards), np.array(best_arms)

def run_experiment(num_arms: int, solver: function, num_runs: int, episodes_per_run: int, plot: bool = True, **kwargs) -> dict:

    avg_rewards = np.array([0]*episodes_per_run, dtype=float)
    optimal_choice_proportion = np.array([0]*episodes_per_run, dtype=float)

    for _ in range(num_runs):

        bandit = Bandit(num_arms)

        rewards, best_choices = solver(bandit, episodes_per_run, **kwargs)

        avg_rewards += rewards
        optimal_choice_proportion += best_choices

    avg_rewards /= num_runs
    optimal_choice_proportion /= num_runs
    optimal_choice_proportion *= 100

    if plot:

        fig, ax = plt.subplots(1, 2)

        color1 = 'red'
        ax[0].set_xlabel('steps')
        ax[0].set_ylabel('reward', color = color1)
        ax[0].grid()
        ax[0].plot(avg_rewards, color=color1)
        ax[0].tick_params(axis='y', color=color1)
        ax[0].set_title('Average reward per step')

        color2 = 'blue'
        ax[1].set_xlabel('steps')
        ax[1].set_ylabel('proportion of optimal choices')
        ax[1].grid()
        ax[1].plot(optimal_choice_proportion, color=color2)
        ax[1].tick_params(axis='y', color=color2)
        ax[1].set_title('Proportion of optimal choices per step')

        fig.tight_layout()
        plt.show()

    return {
        'avg_rewards': avg_rewards,
        'optimal_choice_proportion': optimal_choice_proportion
    }

        


        

