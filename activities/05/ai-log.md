# AI logs
## Elia (tool: Gemini)
| # | Station | Prompt | Answer in 1–2 lines | ✅ / ❌ / ❓ |
|---|---|---|---|---|
| 2 | A | Compute G₀ for R₁=0, R₂=+1, R₃=+5, R₄=0, R₅=+10 with γ=0.9 | Calculated each discounted term and summed them to get G₀ = 11.511. | ✅ |
| 3 | A | Why is the reward for action Aₜ written as Rₜ₊₁ and not Rₜ? | Because the reward is received after the action is taken, arriving alongside the next state Sₜ₊₁. | ✅ |
| 4 | C | Compute Q(s₈, a) for Right, Up, Left, Down with 10% slip shared equally and V=0 | Calculated expected values term by term: Right = 9.00, Up = 0.50, Left = 0.50, Down = -0.57. | ✅ |
| 5 | C | Explain why the best action in s₃ changes from Down to Left when s₆ is a -10 cliff | Down has a 90% chance of hitting the -10 cliff, so Left to s₂ gives a higher expected return. | ✅ |
| 6 | C | Why does Slide 18 say V(s₉) = 10 but use 0.0 for s₉'s future value? | Because s₉ is a terminal state: you get +10 on entry, then the episode ends with 0 future reward. | ✅ |


## Kristelle (tool: ChatGPT)
| # | Station | Prompt | Answer in 1–2 lines | ✅ / ❌ / ❓ |
|---|---|---|---|---|
| 1 | B | Difference between Vπ(s) and Qπ(s,a) with a small grid example, and why an agent with Q needs no transition probabilities while V does | V(s) evaluates a state while Q(s,a) evaluates a state–action pair; Q enables direct argmax action selection without transition probabilities, whereas V alone requires one-step lookahead using transition and reward dynamics. | ✅ |
| 2 | B | If π(Right\|s₅) = 0.7 and π(Up\|s₅) = 0.3, and the agent samples 100 actions, how many will be Right? | The expected count is 100 × 0.7 = 70 Right (and 30 Up), or approximately 70 because stochastic sampling varies randomly across runs. | ✅ |
| 3 | B | Is a trial-and-error robot model-based or model-free, and what does it need to become model-based? | A robot learning directly from trial-and-error without an environment model is model-free; to become model-based, it needs transition and reward models to predict outcomes and plan ahead. | ✅ |
| 4 | D | Explain in simple terms (under 80 words each): (1) why DQN is restricted to discrete actions, (2) experience replay and target networks in DQN, and (3) why REINFORCE has high variance. | DQN cannot take argmax over infinitely many continuous actions; experience replay breaks correlation/reuses data while target networks stabilize targets; REINFORCE uses full noisy episodic returns, causing high gradient variance. | ✅ |
| 5 | D | How many different 84×84 grayscale images exist with 256 levels, as a power of 10 with steps shown? | Calculated 84 × 84 = 7,056 pixels and 256^7,056 via logarithms to get ~10^16,992.54 (or ~10^16,993), showing why tabular Q-learning cannot store all image states. | ✅ |
| 6 | D | Which algorithm from Slide 27 would you choose to teach a robot arm to reach for a cup, and why? | Chose SAC for smooth continuous joint control, entropy exploration, and sample efficiency; fits Slide 27's continuous robotics use case (with DDPG also explicitly noting robotic arm control). | ✅ |