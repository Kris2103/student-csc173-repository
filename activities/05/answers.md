# Ask, Verify, Teach: Deep RL
Pair number: ·  Partner 1: (name, student ID, AI tool) ·  Partner 2: (Kristelle Marie M. Ybanez, 2022-1242, ChatGPT)

## Warm-up (each partner, before comparing)
Elia: W1 … W2 … W3 …

Kristelle:

**W1.** In supervised learning someone gives you the right answer. What does a reinforcement learning agent get instead?
> Instead of getting the right answer, the agent just gets a reward (points or a penalty) after trying an action, so it has to figure out what works by trial and error.

**W2.** An agent can get +2 now or +10 nine steps later. Guess the discount factor γ at which it stops waiting for the +10: γ ≈ ____
> $\gamma \approx \mathbf{0.836}$ (around $0.84$). Since $+10$ is 9 steps away, we can set $10 \times \gamma^9 = 2$, which gives $\gamma = 0.2^{1/9} \approx 0.836$.

**W3.** In a 3×3 grid where every move has a 10% chance to slip, would you rather walk next to a cliff or take a longer path through the middle? Why?
> I’d take the longer path through the middle. Walking next to the cliff is shorter, but with a 10% chance to slip on each move, one unlucky slip off the edge loses way too many points. Taking a few extra safe steps is worth it.

## Station A (Elia)
Explore: A1 … A2 … A3 …
Verify: (each checkable AI answer, ✅/❌ and why)
Summary (3 bullets):
Quiz question for Partner 2 (answer at the bottom of this file):

## Station B (Kristelle)
Explore:

B1. Slide 11: with the deterministic policy, sample 100 actions. Then switch to stochastic with π(Right∣s₅) = 0.7 and sample 100 twice. Record the counts each time.
> Deterministic
>
> 100 samples · last action: Right · Right 100%, Up 0%

> Stochastic:
> 
> 100 samples · last action: Right · Right 71%, Up 29%
>
> 200 samples · last action: Right · Right 68%, Up 32%

B2. Slide 11: set π(Right∣s₅) to 0.5, then to 1.0. What happens to the arrows on the grid?
> At π(Right∣s₅) = 0.5:
> Two arrows appear from s₅ (Right 0.50 and Up 0.50) with equal thickness and brightness.

> At π(Right∣s₅) = 1.0:
> The Up arrow disappears (π(Up∣s₅) = 0.00), leaving only a single thick, bright Right (1.00) arrow.

B3. Slide 12: in the maze picture, every step costs −1. What is the value of the cell right next to the trophy? Of the cell where the agent starts? What does a value of −8 mean in steps?
> Cell right next to the trophy: −1
>
> Cell where the agent starts: −7
> 
> Meaning of −8: The agent is 8 steps away from the trophy (specifically, in the dead-end cell at the bottom of the left branch, which takes 8 steps to reach the goal).

**Verify**

- **Difference between $V^\pi(s)$ and $Q^\pi(s,a)$ & action selection without transition probabilities:** 
✅ Accurate — clearly distinguishes state-value functions (evaluating a state) from action-value functions (evaluating a specific state–action pair) using grid examples, and correctly shows that $Q$ allows direct $\arg\max_a Q^\pi(s,a)$ action selection without transition probabilities while $V$ alone requires one-step lookahead using transition and reward probabilities (matching Slide 12).

- **"How many will be Right?" (AI said ~70 vs. B1 counts of 71 and 65):** 
✅ Accurate — saying "approximately 70" gives the expected value ($100 \times 0.7 = 70$) while accounting for random sampling variance across runs, which aligns with our B1 counts of 71 on the first 100 samples and 65 on the second 100 samples (136/200 = 68% overall).

- **Trial-and-error robot (model-free vs. model-based):** 
✅ Accurate — correctly classifies a direct trial-and-error robot without an internal environment model as model-free, identifies transition and reward models plus planning as what it needs to become model-based, and notes that model-based agents can still use trial-and-error to learn their model.

**Summary (3 bullets):**

- Policies map states to actions—deterministically selecting a single action or stochastically sampling across action probabilities (where $\pi(\text{Right}\mid s_5) = 0.7$ fluctuates around the expected 70 across 100-trial runs).

- State-value functions ($V^\pi(s)$) evaluate states, whereas action-value functions ($Q^\pi(s,a)$) evaluate state–action pairs, allowing direct greedy selection via $\arg\max_a Q^\pi(s,a)$ without transition probabilities.

- Model-free agents learn optimal behavior directly from trial-and-error experience, while model-based agents learn or use internal transition $P(s'\mid s,a)$ and reward $R(s,a)$ models to plan ahead.

**Quiz question for Elia:**

Why does knowing $Q^\pi(s,a)$ allow an agent to choose the best action without knowing environment transition probabilities $P(s'\mid s,a)$, whereas $V^\pi(s)$ alone cannot?

## Station C (Elia)
(same headings)

## Station D (Kristelle)
Explore:

D1. Slide 22: press Show the greedy action per state. Write the greedy policy. Which state is a tie?
> Greedy policy: s₁ → Left · s₂ → Right · s₃ → tie (either) · s₄ → Left

> State with a tie: s₃ (both Left and Right have a Q-value of 0.0)


D2. Slide 23: set the grid side to 100 and record the number of Q-values. Set the screen pixels to 84 × 84 and record the number of possible states.
> Grid world 100×100: 10,000 states × 4 actions = 40,000 Q-values (156.3 KB as 32-bit floats). Big, but it fits.

> Screen of 84×84 grey pixels (256 levels): $256^{7,056} \approx 10^{16,992}$ possible states. This is one 84×84 Atari frame, the input size DQN used. More than the ~$10^{80}$ atoms in the observable universe.

D3. Slide 24: step through the actor and critic. Which network outputs a single number, and which outputs a probability for each action?

> Network that outputs a single number: **B. Value Network ("critic")** — outputs one number: $V(s) \approx 7.3$ (the expected return from the current state).

> Network that outputs a probability for each action: **A. Policy Network ("actor")** — outputs $\pi(a \mid s)$ for every action (Left `0.1`, Right `0.7`, Jump `0.2`).


D4. Slide 27: highlight Actor-Critic. Which algorithms light up?
> PPO, DDPG, and SAC.

**Verify**

- **84×84 grayscale image count vs. Slide 23:** ✅ Accurate — $84 \times 84 = 7,056$ pixels gives $256^{7,056} = 10^{7,056 \log_{10}(256)} \approx 10^{16,992.54}$ (or $\approx 10^{16,993}$), matching Slide 23's $\approx 10^{16,992}$ scale.

- **DQN, experience replay/target networks, and REINFORCE vs. Slide 26:** ✅ Accurate — matches Slide 26's Key Advantage and Key Disadvantage columns: DQN is limited to discrete actions because taking $\arg\max_a Q(s,a)$ over continuous actions isn't direct; replay breaks correlation/reuses data and target networks stabilize targets; REINFORCE has high variance due to full noisy episodic returns ($G_t$).

- **Robot-arm algorithm choice vs. Slide 27:** ✅ Accurate — recommending SAC matches Slide 27's *"State-of-the-art for continuous robotics and locomotion tasks"* for smooth continuous joint movement, and noting DDPG aligns with Slide 27's explicit *"operating a robotic arm"* example.

**Summary (3 bullets):**

- Greedy policies choose the highest-value action per state (breaking ties when action values match), while high-dimensional inputs like 84×84 grayscale images ($\approx 10^{16,992.54}$ states) make tabular Q-tables impossible without neural function approximation.

- Value-based methods like DQN work best for discrete actions and rely on experience replay and target networks for stability, whereas policy-based REINFORCE handles continuous spaces but suffers from high variance due to full episodic returns ($G_t$).

- Actor-Critic architectures combine an Actor (policy network) and Critic (value network) so algorithms like SAC and DDPG can learn smooth, stable continuous control for tasks like robotic arm reaching.


**Question question for Elia:** Why does a robot arm reaching for a cup usually favor an Actor-Critic algorithm like SAC or DDPG over DQN, and what do experience replay and target networks help with?
>**Answer:** 

## Teach-backs
For each station: the claim the listener checked, slide, ✅/❌, listener's initials; the quiz answer and whether it was right.

## Catch the AI
Prompt: · What the AI said: · Why it's wrong (slide and numbers):

## Exit ticket (each partner alone, no AI)
Elia: E1 … E2 … E3 … E4 …

Kristelle: E1 … E2 … E3 … E4 …

## Quiz answers