# AI logs
## Partner 1 (tool: …)
| # | Station | Prompt | Answer in 1–2 lines | ✅ / ❌ / ❓ |
|---|---|---|---|---|

## Kristelle (tool: ChatGPT)
| # | Station | Prompt | Answer in 1–2 lines | ✅ / ❌ / ❓ |
|---|---|---|---|---|
| 1 | B | Difference between Vπ(s) and Qπ(s,a) with a small grid example, and why an agent with Q needs no transition probabilities while V does | V(s) evaluates a state while Q(s,a) evaluates a state–action pair; Q enables direct argmax action selection without transition probabilities, whereas V alone requires one-step lookahead using transition and reward dynamics. | ✅ |
| 2 | B | If π(Right\|s₅) = 0.7 and π(Up\|s₅) = 0.3, and the agent samples 100 actions, how many will be Right? | The expected count is 100 × 0.7 = 70 Right (and 30 Up), or approximately 70 because stochastic sampling varies randomly across runs. | ✅ |
| 3 | B | Is a trial-and-error robot model-based or model-free, and what does it need to become model-based? | A robot learning directly from trial-and-error without an environment model is model-free; to become model-based, it needs transition and reward models to predict outcomes and plan ahead. | ✅ |