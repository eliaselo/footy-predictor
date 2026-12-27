# Goals, half-time and side bets: accuracy

Every season predicted by a version trained only on earlier seasons (`python -m footy markets`).

- **right**: how often the likeliest answer happened. **app said**: the chance it gave that answer. The two should match.
- **always the usual answer**: score from giving the most common past answer every time.
- Log loss judges the chances themselves; lower is better.

| prediction                   |   matches | right   | app said   | always the usual answer   |   log loss |   log loss, past averages |
|:-----------------------------|----------:|:--------|:-----------|:--------------------------|-----------:|--------------------------:|
| Full-time result             |     13201 | 53.7%   | 53.2%      | 43.2%                     |     0.9718 |                    1.0744 |
| Double chance                |     13201 | 79.3%   | 79.1%      | 74.9%                     |     0.5689 |                    0.6243 |
| Draw no bet                  |      9881 | 71.7%   | 70.7%      | 57.7%                     |     0.5569 |                    0.6819 |
| Both teams score             |     13201 | 56.5%   | 56.4%      | 54.6%                     |     0.6804 |                    0.689  |
| Goals: over or under 1.5     |     13201 | 77.6%   | 78.1%      | 77.6%                     |     0.5191 |                    0.5319 |
| Goals: over or under 2.5     |     13201 | 59.0%   | 58.2%      | 53.5%                     |     0.6695 |                    0.6908 |
| Goals: over or under 3.5     |     13201 | 69.1%   | 68.7%      | 68.7%                     |     0.5987 |                    0.6213 |
| Half-time result             |     13201 | 45.6%   | 45.4%      | 39.9%                     |     1.0316 |                    1.0848 |
| A goal before half time      |     13201 | 71.8%   | 70.2%      | 71.8%                     |     0.5871 |                    0.5955 |
| Half time: over or under 1.5 |     13201 | 64.3%   | 65.6%      | 64.2%                     |     0.6416 |                    0.6531 |
| Exact full-time score        |     13201 | 13.2%   | 13.1%      | 12.0%                     |            |                           |
| Exact half-time score        |     13201 | 29.0%   | 30.3%      | 28.2%                     |            |                           |

Being right often is not the same as profit: likely bets pay little. None of these has been shown to beat a bookmaker. We have no past prices for both teams to score or half-time bets, so those can't be tested for profit, and the app never marks them as value.
