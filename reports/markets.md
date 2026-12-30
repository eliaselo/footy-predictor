# Goals, half-time and side bets: accuracy

Every season predicted by a version trained only on earlier seasons (`python -m footy markets`).

- **right**: how often the likeliest answer happened. **app said**: the chance it gave that answer. The two should match.
- **always the usual answer**: score from giving the most common past answer every time.
- Log loss judges the chances themselves; lower is better.

| prediction                     |   matches | right   | app said   | always the usual answer   |   log loss |   log loss, past averages |
|:-------------------------------|----------:|:--------|:-----------|:--------------------------|-----------:|--------------------------:|
| Full-time result               |     13211 | 53.7%   | 53.2%      | 43.2%                     |     0.9719 |                    1.0745 |
| Double chance                  |     13211 | 79.4%   | 79.1%      | 74.8%                     |     0.5689 |                    0.6243 |
| Draw no bet                    |      9888 | 71.7%   | 70.7%      | 57.7%                     |     0.5568 |                    0.6819 |
| Both teams score               |     13211 | 56.4%   | 56.4%      | 54.6%                     |     0.6804 |                    0.689  |
| Goals: over or under 1.5       |     13211 | 77.6%   | 78.1%      | 77.6%                     |     0.5191 |                    0.5319 |
| Goals: over or under 2.5       |     13211 | 59.0%   | 58.2%      | 53.5%                     |     0.6696 |                    0.6908 |
| Goals: over or under 3.5       |     13211 | 69.1%   | 68.7%      | 68.8%                     |     0.5987 |                    0.6212 |
| Half-time result               |     13211 | 45.6%   | 45.4%      | 39.9%                     |     1.0316 |                    1.0848 |
| A goal before half time        |     13211 | 71.8%   | 70.2%      | 71.8%                     |     0.5871 |                    0.5955 |
| Half time: over or under 1.5   |     13211 | 64.3%   | 65.6%      | 64.2%                     |     0.6415 |                    0.653  |
| Half-time / full time          |     13211 | 33.2%   | 33.1%      | 26.1%                     |     1.8611 |                    1.9695 |
| Odd or even total              |     13211 | 51.0%   | 52.1%      | 50.8%                     |     0.6932 |                    0.6931 |
| Half-time both teams to score  |     13211 | 79.7%   | 81.1%      | 79.7%                     |     0.5011 |                    0.5047 |
| Result and total goals (2.5)   |     13211 | 35.2%   | 35.4%      | 27.4%                     |     1.5977 |                    1.7164 |
| Result and both teams to score |     13211 | 30.8%   | 29.9%      | 22.8%                     |     1.6223 |                    1.7352 |
| Home wins a half               |     13211 | 65.8%   | 64.7%      | 57.6%                     |     0.6173 |                    0.682  |
| Away wins a half               |     13211 | 63.9%   | 64.2%      | 52.9%                     |     0.6358 |                    0.6919 |
| Home goals: over or under 1.5  |     13211 | 64.4%   | 64.0%      | 55.3%                     |     0.6325 |                    0.6877 |
| Away goals: over or under 1.5  |     13211 | 67.7%   | 68.2%      | 64.0%                     |     0.6098 |                    0.6542 |
| Home wins without conceding    |     13211 | 77.2%   | 77.2%      | 77.2%                     |     0.4969 |                    0.5371 |
| Away wins without conceding    |     13211 | 83.8%   | 84.2%      | 83.8%                     |     0.4077 |                    0.444  |
| Winning margin                 |     13211 | 34.1%   | 34.6%      | 25.2%                     |     1.4732 |                    1.5924 |
| Half with most goals           |     13211 | 44.5%   | 45.9%      | 44.5%                     |     1.071  |                    1.0719 |
| Exact full-time score          |     13211 | 13.1%   | 13.1%      | 12.0%                     |            |                           |
| Exact half-time score          |     13211 | 29.0%   | 30.3%      | 28.2%                     |            |                           |

Being right often is not the same as profit: likely bets pay little. None of these has been shown to beat a bookmaker. We have no past prices for both teams to score or half-time bets, so those can't be tested for profit, and the app never marks them as value.
