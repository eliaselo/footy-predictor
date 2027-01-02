# Goals, half-time, corners and side bets: accuracy

Every season predicted by a version trained only on earlier seasons (`python -m footy markets`).

- **right**: how often the likeliest answer happened. **app said**: the chance it gave that answer. The two should match.
- **always the usual answer**: score from giving the most common past answer every time.
- Log loss judges the chances themselves; lower is better.

| prediction                     |   matches | right   | app said   | always the usual answer   |   log loss |   log loss, past averages |
|:-------------------------------|----------:|:--------|:-----------|:--------------------------|-----------:|--------------------------:|
| Full-time result               |     13221 | 53.7%   | 53.2%      | 43.2%                     |     0.9718 |                    1.0746 |
| Double chance                  |     13221 | 79.4%   | 79.1%      | 74.8%                     |     0.5688 |                    0.6244 |
| Draw no bet                    |      9895 | 71.8%   | 70.7%      | 57.7%                     |     0.5567 |                    0.682  |
| Both teams score               |     13221 | 56.4%   | 56.4%      | 54.6%                     |     0.6804 |                    0.689  |
| Goals: over or under 1.5       |     13221 | 77.6%   | 78.1%      | 77.6%                     |     0.519  |                    0.5318 |
| Goals: over or under 2.5       |     13221 | 59.0%   | 58.2%      | 53.5%                     |     0.6696 |                    0.6908 |
| Goals: over or under 3.5       |     13221 | 69.1%   | 68.7%      | 68.7%                     |     0.5988 |                    0.6213 |
| Half-time result               |     13221 | 45.6%   | 45.4%      | 39.9%                     |     1.0315 |                    1.0849 |
| A goal before half time        |     13221 | 71.8%   | 70.2%      | 71.8%                     |     0.5871 |                    0.5954 |
| Half time: over or under 1.5   |     13221 | 64.3%   | 65.6%      | 64.2%                     |     0.6417 |                    0.6531 |
| Half-time / full time          |     13221 | 33.2%   | 33.1%      | 26.1%                     |     1.861  |                    1.9696 |
| Odd or even total              |     13221 | 51.0%   | 52.1%      | 50.8%                     |     0.6932 |                    0.6931 |
| Half-time both teams to score  |     13221 | 79.7%   | 81.1%      | 79.7%                     |     0.5013 |                    0.5049 |
| Result and total goals (2.5)   |     13221 | 35.2%   | 35.4%      | 27.4%                     |     1.5976 |                    1.7165 |
| Result and both teams to score |     13221 | 30.8%   | 29.9%      | 22.8%                     |     1.6222 |                    1.7353 |
| Home wins a half               |     13221 | 65.8%   | 64.7%      | 57.5%                     |     0.6172 |                    0.6821 |
| Away wins a half               |     13221 | 64.0%   | 64.2%      | 52.9%                     |     0.6358 |                    0.6919 |
| Home goals: over or under 1.5  |     13221 | 64.4%   | 64.0%      | 55.3%                     |     0.6323 |                    0.6876 |
| Away goals: over or under 1.5  |     13221 | 67.7%   | 68.2%      | 63.9%                     |     0.6098 |                    0.6543 |
| Home wins without conceding    |     13221 | 77.2%   | 77.2%      | 77.2%                     |     0.4967 |                    0.537  |
| Away wins without conceding    |     13221 | 83.8%   | 84.2%      | 83.7%                     |     0.4078 |                    0.4441 |
| Winning margin                 |     13221 | 34.1%   | 34.6%      | 25.2%                     |     1.473  |                    1.5925 |
| First team to score*           |     13221 | 59.2%   | 58.4%      | 51.2%                     |     0.8337 |                    0.8823 |
| Corners: over or under 8.5     |     13221 | 61.9%   | 62.3%      | 61.8%                     |     0.6558 |                    0.6664 |
| Corners: over or under 9.5     |     13221 | 55.5%   | 55.9%      | 50.1%                     |     0.6835 |                    0.6943 |
| Corners: over or under 10.5    |     13221 | 62.0%   | 62.0%      | 61.6%                     |     0.6568 |                    0.667  |
| Most corners                   |     13221 | 60.1%   | 60.0%      | 53.6%                     |     0.8655 |                    0.9253 |
| Half with most goals           |     13221 | 44.5%   | 45.9%      | 44.5%                     |     1.0711 |                    1.0719 |
| Exact full-time score          |     13221 | 13.1%   | 13.1%      | 12.0%                     |            |                           |
| Exact half-time score          |     13221 | 28.9%   | 30.3%      | 28.2%                     |            |                           |

## First team to score: what could be checked

\* Our data has half-time and full-time scores but not goal times. In most matches they still prove who scored first (1-0 at the break, say). Where both teams scored in the same half they don't, so those matches count as a share: 2-1 gives home two thirds. The 'right' figure for this bet rests on that assumption. The table below doesn't: it compares what the scores prove with what the app expected.

| what the scores show   | app said   | happened   |
|:-----------------------|:-----------|:-----------|
| home scored first      | 36.7%      | 37.1%      |
| no goals               | 6.8%       | 6.4%       |
| away scored first      | 28.8%      | 28.9%      |
| not clear              | 27.7%      | 27.6%      |

Being right often is not the same as profit: likely bets pay little. None of these has been shown to beat a bookmaker. We have no past prices for both teams to score, half-time, first-goal or corner bets, so those can't be tested for profit, and the app never marks them as value.
