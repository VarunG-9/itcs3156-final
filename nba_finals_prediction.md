---
title: "Predicting the NBA Champion with Machine Learning"
subtitle: "ITCS 3156 Final Project"
author: "Varun G"
date: "November 30, 2026"
---

# Predicting the NBA Champion with Machine Learning
**ITCS / ML Final Project**

**Goal.** Predict who wins the next NBA Finals using the Kaggle *NBA Database* (`archive.zip`).

**How the problem is framed.** 

About 40 champions since 1985 is far too few samples to learn who would win the NBA finals directly. So the project is split into two stages:

1. Supervised learning stage (game level). Predict the winner of an individual NBA game using only information available before tip-off. This gives around 44,000 labelled games and 24 features
2. Simulation stage (playoff level). Use the trained game model to compute win probabilities for every possible playoff matchup, convert those into best-of-7 series probabilities, and propagate them through the real playoff bracket. That gives each team's probability of winning the title.

The approach is validated by **backtesting** on 19 past playoffs (2003–2023), with each season predicted by a model trained only on earlier seasons. It is then used to forecast the 2024 Finals, the next Finals after the dataset ends (June 2023).

## 0. Setup

## 1. Data exploration

The archive contains 16 CSV tables. Dataset was found at https://www.kaggle.com/datasets/wyattowalsh/basketball?resource=download. It has one row per game with the full team box score for both the home and away teams, covering every game from 1946 to the 2023 Finals.

### 1.1 Missing values by era
Advanced box-score columns (rebounds split, steals, blocks, turnovers, 3-pointers) were not tracked in the early decades.

### 1.2 How the game has changed
League-wide trends matter because a model trained on 1990s basketball will be applied to 2020s basketball.

### 1.3 Game margins and what correlates with winning

Data leakage warning. The correlations above use the box score of the game being predicted. Shooting percentage obviously "predicts" the winner, but you only know it after the game ends. Every feature in the model is therefore built only from games played before the one being predicted (Section 2).

### 1.4 Do the best regular-season teams win the title?

### 1.5 Coverage check: are any seasons missing?

The file is not complete. The 2012-13 regular season is missing entirely, and playoff games are missing for a handful of seasons (1993, 1995, 1999, 2001, 2005). The shortened seasons (1998-99 and 2011-12 lockouts, 2019-20 COVID) show up as dips, as expected. Consequences:
* The game model is unaffected apart from slightly less data. Rolling features only use games that exist.
* The championship backtest has to skip seasons without a complete regular season and a full 16-team bracket. This is what caused the IndexError in the backtest cell: 2005 has no playoff games, so there was no bracket to build.

EDA takeaways
* Box-score data has almost no gaps from 1985 on, so the modelling window is 1985-86 → 2022-23. Earlier seasons are used only to warm up the Elo ratings.
* Home-court advantage is real but shrinking: about 64% home win rate in the 1980s, about 55% recently, and even lower in the 2020 "bubble" with no fans.
* Pace and 3-point volume changed a lot. Because of that, the model uses home-minus-away differences and per-possession rates, which stay comparable across eras far better than raw totals do.
* Champions usually come from the top 3 regular-season teams, and point differential is a better signal than win %. That supports using margin- and efficiency-based features.

## 2. Preprocessing & feature engineering

| Step | What & why |
|---|---|
| Filter | Regular season + playoffs only seasons ≥ 1985 (complete stats); drop duplicate/unfinished games |
| Reshape | Each game → two *team-game* rows, so every team's history can be rolled forward |
| Elo rating | A running team-strength rating updated after every game since 1946, with margin-of-victory multiplier and 25% regression to the mean between seasons |
| Schedule | Days of rest (capped at 7) and back-to-back flags |
| Game features | Home minus away difference of every team feature + rest + playoff flag. 24 features |
| Missing values | Box stats are missing in 0.1% of rows. i fill those per-game values are filled with the season median. Season-to-date features don't exist before a team's 5th game, so those games are dropped |
| Scaling | StandardScaler for logistic regression. Tree models don't need scaling |
| Split | Chronological: train 1985–2015, validate 2016–2018 (tuning), test 2019–2022 (the last four seasons, never touched while tuning). A random split would leak future information |

Elo ratings (started from 1946)

Team-game table and per-possession stats

2.3 Leak-free rolling features
`shift()` makes sure game *n* only sees games 1…*n-1*.

3.1 Diagnostic plots

Forecast: the 2024 NBA Finals

The dataset ends with the June 2023 Finals, so the next Finals it can say anything about is 2024. There are no 2023-24 games in the data, so the forecast uses:
* each team's full 2022-23 profile (regular-season averages and last-10 form),
* its Elo after the 2023 playoffs, regressed 25% toward the mean, the same off-season adjustment the Elo system applies,
* the 2023 playoff field and bracket as the projected 2024 field,
* models (logistic regression + XGBoost) retrained on all 1985-2023 data.

## 6. Results & discussion

6.1 Game-level models: do they perform as expected?

Test set: 4,624 games from 2019-20 to 2022-23. None of these seasons was used for training or tuning.

| Model | Accuracy | Log-loss | ROC-AUC | Train accuracy |
|---|---|---|---|---|
| Logistic regression | 63.8% | 0.642 | 0.684 | 68.7% |
| Random forest | 63.5% | 0.647 | 0.679 | 72.0% |
| XGBoost | 63.4% | 0.645 | 0.679 | 70.3% |
| Elo formula (baseline) | 63.5% | 0.649 | 0.679 | – |
| Always pick home (baseline) | 55.7% | 0.693 | 0.500 | – |

Observations
* All models clearly beat the naive baseline (+8 accuracy points), and they behave as expected for this problem. Published box-score / rating models typically land in the mid-60s %. Betting markets, which also know about injuries and lineups, reach roughly 67–70%. A large share of NBA games is decided by factors no pre-game box-score average can see.
* The simplest model won. Logistic regression beat both trees on every metric. Game outcomes are close to a logistic function of a strength difference , so a linear model on difference features has the right shape. The trees mostly add variance. Their train accuracy (70–72%) is well above their test accuracy, while logistic regression's gap is small.
* The learning curve is flat after around 10k games. Logistic regression reaches its test accuracy with a quarter of the training data, and extra data doesn't help. The remaining error is therefore mostly randomness, injuries, effort.

6.2 Championship backtest (19 playoffs, walk-forward)

| Method | Favourite won | Champion in top-3 | Avg P(actual champion) | Log-loss |
|---|---|---|---|---|
| Logistic regression | 26% (5/19) | 53% | 0.21 | 2.03 |
| XGBoost | 21% | 53% | 0.21 | 1.95 |
| Elo only | 26% | 42% | 0.21 | 2.10 |
| Best regular-season record | 21% | – | – | – |
| Uniform guess (1/16) | 6% | 19% | 0.06 | 2.77 |

* The simulation assigns the real champion about 3.4× more probability than chance. The champion was in the model's top 3 in about half of the seasons.
* "Picking the favourite" is right only ~1 in 4 times. That is not a bug: even in the strongest seasons the favourite usually had only 30–55% to win four straight series. Probabilities are the honest output here.
* Where it missed and why:
  * 2009-10 LAL and 2017-18 GSW: talented teams that coasted or rested stars late in the regular season. Their last-10 form and Elo understate them.
  * 2022-23 DEN (ranked 7th–9th by all three methods) and 2020-21 MIL (5th–6th): both were good but not dominant regular-season teams. Denver's late-season slump also pulled down its Elo and form features, even though it finished as the West's #1 seed.
  * 2010-11 DAL and 2015-16 CLE: star-driven playoff runs (Dirk Nowitzki's, and LeBron James's comeback from 3–1 down in the Finals) that regular-season team averages can't capture.
* Overall, the model captures team strength well. What it can't see is who is healthy and who is playing at full effort, and in the playoffs that matters more than ever.

6.3 The prediction: 2024 NBA champion

| Team | P(title) – ensemble (LR + XGB) | P(reach Finals) |
|---|---|---|
| Boston Celtics | 33% | 46% |
| Denver Nuggets | 23% | 45% |
| Philadelphia 76ers | 11% | 19% |
| Golden State Warriors | 5% | 13% |
| everyone else | ≤ 5% each | |

The model's pick is the Boston Celtics, with the most likely Finals being Boston vs. Denver. Boston also tops the 30-team power ranking (68.8% average win probability against the rest of the league).

Reality check. The dataset ends in June 2023, but the 2024 Finals have since been played: Boston did win the 2024 title, beating Dallas 4–1. So the favourite was correct. The opponent shows the model's main blind spot: Dallas wasn't even in the 2023 playoff field. Its rise came from roster moves (a full season of Kyrie Irving plus mid-season trades), which can't be seen in 2022-23 box scores.

6.4 Improvement experiment: home-court drift

The calibration plot shows every model over-predicts home wins on the test seasons. Home teams won 61.5% of training games but only 55.7% of test games (the 2020 "bubble" had no crowds, and home advantage has been shrinking for years). That is concept drift: the relationship the model learned has changed over time.

A simple fix is to weight recent seasons more heavily: sample weight = 0.5^((2018 − season) / half-life). The test below uses logistic regression, the best model above.

## GitHub Repository

<https://github.com/VarunG-9/itcs3156-final.git>
