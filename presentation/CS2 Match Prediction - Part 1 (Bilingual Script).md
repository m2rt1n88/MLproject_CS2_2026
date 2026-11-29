# CS2 Match Prediction — Part 1 演讲稿 / Bilingual Script

**讲述人：第一位｜第 1–6 页｜约 3–3.5 分钟。** 每页中英文选一种讲即可。括号里的提示不用念。

## 第 1 页｜开场 / Opening（约 10 秒）

**中文**

大家好。我们做的是 CS2 职业比赛的赛前胜率预测。我们想回答一个问题：第一回合还没开始，只凭赛前知道的信息，我们能判断到什么程度？

**English**

Hi everyone. Our project predicts win probabilities for professional CS2 matches. The question is: before round one starts, what can we tell from the information we already have?

## 第 2 页｜项目介绍 / What can we predict before Round 1?（约 25–30 秒）

**中文**

每场比赛只做一次预测，预测的是谁赢下整场，不是单张地图。输入只能用开赛前知道的信息，比如历史战绩、阵容、Elo 实力评分和地图池。输出是 A 队赢整场的概率，而不是直接说谁一定赢。右边的 Vitality 对 NAVI 是个示意：六四开说明一方占优，但另一方也有机会。这不是一场真实比赛的预测结果。

**English**

We make one prediction per match, and we predict the winner of the whole match, not a single map. Our inputs are limited to what we know before play: past results, lineups, Elo ratings, and map pools. We report Team A’s chance of winning rather than calling a winner outright. The 60–40 split for Vitality and NAVI is just an illustration, not a forecast for a real match.

## 第 3 页｜项目结果与参考 / Benchmarks and our test results（约 45–50 秒）

**中文**

我们主要试了五个模型：逻辑回归、随机森林、LightGBM、MLP 和 LSTM。先看左边：第一条是我们自己的 Elo 基线，在 1,968 场开发验证比赛上的准确率是 58.79%。下面三个外部结果只做参考。捷克理工预测的是单张地图，csgopred 是开源项目自己报告的结果，博彩机构的 77.8% 只来自一届赛事，九场猜对七场。这些口径不一样，不能直接排名。

再看右边：测试时，我们只在其中一队的预测胜率至少是 60% 时，才报一个赢家。按这个规则，MLP 在它保留的场次上得到 **72.90% 的准确率和 0.57599 的 log loss**，这是筛选后 log loss 最低的一组。它覆盖了 **46.32%** 的测试场次，不是全场准确率。接下来，我先讲这些数据是怎么切分的。

**English**

We focused on five models: logistic regression, random forest, LightGBM, MLP, and LSTM. On the left, our Elo baseline got 58.79 percent accuracy on 1,968 development matches. The external results are just context: the Czech study predicted individual maps, csgopred reported its own results, and the bookmaker figure came from only nine matches in one tournament. They aren’t directly comparable.

On the right, we only pick a winner if one team has at least a 60 percent predicted chance. Under that rule, MLP had the lowest log loss on its retained subset: **72.90 percent accuracy and 0.57599 log loss**. It made a pick in **46.32 percent** of the test matches, so the 72.90 percent doesn’t apply to the whole test set. Next, let me explain how we split the data.

## 第 4 页｜数据与特征 / Data & validation（约 35–40 秒）

**中文**

我们用的是 Kaggle 上从 HLTV 整理的 11,387 场职业比赛，一场比赛对应一条记录。我们没有随机打散，而是按时间切分：用较早的 7,260 场训练，用接下来的 1,968 场验证，最后用更晚的 2,159 场测试。这样更像实际预测：先有历史，再预测未来。

41 个赛前特征主要分四组：队伍和对手实力，比如 Elo 差；近期状态和赛程，比如胜率和休息天数；阵容稳定性和选手历史表现；还有地图池与历史交手。本场比分只用来确定真实标签，不给模型当输入。

**English**

We used 11,387 professional matches from an HLTV-derived dataset on Kaggle, with one record per match. Instead of shuffling them, we trained on the earliest 7,260 matches, validated on the next 1,968, and tested on the last 2,159. That matches how we’d use the model: learn from the past and predict later matches.

The 41 pre-match features fall into four main groups: team and opponent strength, such as the Elo gap; recent form and schedule, such as win rates and rest days; lineup stability and past player performance; and map-pool and head-to-head history. The final score tells us who actually won. It isn’t a model input.

## 第 5 页｜为什么用逻辑回归 / Why we used logistic regression（约 30–35 秒）

**中文**

下面先讲我负责的逻辑回归。我们选择它有两个原因。第一，这个任务只有两个结果，但我们想知道的不只是模型押哪一边，还想知道它有多确定。第二，它比较容易解释：我们可以看出某个输入会把预测推向哪一队。比如，A 队最近赢了很多场，光看这个还不够，因为 B 队也可能状态很好。所以我们用的是双方的赛前差异，比如 Elo、近期状态和阵容历史，再把这些信息合起来给出胜率。

**English**

I’ll start with logistic regression. We chose it for two reasons. First, there are only two outcomes, but we want to know how confident the model is, not just which team it picks. Second, we can inspect which inputs push the prediction toward either team. For example, knowing that Team A has won a lot recently isn’t enough if Team B is also in good form. So we use pre-match differences between the two teams, such as Elo, recent form, and lineup history, to estimate the win probability.

## 第 6 页｜逻辑回归的效果 / Logistic regression results（约 40–45 秒）

**中文**

现在看逻辑回归的测试结果。横轴是我们对多少比赛给出了明确判断，纵轴是这些比赛里猜对的比例。橙点标的是 60% 门槛：我们在 2,159 场里对 1,106 场报了赢家，覆盖率是 **51.23%**。这部分猜对了 788 场，准确率是 **71.25%**，log loss 是 **0.58294**。Log loss 评估的是概率：如果模型特别自信却猜错，损失就会更大。

没过门槛的比赛也有预测概率，只是不报赢家。如果所有场次都计分，准确率是 **62.76%**，log loss 是 **0.63324**。所以 71.25% 说的是我们愿意给出明确判断的那部分场次，不是全场成绩。我的部分就到这里，下面交给下一位同学。

**English**

The horizontal axis shows how many matches we made picks for, and the vertical axis shows how often those picks were right. At the orange dot, logistic regression made a pick in 1,106 of the 2,159 matches at the 60 percent cutoff. That’s **51.23 percent coverage**. It got 788 of those picks right, giving **71.25 percent accuracy** and **0.58294 log loss**. Log loss evaluates the probabilities and penalizes confident mistakes more heavily.

We still report probabilities for matches below the cutoff; we just don’t pick a winner. When we score all matches, accuracy is **62.76 percent** and log loss is **0.63324**. So the 71.25 percent applies only to the matches where we made a pick. That’s it for my part. I’ll hand over to the next speaker.
