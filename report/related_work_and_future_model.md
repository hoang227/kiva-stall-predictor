# Related work and a proposed future model

Prior Kiva research studies why lenders fund loans; prior funding-failure models use random splits and ROC-AUC. This project ranks loans at posting time, on a time split, and is deployed with monitoring and advice. A tested extension (market context and loan text) lifts validation PR-AUC by about 0.006.

## Related work

Research on Kiva falls into three groups: why lenders fund a loan, what platform changes raise lending, and models that predict which loans fail to fund. Our work belongs to the third group but differs in how it is evaluated and used.

**Lender behaviour.** [Galak, Small and Stephen (2011)](https://econbiz.de/Record/micro-finance-decision-making-a-field-study-of-prosocial-lending-galak-jeff/10013069652) studied which borrower traits Kiva lenders favour. [Genevsky and Knutson (2015)](https://ccare.stanford.edu/wp-content/uploads/2017/08/Genevsky-and-Knutson-2015-Neural-affective-mechanisms-predict-market-level-microlending.pdf) found that the emotional content of loan photos predicted lending across the market. A [deep causal-inference study](https://arxiv.org/pdf/1706.02795) estimated that forming a group loan speeds funding by about 3.3 days, using deep NLP on loan descriptions.

**Platform interventions.** [Choo et al. (WSDM 2014)](https://faculty.cc.gatech.edu/~hpark/papers/wsdm_kiva.pdf) built a lender-side recommender with gradient-boosted trees that predicts whether a given lender funds a given loan. Field experiments by [Chen et al.](https://hai.ics.uci.edu/papers/798550880.pdf) and Ai et al. (PNAS 2016) showed that lending teams and team recommendations raise lending. [Mitigating Bias in Online Microfinance Platforms](https://arxiv.org/pdf/2006.12995) studied bias in which loans get funded.

**Predicting funding failure.** Course and open-source projects predict expiry on Kiva data: [KivaExpiry](https://www.github.com/damitkwr/KivaExpiry) reports ROC-AUC 0.94, and a BT5153 course [report](https://bt5153msba.github.io/project/pyp2021/report09.pdf) chose XGBoost with recall 0.82. [Griffin et al. (2026)](https://arxiv.org/pdf/2505.24622) used LLM-generated yes/no questions on 5,000 Kiva narratives (4.4% failure rate), scored with F0.5. Outside Kiva, [Mitra and Gilbert (CSCW 2014)](https://www.doi.org/10.1145/2531602.2531656) showed that the words in a Kickstarter pitch carry much of the signal for funding success.

| | Prior funding-failure work | This project |
| --- | --- | --- |
| Split | Random or cross-validation | By posting date: train 2014–15, validation Jan–Jun 2016, test Jul 2016 – May 2017 |
| Leakage | Not always stated | Columns known only after posting removed (funded amount, lender count, funded time, tags) |
| Metric | ROC-AUC, recall, F0.5 | PR-AUC and daily top-20 precision, which match a fixed daily promotion budget |
| Models | Library models (XGBoost, neural nets, LLMs) | Six models written from scratch in numpy, two baselines |
| Use | A score | A deployed service: ranking, what-if advice for field partners, drift and latency monitoring, bias audit |

ROC-AUC and recall look high when only 6% of loans stall, so their numbers are not comparable with our PR-AUC. Deep models and LLMs are outside this project's rules; the text feature below is the from-scratch counterpart of their text signal.

## Proposed future model: adding market context and loan text

The deployed GBDT only sees what the kit records about the loan itself. Two kinds of information that exist when a loan is posted are left out: how many other loans are competing for lenders at the same moment, and what the borrower says the money is for. We tested whether adding them improves the ranking.

We added eight inputs, all of which can be computed at the moment of posting. Three measure market supply: the number of loans posted in the previous seven days overall, in the same country and in the same sector. Three describe track record: the stall rate of the field partner's and the country's loans posted 45 to 365 days earlier, smoothed towards the overall rate, and how many such partner loans there were. Because Kiva's funding window is 30 days, the outcomes of those loans are already known. One input scores the loan's one-line `use` text with a naive-Bayes model written in numpy and fitted out-of-fold on the training years. Words such as "weekly", "airtime" and "posho" lean towards stalling, while "filter", "beehives" and "drinking" (water) lean towards funding. The last input is the day of the week.

The model keeps the deployed settings, trains on 2014–15 and stops early on the validation period (January–June 2016). The test period was not used. Table A shows the results. Our baseline scores 0.4156 rather than the official 0.4178 because the rows were loaded in a different order.

**Table A.** Validation results of the extended GBDT.

| Model | Seed | Trees | Val PR-AUC | Val top-20 precision |
| --- | --- | --- | --- | --- |
| GBDT, kit inputs (baseline) | 42 | 975 | 0.4156 | 0.388 |
| + market supply and track record | 42 | 875 | 0.4176 | 0.390 |
| + loan text only | 42 | 775 | 0.4186 | 0.392 |
| **+ market context and text** | 42 | 900 | **0.4208** | 0.390 |
| GBDT, kit inputs (baseline) | 7 | 1025 | 0.4154 | 0.389 |
| **+ market context and text** | 7 | 850 | **0.4219** | 0.393 |

With all eight inputs, validation PR-AUC rose by 0.0052 with seed 42 and by 0.0065 with seed 7, a relative gain of 1.3–1.6%. The gain is modest but consistent: the two baseline runs differ by only 0.0002. The loan text helps more than market context, and the two effects add up. Loan amount, term and field partner still carry most of the model's split gain, about 22–25% each, while the strongest new inputs carry about 3% each. In other words, the kit's inputs already capture most of what can be known about a loan when it is posted.

We recommend this extension as the next version of the model, but only after it has been checked on loans that no model has seen yet (posted after May 2017), because our own test period has already been looked at. It would be cheap to serve: the `use` sentence is part of the posting form, and Kiva already records how many loans are posted each day. The experiment can be reproduced with `python report/future_model.py` from the repo folder, which takes about five minutes and writes `results/future/future-model.json`; setting `SEED2=7` runs the second seed and writes `results/future/future-model-seed7.json`.

## Further directions

Beyond this extension, five directions look most promising.

First, the model could read more of the loan's text. Kiva's full public data snapshot includes each loan's description, not only the one-line `use`, and a bag-of-words model on it (TF-IDF with naive Bayes or logistic regression) would stay within the project's no-deep-learning rule.

Second, the question could change from whether a loan stalls to how long it takes to fund. A survival model that predicts the days to full funding would tell Kiva not only which loans to promote but also when.

Third, Kiva would need to test whether promotion actually works. The model ranks loans; it does not show that promoting them rescues them. A randomised trial, promoting half of the flagged loans and comparing their stall rates with the other half, would answer that.

Fourth, lender-side signals could be added. Lending-team activity and lender recommendations, studied by Choo et al. and Ai et al., could be combined with our loan-side risk score.

Finally, the model should be retrained regularly. A monthly retrain on a moving window, triggered by the drift monitor that is already built into the service and preceded by a fairness check with `report/bias_audit.py`, would keep the model current as Kiva's lending mix changes.

## References

1. Galak, J., Small, D. and Stephen, A. T. (2011). Microfinance decision making: a field study of prosocial lending. *Journal of Marketing Research* 48(SPL), S130–S137. [link](https://econbiz.de/Record/micro-finance-decision-making-a-field-study-of-prosocial-lending-galak-jeff/10013069652)
2. Genevsky, A. and Knutson, B. (2015). Neural affective mechanisms predict market-level microlending. *Psychological Science*. [PDF](https://ccare.stanford.edu/wp-content/uploads/2017/08/Genevsky-and-Knutson-2015-Neural-affective-mechanisms-predict-market-level-microlending.pdf)
3. A deep causal inference approach to measuring the effects of forming group loans in online non-profit microfinance platform (2017). arXiv:1706.02795. [PDF](https://arxiv.org/pdf/1706.02795)
4. Choo, J., Lee, C., Lee, D., Zha, H. and Park, H. (2014). Understanding and promoting micro-finance activities in Kiva.org. *WSDM 2014*, 583–592. [PDF](https://faculty.cc.gatech.edu/~hpark/papers/wsdm_kiva.pdf)
5. Chen, R., Chen, Y., Liu, Y. and Mei, Q. (2014). Does team competition increase pro-social lending? Evidence from online microfinance. WZB Discussion Paper SP II 2014-209. [PDF](https://hai.ics.uci.edu/papers/798550880.pdf)
6. Ai, W., Chen, R., Chen, Y., Mei, Q. and Phillips, W. (2016). Recommending teams promotes prosocial lending in online microfinance. *PNAS* 113(52), 14944–14948. [cited here](https://pubsonline.informs.org/doi/references/10.1287/isre.2022.0723)
7. Mitigating bias in online microfinance platforms: a case study on Kiva.org (2020). arXiv:2006.12995. [PDF](https://arxiv.org/pdf/2006.12995)
8. Connor, D. and Khin, K. M. KivaExpiry. GitHub. [repo](https://www.github.com/damitkwr/KivaExpiry)
9. BT5153 project report 09 (2021). [PDF](https://bt5153msba.github.io/project/pyp2021/report09.pdf)
10. Griffin, B. et al. (2026). Rule Forest: interpretable ensembles of LLM-generated questions for rare-outcome prediction. *ICAIF '26*. arXiv:2505.24622. [PDF](https://arxiv.org/pdf/2505.24622)
11. Mitra, T. and Gilbert, E. (2014). The language that gets people to give: phrases that predict success on Kickstarter. *CSCW 2014*. [DOI](https://www.doi.org/10.1145/2531602.2531656)
