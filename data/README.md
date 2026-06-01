\# 数据集说明



本项目使用的主要数据为间隔重复系统中的复习日志数据 review logs。



数据字段主要包括：



\- card\_id：卡片编号

\- review\_time：复习时间

\- review\_rating：用户评分，1=Again，2=Hard，3=Good，4=Easy

\- review\_state：复习时卡片状态

\- review\_duration：复习耗时



FSRS 算法不需要卡片正反面文本内容，主要依赖用户的历史复习时间、评分和间隔来估计记忆状态。

