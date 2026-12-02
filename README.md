# 三元 Waring 分解的高阶矩补全实验

本项目研究三元 Waring 分解中未由原多项式给定的高阶矩。实验比较固定已知系数时的高阶矩补全、直接删项与参数精修，并保存独立重构检查。已有算例说明调整补全值可影响有限预算下的求解结果。对于更困难的算例，现有数据仍不足以确立补全相对于直接参数精修的独立优势。

## 安装与验证

需要 Python 3.11 或更高版本。在解压目录运行：

~~~sh
python -m pip install -r requirements.txt
python -m unittest -q test_completion test_hybrid
~~~

requirements.txt 从本包的 baseline/ 安装对照算法。该目录包含主项目的求解器源码，data/reference/ 保存补测所用的合成算例结果。

## 运行实验

~~~sh
python run_experiment.py --run-name pilot_repeat --starts 6 --iterations 3000
~~~

该命令把结果写入 results/pilot_repeat。run-name 应取一个尚未存在的输出目录名。比较、补测和生成报告的命令见各实验报告；部分命令会重写对应的结果文件，复查旧结果时可在工作副本运行。

- completion.py 实现高阶矩补全和分解恢复。
- hybrid.py、directed_star.py 及相关脚本实现参数精修、定向补全和对照。
- [reports](reports) 保存各轮报告，[results](results) 保存合成输入、配置和逐例记录。

