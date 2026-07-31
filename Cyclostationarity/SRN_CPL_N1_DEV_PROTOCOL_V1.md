# SRN-CPL N1 v1（冻结开发门槛）

N0 的失败非常具体：三个 null 之间的共享重尾尺度可以预测，但绝对 LL 值与 null 的线性/椭圆条件关系不成立。N1 因而检验预先定义的更强命题：null 是否由**局部 range 几何**条件化，而不是由单个绝对低频值条件化。

输入固定为原生 256×256 亮度、三尺度递归全 phase-path Haar。对每个目标 null 使用 5×5 range 邻域；将它重参数化为中心 range 与 24 个邻域差值。这是可逆线性变换，不增加信息或可调特征，只让网络直接看到边缘/曲率而不必先抵消亮度 DC。

固定训练两个完全同构、同初始化、同 batch 顺序的 Student-\(t\) 因子：

\[
N:p(n_j\mid n_{-j},\ell,j),
\]

\[
F:p(n_j\mid r_{5\times5},n_{-j},\ell,j).
\]

目标槽在输入中始终置零。均值和尺度网络都可见 range 与另外两个 null，但绝不能看目标本身。让尺度网络在两个模型中都看见 \(n_{-j}\) 是公平性要求：否则 \(N\) 无法表达 \(p(n_j\mid n_{-j})\) 中由兄弟 null 更新的共享 GSM 尺度，可能把一个被人为削弱的 baseline 误报为 range 增益。\(N\) 与 \(F\) 的唯一输入差异仍是 25 个 range 坐标是否严格置零。

逐图、等尺度、等 target 定义：

\[
\Delta_{\mathrm{range}}(x)
=
\overline\ell_N(x)-\overline\ell_F(x).
\]

必须同时通过 NLL、条件均值 MSE、图内打乱 range、五来源同向、逐来源胜例数、尺度饱和和全 phase-path 平移门槛。bootstrap 单位只能是图像。

本开发门槛仍复用历史真实图，且没有最终检测分数。通过后只允许建立新的 content-disjoint real-only 正式 D0；不能直接读取 GenImage 或 Chameleon。失败时结论限定为：

\[
\boxed{\text{Conditional range/null operator not established}}
\]

不得改 context、自由度、网络宽度、epoch 或融合分数来追逐任何 target 结果。
