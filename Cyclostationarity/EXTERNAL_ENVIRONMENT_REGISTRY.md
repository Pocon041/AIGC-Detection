# 外部环境与证据角色注册表

| 环境 | 角色 | 输入控制 | 当前结果与边界 |
|---|---|---|---|
| GenImage-Tiny 六生成器 | 开发主表 | Q75，256 域 | R1 0.8787；非独立验证 |
| DDA-COCO 六重建器 | 重建专家确认/后续开发 | Q75，内容配对 | D2b 0.6070；R1 0.5301 |
| Chameleon old block | R1 监督来源与 Web real 注册 | Q75 | 不再是外部确认 |
| Chameleon P3 block | R1 开发审计 | Q75，路径互斥 | R1 0.7544 |
| Chameleon P5 block | R1 开发审计 | Q75，路径互斥 | R1 0.7147 |
| Chameleon R0D block | 融合独立块负结果 | Q75，排除 7,826 历史内容 | R0D 0.6079，fixed BA 0.5107 |
| Chameleon R1 block | R1 独立块 | Q75，排除 8,850 历史内容 | R1 0.7390，CI [0.7078,0.7688] |
| LSUN-bedroom/ADM | 既往机制压力测试 | real JPEG / fake PNG，需 Q75 | 已被早期 CPG 使用，不是全新确认 |
| CIFAKE | 不适用 | 原图 32×32 | 冻结 256 算子在评分前拒绝 |
| DIRE 派生重建图 | 不作为原图环境 | 算法派生产物 | 不能与原始 real/fake 混作独立数据 |

Chameleon 新清单统一由
`outputs/hybrid_r0d_confirmation/prior_chameleon_exclusion_registry.json`
排除历史路径和内容哈希。R1 最终清单在抽样时的排除数为 8,850，且
selection audit 记录 `scores_read_during_selection = 0`。
