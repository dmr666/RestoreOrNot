tests: 24   significant after Holm: 19

# 扩展多种子配对统计(24 个检验,n=5,Holm):每格只做「臂 vs identity」的配对对比,8 格 × 3 臂 = 24 

| dataset | cell | arm | Δ | ± 95% CI | p | p(Holm) | verdict |
|---|---|---|---|---|---|---|---|
| neu | clean L0 | edsr | -0.5181 | ±0.0519 | 0.0000 | 0.0002 | harmful  |
| gc10 | clean L0 | clahe | -0.3534 | ±0.0362 | 0.0000 | 0.0002 | harmful  |
| neu | clean L0 | clahe | -0.3502 | ±0.0427 | 0.0000 | 0.0004 | harmful  |
| gc10 | lowlight\_noise L2 | clahe | -0.3414 | ±0.0416 | 0.0000 | 0.0004 | harmful  |
| neu | haze L2 | edsr | -0.3254 | ±0.0464 | 0.0000 | 0.0007 | harmful  |
| neu | lowlight\_noise L2 | clahe | -0.2963 | ±0.0332 | 0.0000 | 0.0003 | harmful  |
| neu | defocus L1 | clahe | -0.2938 | ±0.0408 | 0.0000 | 0.0007 | harmful  |
| neu | clean L0 | bilateral | -0.2720 | ±0.0250 | 0.0000 | 0.0002 | harmful  |
| neu | haze L2 | bilateral | -0.2157 | ±0.0301 | 0.0000 | 0.0007 | harmful  |
| neu | lowlight\_noise L2 | edsr | -0.1915 | ±0.0649 | 0.0012 | 0.0096 | harmful  |
| gc10 | haze L2 | edsr | -0.0530 | ±0.0220 | 0.0026 | 0.0156 | harmful  |
| gc10 | defocus L2 | clahe | -0.0395 | ±0.0314 | 0.0250 | 0.1001 | harmful (n.s.) |
| neu | lowlight\_noise L2 | bilateral | -0.0360 | ±0.0549 | 0.1433 | 0.4299 | harmful (n.s.) |
| gc10 | haze L2 | bilateral | -0.0343 | ±0.0127 | 0.0017 | 0.0118 | harmful  |
| gc10 | clean L0 | edsr | +0.0007 | ±0.0150 | 0.9063 | 1.0000 | helpful (n.s.) |
| gc10 | clean L0 | bilateral | +0.0026 | ±0.0102 | 0.5208 | 1.0000 | helpful (n.s.) |
| gc10 | defocus L2 | unsharp | +0.0058 | ±0.0042 | 0.0181 | 0.0903 | helpful (n.s.) |
| neu | defocus L1 | unsharp | +0.0738 | ±0.0188 | 0.0004 | 0.0036 | helpful  |
| gc10 | defocus L2 | oracle_wiener_1e-2 | +0.1326 | ±0.0295 | 0.0002 | 0.0028 | helpful  |
| neu | defocus L1 | oracle_wiener_1e-2 | +0.1614 | ±0.0295 | 0.0001 | 0.0014 | helpful  |
| gc10 | lowlight\_noise L2 | bilateral | +0.1892 | ±0.0462 | 0.0003 | 0.0034 | helpful  |
| gc10 | lowlight\_noise L2 | edsr | +0.1903 | ±0.0444 | 0.0003 | 0.0031 | helpful  |
| gc10 | haze L2 | clahe | +0.1986 | ±0.0328 | 0.0001 | 0.0011 | helpful  |
| neu | haze L2 | clahe | +0.2152 | ±0.0365 | 0.0001 | 0.0011 | helpful  |
