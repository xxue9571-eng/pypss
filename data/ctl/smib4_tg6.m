% PSAT 对标数据：两母线单机无穷大，四阶（双轴）模型
%
% 这个文件是对标基准的一部分，和 pypss/two_axis.py、tests/test_two_axis.py 配套。
%
% 用法（MATLAB headless）：
%   addpath('D:\PSAT\PSAT-master\PSAT-master');
%   cd('D:\PSAT\PSAT-master\PSAT-master');
%   command_line_psat = 1; psat;
%   cd('D:\PSAT\pypss\data');
%   runpsat('psat_smib4','pf');
%   runpsat('psat_smib4','sssa');
%   disp(SSSA.eigs);
%
% PSAT 结果（R2026b 实测）：
%   DAE.x    = [1.118644, 1.000000, 0.703388, 0.577297]   % δ, ω, E'q, E'd
%   SSSA.eigs = -0.125670 ± j10.734090,  -3.137240,  -0.200000
%
% Syn.con 列映射（实测确认）：
%   1 bus | 2 Sn | 3 Vn | 4 fn | 5 order | 6 D | 7 Ra | 8 Xd | 9 Xq | 10 X'd
%   11 T'd0 | 12 T'q0 | 13 Xq(覆盖) | 14 X'q | 16 T''q0 | 18 M(=2H)
%   注意：order 4 时 PSAT 实际取 13/14 列的 Xq/X'q；置 0 会用默认值 1.70/0.50。
%   系统频率取 Settings.freq（默认 50 Hz），与第 4 列 fn 无关。
Bus.con = [ ...
   1  230  1.0  0  2  1;
   2  230  1.0  0  4  1;
];
Line.con = [ ...
   1  2  100  230  60  0  0  0.02  0.20  0.02  1  0  0  0  0  1;
];
SW.con = [ ...
   2  100  230  1.0  0  10  -10  1.1  0.9  0  1  1  1;
];
PV.con = [ ...
   1  100  230  0.8  1.0  10  -10  1.1  0.9  1  1;
];
Syn.con = [ ...
   1  100  230  60  4  0  0  0.20  0.20  0.15  5  0.5  1.70  0.50  0  0.8  0  6  0  0  0  1  1  0  0  0  1  1;
];

Tg.con = [ ...
   1  6  1.0  2.0  1.2  0.1  1.5  -1.5  0.1  1.0  0.05  0  0  0.5  0.1  0.05  0  0  0  1;
];
