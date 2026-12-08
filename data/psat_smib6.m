% PSAT 对标数据：两母线单机无穷大，六阶模型（Model VI）
%
% 配套：pypss/sixth_order.py、tests/test_sixth_order.py
%
% 用法（MATLAB headless）：
%   addpath('D:\PSAT\PSAT-master\PSAT-master');
%   cd('D:\PSAT\PSAT-master\PSAT-master');
%   command_line_psat = 1; psat;
%   cd('D:\PSAT\pypss\data');
%   runpsat('psat_smib6','pf');
%   runpsat('psat_smib6','sssa');
%   disp(SSSA.eigs);
%
% PSAT 结果（R2026b 实测）：
%   DAE.x = [1.11864380, 1.00000000, 0.70338771, 0.56286440, 0.63941871, 0.72162103]
%           % δ, ω, E'q, E'd, E''q, E''d
%   SSSA.eigs = -43.579410, -33.930050, -0.677250 ± j10.853910, -3.207300, -0.200000
%
% Syn.con 列（order 6）：
%   5=order 7=Ra 8=Xd 9=X'd 10=X''d 11=T'd0 12=T''d0
%   13=Xq 14=X'q 15=X''q 16=T'q0 17=T''q0 18=M 19=D 24=Taa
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
   1  100  230  60  6  0  0  0.20  0.20  0.10  5  0.03  1.70  0.50  0.20  0.8  0.05  6  0  0  0  1  1  0  0  0  1  1;
];
