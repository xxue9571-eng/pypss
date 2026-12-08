% PSAT 对标用数据文件：两母线单机无穷大系统（经典二阶模型）
%
% 用法（MATLAB，headless）：
%   addpath('D:\PSAT\PSAT-master\PSAT-master');
%   cd('D:\PSAT\PSAT-master\PSAT-master');
%   command_line_psat = 1; psat;
%   cd('<本目录>');
%   runpsat('psat_smib','pf');
%   runpsat('psat_smib','sssa');
%
% PSAT 结果：DAE.x = [0.320451, 1.0]，SSSA.eigs = ±11.273000j
%
% 注意两个约定（踩过坑）：
%   1. 二阶机组用 Xd（第 8 列 = 0.20）作为机内电抗，X'd（第 10 列）不参与
%   2. PSAT 默认频率是 50 Hz（Settings.freq），与第 4 列的 fn=60 无关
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
   1  100  230  60  2  0  0  0.20  0.20  0.15  5  0  0  0  0  0  0  6  0  0  0  1  1  0  0  0  1  1;
];
