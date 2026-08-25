%% 02获取潮高（修复增强版 - 容错纯陆地）
% 读取 tide_grid.csv，对每个格网：
%   1. 在格网内均匀采样多个点（如 3×3）
%   2. 对每个采样点用 TMD 预测潮高
%   3. 取有效值的平均作为该格网的潮高
%   4. 若无有效值，用格网几何中心（向量调用）
% 任何预测失败均记为 NaN，不中断整体流程
%
% 输出: grid_id, date, center_lon, center_lat, tide_height, flag
%
% 依赖：TMD工具箱 (tmd_tide_pred)
%       潮汐模型：F:\TMD\DATA\Model_ChinaSea

clear; clc; close all;
clear functions;   % 清除持久变量缓存，防止残留状态

%% ===================== 配置 =====================

% 格网文件（由01_create_grid.py 输出）
GRID_CSV = 'F:/Tidal_height/tide_grid.csv';

% 潮汐模型控制文件（无扩展名）
MODEL_PATH = 'F:/TMD/DATA/Model_ChinaSea';

% 格网内采样点数（如 3 = 3×3 = 9 个采样点）
SAMPLE_N = 3;

% 固定过境时间
OVERPAST_HOUR = 2;
OVERPAST_MIN = 40;

% 时间范围
START_DATE = [2019, 1, 1];
END_DATE   = [2025, 12, 31];

% 输出路径
OUTPUT_DIR = 'F:/Tidal_height/output';
OUTPUT_CSV = fullfile(OUTPUT_DIR, 'tide_height_grid.csv');

% 添加TMD工具箱路径
addpath('F:/TMD', '-end');

fprintf('%s\n', repmat('=', 1, 60));
fprintf('02 获取潮高（修复增强版）\n');
fprintf('%s\n', repmat('=', 1, 60));

%% ===================== 1. 读取格网文件 =====================
fprintf('\n读取格网文件: %s\n', GRID_CSV);
grid_data = readtable(GRID_CSV);
n_grids = height(grid_data);
fprintf('  格网数: %d\n', n_grids);

grid_id    = grid_data.grid_id;
grid_left  = grid_data.left;
grid_right = grid_data.right;
grid_bottom = grid_data.bottom;
grid_top   = grid_data.top;

%% ===================== 2. 生成时间序列 =====================
fprintf('\n生成时间序列...\n');

time_start = datenum(START_DATE(1), START_DATE(2), START_DATE(3));
time_end = datenum(END_DATE(1), END_DATE(2), END_DATE(3));
all_dates = (time_start:1:time_end)';
time_list = all_dates + (OVERPAST_HOUR + OVERPAST_MIN/60) / 24;
n_days = length(time_list);

fprintf('  时间范围: %s ~ %s\n', datestr(time_list(1)), datestr(time_list(end)));
fprintf('  固定时刻: %02d:%02d\n', OVERPAST_HOUR, OVERPAST_MIN);
fprintf('  总天数: %d\n', n_days);

%% ===================== 3. 逐格网预测潮高 =====================
fprintf('\n开始潮高预测...\n');
fprintf('  格网内采样: %d×%d = %d 点\n', SAMPLE_N, SAMPLE_N, SAMPLE_N^2);

% UTM → WGS84 转换
p = projcrs(32651);

% 预分配 (n_days, n_grids)
tide_results = nan(n_days, n_grids);
flag_results = repmat({''}, n_days, n_grids);
grid_lon = zeros(n_grids, 1);
grid_lat = zeros(n_grids, 1);

% 外层异常保护（仅捕获磁盘/内存等致命错误）
try
    for gi = 1:n_grids
        if mod(gi, 10) == 0
            fprintf('  进度: %d/%d (%.1f%%)\n', gi, n_grids, gi/n_grids*100);
        end

        x0 = grid_left(gi);
        x1 = grid_right(gi);
        y0 = grid_bottom(gi);
        y1 = grid_top(gi);

        % 在格网内生成均匀采样点（不含边界）
        sample_x = linspace(x0, x1, SAMPLE_N + 2);
        sample_y = linspace(y0, y1, SAMPLE_N + 2);
        sample_x = sample_x(2:end-1);
        sample_y = sample_y(2:end-1);

        % 采样点转 WGS84
        [sx, sy] = meshgrid(sample_x, sample_y);
        [sample_lat, sample_lon] = projinv(p, sx, sy);

        % 记录格网中心（用于输出和回退）
        cx = (x0 + x1) / 2;
        cy = (y0 + y1) / 2;
        [center_lat, center_lon] = projinv(p, cx, cy);
        grid_lon(gi) = center_lon;
        grid_lat(gi) = center_lat;

        % 初始化累加器
        tide_sum = zeros(n_days, 1);
        tide_count = zeros(n_days, 1);

        % --- 对每个采样点进行向量预测 ---
        for si = 1:numel(sample_lon)
            try
                z = tmd_tide_pred(MODEL_PATH, time_list, ...
                    sample_lat(si), sample_lon(si), 'z');
                valid = ~isnan(z);
                z_filled = z;
                z_filled(isnan(z_filled)) = 0;
                tide_sum = tide_sum + z_filled;
                tide_count = tide_count + double(valid);
            catch ME
                % 采样点预测失败（如点位在陆地上）→ 忽略该采样点
                fprintf('  [警告] 采样点预测失败 (格网%d, 采样点%d), 已跳过. 错误: %s\n', ...
                    gi, si, ME.message);
                % 不加入累加，相当于该采样点全部无效
            end
            % 关闭 TMD 可能打开的文件，防止句柄泄漏
            fclose('all');
        end

        % --- 处理有效采样点的平均值 ---
        for ti = 1:n_days
            if tide_count(ti) > 0
                tide_results(ti, gi) = tide_sum(ti) / tide_count(ti);
                flag_results{ti, gi} = sprintf('sample_avg(%d)', tide_count(ti));
            end
        end

        % --- 回退：对所有采样点失败的日期，用中心点向量预测 ---
        failed_idx = find(tide_count == 0);
        if ~isempty(failed_idx)
            try
                % 使用完整 time_list 进行向量预测，确保进入 TimeSeries 模式
                z_center = tmd_tide_pred(MODEL_PATH, time_list, ...
                    center_lat, center_lon, 'z');
                for idx = 1:length(failed_idx)
                    ti = failed_idx(idx);
                    if ~isnan(z_center(ti))
                        tide_results(ti, gi) = z_center(ti);
                        flag_results{ti, gi} = 'geometric_center';
                    else
                        tide_results(ti, gi) = NaN;
                        flag_results{ti, gi} = 'failed_center_nan';
                    end
                end
            catch ME
                % 中心点预测也失败（如格网完全在陆地上）→ 全部标记为 NaN
                fprintf('  [警告] 中心点回退失败 (格网%d), 所有相关日期标记为 NaN. 错误: %s\n', ...
                    gi, ME.message);
                for idx = 1:length(failed_idx)
                    ti = failed_idx(idx);
                    tide_results(ti, gi) = NaN;
                    flag_results{ti, gi} = 'failed_grid';
                end
            end
            % 关闭中心点预测可能打开的文件
            fclose('all');
        end
    end

catch ME_outer
    % 最外层异常处理：保存已经计算的部分结果
    fprintf('\n发生严重错误，正在保存已处理的部分数据...\n');
    try
        save(fullfile(OUTPUT_DIR, 'partial_results.mat'), ...
            'tide_results', 'flag_results', 'grid_lon', 'grid_lat', ...
            'time_list', 'grid_id', 'gi');
        fprintf('  部分结果已保存至 partial_results.mat\n');
    catch saveME
        fprintf('  保存失败: %s\n', saveME.message);
    end
    rethrow(ME_outer);
end

%% ===================== 4. 输出 =====================
fprintf('\n输出结果...\n');

if ~exist(OUTPUT_DIR, 'dir')
    mkdir(OUTPUT_DIR);
end

date_strs = cellstr(datestr(time_list, 'yyyymmdd'));

fid = fopen(OUTPUT_CSV, 'w');
fprintf(fid, 'grid_id,date,center_lon,center_lat,tide_height,flag\n');

for gi = 1:n_grids
    for ti = 1:n_days
        if isnan(tide_results(ti, gi))
            tide_str = 'NaN';
        else
            tide_str = sprintf('%.3f', tide_results(ti, gi));
        end
        fprintf(fid, '%s,%s,%.6f,%.6f,%s,%s\n', ...
            grid_id{gi}, date_strs{ti}, ...
            grid_lon(gi), grid_lat(gi), ...
            tide_str, flag_results{ti, gi});
    end
end

fclose(fid);
fprintf('  输出: %s\n', OUTPUT_CSV);

%% ===================== 汇总 =====================
valid_count = sum(~isnan(tide_results(:)));
fprintf('\n%s\n', repmat('=', 1, 60));
fprintf('完成！\n');
fprintf('  总记录数: %d\n', numel(tide_results));
fprintf('  有效潮高: %d (%.1f%%)\n', valid_count, valid_count/numel(tide_results)*100);
if valid_count > 0
    fprintf('  潮高范围: %.3f ~ %.3f m\n', ...
        min(tide_results(:), [], 'omitnan'), ...
        max(tide_results(:), [], 'omitnan'));
end

% 统计 flag
all_flags = flag_results(:);
unique_flags = unique(all_flags);
for i = 1:length(unique_flags)
    f = unique_flags{i};
    if isempty(f), continue; end
    cnt = sum(strcmp(all_flags, f));
    fprintf('  %s: %d\n', f, cnt);
end
fprintf('  输出文件: %s\n', OUTPUT_CSV);