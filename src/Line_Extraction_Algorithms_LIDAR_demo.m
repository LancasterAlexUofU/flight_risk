clc; clear; close all;

%% Generate Simulated Range Data (like from a LIDAR)

points_per_wall = 30;
noise_level = 0.02;
data = [];

% Horizontal wall
x = linspace(0, 1, points_per_wall)'; y = zeros(points_per_wall, 1);
data = [data; x y];

% Diagonal wall
x = linspace(1, 2, points_per_wall)'; y = x - 1;
data = [data; x y];

% Inverted diagonal wall
x = linspace(2, 3, points_per_wall)'; y = 1 - (x - 2);
data = [data; x y];

% Add Gaussian noise
data = data + noise_level*randn(size(data));

% Plot raw data
figure; scatter(data(:,1), data(:,2), 'k.'); axis equal;
title('Simulated Range Data'); grid on;
pause(3);

%% Split-and-Merge Algorithm with animation
figure; 
scatter(data(:,1), data(:,2), 'k.');
hold on; 
axis([0 3 -0.5 1.5]); 
grid on;
title('Split-and-Merge Line Extraction');
split_and_merge(data, 0.1);

function split_and_merge(data, threshold)
    L = {data};
    changed = true;
    colors = lines(20); 
    ci = 1;
    while changed
        changed = false;
        new_L = {};
        for i = 1:length(L)
            pts = L{i};
            p1 = pts(1,:); p2 = pts(end,:);
            line_vec = p2 - p1;
            line_norm = norm(line_vec);
            if line_norm == 0
                new_L{end+1} = pts; continue;
            end

            dp = (pts - p1) * (line_vec' / line_norm); % projection scalar
            closest_pts = p1 + dp * (line_vec / line_norm); % projected points on the line
            dists = vecnorm(pts - closest_pts, 2, 2); % perpendicular distances

            [max_d, idx] = max(dists);
            if max_d > threshold
                changed = true;
                new_L{end+1} = pts(1:idx,:);
                new_L{end+1} = pts(idx:end,:);
            else
                new_L{end+1} = pts;
                ci = mod(ci-1, size(colors,1)) + 1;  % Wrap-around the color index
                plot_fitted_segment(pts, colors(ci,:));
                ci = ci + 1;
                pause(0.5);
            end
        end
        L = new_L;
    end
end
pause(3);

function plot_fitted_segment(pts, color)
center = mean(pts, 1);
[~, ~, V] = svd(pts - center, "econ");
direction = V(:,1)';             % Best-fit line direction

t = (pts - center) * direction'; % Projection along line
p_start = center + min(t) * direction;
p_end   = center + max(t) * direction;

plot([p_start(1), p_end(1)], ...
    [p_start(2), p_end(2)], ...
    '-', 'Color', color, 'LineWidth', 2);
end

%% Line Regression with Mahalanobis Distance and Merging
figure; 
scatter(data(:,1), data(:,2), 'k.');
hold on;
axis([0 3 -0.5 1.5]);
grid on;
title('Line Regression with Mahalanobis Distance and Merging');

Nf = 5;                  % Frame size
threshold = 4;           % Detection threshold (tighter)
merge_threshold = 2;     % Merging threshold (more lenient)
colors = lines(30); 
ci = 1;
i = 1;
segments = {};

% STEP 1: Initial line segment detection with animation
while i < size(data,1) - Nf
    window = data(i:i+Nf-1, :);
    mu = mean(window);
    centered = window - mu;
    C = cov(centered);

    if rank(C) < 2
        i = i + 1;
        continue;
    end

    [V, D] = eig(C);
    [~, max_idx] = max(diag(D));
    dir_vec = V(:, max_idx);

    proj = centered * dir_vec;
    y_hat = proj * dir_vec';
    residual = centered - y_hat;
    maha_dist = sqrt(sum((residual / chol(C)).^2, 2));

    if all(maha_dist < threshold)
        segments{end+1} = window;

        % Plot this segment immediately
        line_pts = [mu' - 0.5*dir_vec*range(proj), mu' + 0.5*dir_vec*range(proj)];
        plot(line_pts(1,:), line_pts(2,:), '-', 'Color', colors(ci,:), 'LineWidth', 2);
        pause(0.3);
        ci = ci + 1;

        i = i + Nf;
    else
        i = i + 1;
    end
end

pause(1);  % Pause before merging

% STEP 2: Merge collinear/overlapping segments (more leniently)
merged_segments = {};
if ~isempty(segments)
    merged = segments{1};
    for i = 2:length(segments)
        prev = merged;
        curr = segments{i};
        combined = [prev; curr];
        p1 = mean(combined);
        centered = combined - p1;
        C = cov(centered);

        if rank(C) < 2
            merged_segments{end+1} = prev;
            merged = curr;
            continue;
        end

        [V, D] = eig(C);
        [~, max_idx] = max(diag(D));
        dir_vec = V(:, max_idx);
        proj = centered * dir_vec;
        y_hat = proj * dir_vec';
        residual = centered - y_hat;
        maha_dist = sqrt(sum((residual / chol(C)).^2, 2));

        if all(maha_dist < merge_threshold)
            merged = combined;  % Merge them
        else
            merged_segments{end+1} = merged;
            merged = curr;      % Start new group
        end
    end
    merged_segments{end+1} = merged;  % Final one
end

% STEP 3: Plot merged segments with new colors
figure; 
scatter(data(:,1), data(:,2), 'k.');
hold on;
axis([0 3 -0.5 1.5]);
grid on;
title('Merged Line Segments');

ci = 1;
for i = 1:length(merged_segments)
    segment = merged_segments{i};
    mu = mean(segment);
    centered = segment - mu;
    [V, D] = eig(cov(centered));
    [~, max_idx] = max(diag(D));
    dir_vec = V(:, max_idx);
    proj = centered * dir_vec;
    line_pts = [mu' - 0.5*dir_vec*range(proj), mu' + 0.5*dir_vec*range(proj)];
    plot(line_pts(1,:), line_pts(2,:), '-', 'Color', colors(ci,:), 'LineWidth', 2);
    pause(0.3);
    ci = ci + 1;
end

pause(3);

%% Incremental Algorithm with live update
figure; 
scatter(data(:,1), data(:,2), 'k.');
hold on; 
axis([0 3 -0.5 1.5]);  
grid on;
title('Incremental Line Extraction');

Thresh3 = 0.4;
idx = 1;
colors = lines(30); ci = 1;

while idx < size(data,1)-1
    pts = data(idx:idx+1,:);
    idx = idx + 2;
    while idx <= size(data,1)
        pts = [pts; data(idx,:)];
        p = polyfit(pts(:,1), pts(:,2), 1);
        y_fit = polyval(p, pts(:,1));
        err = norm(y_fit - pts(:,2));
        if err > Thresh3
            pts(end,:) = [];
            break;
        end
        idx = idx + 1;
    end
    plot(pts(:,1), pts(:,2), '-', 'Color', colors(ci,:), 'LineWidth', 2);
    pause(0.5);
    ci = ci + 1;
end
