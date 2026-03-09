%% Real-Valued Dirac Equation Simulation (Probability Conserved)
% Based on: "On Real Dirac Equation and Conservation Laws in Unified Quantum Mechanics"
%
% The physically correct method, now implemented, is to evolve psi and phi *independently*
%    with the kinetic operator, as they are only coupled by the mass term.
%    This ensures probability is conserved throughout the simulation.
%
%
% Author: Pushpendra Singh
% Date: October 5, 2025
% -------------------------------------------------------------------------

%% --- 1. SETUP AND PARAMETERS ---
clear; clc; close all;

fprintf('Setting up simulation parameters...\n');

% Use natural units for stability and simplicity (hbar = 1, c = 1)
hbar = 1;
c = 1;
m = 0.5; % Mass of the particle (in natural units)

% -- Spatial Grid --
L = 200;      % Length of the spatial domain
Nx = 1024;    % Number of grid points (power of 2 for FFT efficiency)
dx = L / Nx;  % Spatial step size
x = (-L/2 : dx : L/2-dx)'; % Spatial grid vector

% -- Momentum Space Grid (for Fourier method) --
dk = 2*pi/L;  % Momentum step size
k = [0:dk:pi/dx, -pi/dx+dk:dk:-dk]'; % Momentum grid vector

% -- Time Grid --
T = 50;       % Total simulation time
dt = 0.02;    % Time step size
Nt = round(T / dt); % Number of time steps

%% --- 2. DEFINE REAL-VALUED DIRAC MATRICES ---
fprintf('Defining Dirac matrices...\n');

I2 = eye(2);
Z2 = zeros(2);
sigma_x_real = [0, 1; 1, 0];

% Use alpha_x for 1D simulation
alpha_x = [Z2, sigma_x_real; sigma_x_real, Z2];
beta = [I2, Z2; Z2, -I2];
beta_diag = diag(beta); % For efficient calculations later

%% --- 3. INITIAL CONDITIONS ---
fprintf('Creating initial wave packet...\n');

% -- Initial Wave Packet Parameters --
x0 = -30;     % Initial position of the packet
p0 = 1.5;     % Initial momentum of the packet
sigma_w = 5;  % Width of the packet

% -- Create the initial wavefunctions (psi and phi) --
psi = zeros(4, Nx); % Primary field
phi = zeros(4, Nx); % Hilbert transform field

gaussian_shape = (1/(sigma_w*sqrt(2*pi))) * exp(-(x-x0).^2 / (2*sigma_w^2));
psi(1, :) = gaussian_shape' .* cos(p0 * x');
phi(1, :) = gaussian_shape' .* sin(p0 * x');

% Normalize the total probability density to 1
[rho_initial, ~] = calculate_probability_current(psi, phi, alpha_x, c);
norm_factor = sqrt(trapz(x, rho_initial));
psi = psi / norm_factor;
phi = phi / norm_factor;

%% --- 4. PREPARE EVOLUTION OPERATORS (SPLIT-STEP METHOD) ---
fprintf('Preparing evolution operators...\n');

% -- Momentum Evolution Operator (Kinetic Part) --
K_op = zeros(4, 4, Nx);
for j = 1:Nx
    K_op(:, :, j) = expm(-1i * c * alpha_x * k(j) * dt);
end

% -- Mass Evolution Operator (Mass Part) --
omega = (m*c^2)/hbar;
M_cos = cos(omega * dt);
M_sin = sin(omega * dt);

%% --- 5. MAIN SIMULATION LOOP ---
fprintf('Starting time evolution...\n');

% -- Setup for Animation and Data Storage --
figure('Name', 'Real-Valued Dirac Equation Simulation', 'NumberTitle', 'off', 'Position', [100, 100, 1200, 600]);
h_plot = plot(x, zeros(1, Nx), 'LineWidth', 2);
ax = gca;
ax.FontSize = 14;
title(sprintf('Probability Density at t = %.2f', 0), 'FontSize', 16);
xlabel('Position (x)', 'FontSize', 14);
ylabel('Probability Density \rho(x,t)', 'FontSize', 14);
grid on;
axis([-L/2, L/2, 0, 0.05]);

% Storage for history
plot_interval = 20;
num_samples = floor(Nt / plot_interval);
rho_history = zeros(Nx, num_samples);
j_history = zeros(Nx, num_samples);
time_samples = zeros(1, num_samples);
sample_count = 1;

% -- Initial Plot --
[rho, ~] = calculate_probability_current(psi, phi, alpha_x, c);
set(h_plot, 'YData', rho);
drawnow;

% -- Time Evolution Loop --
for n = 1:Nt
    % --- Split-Step Fourier Method ---

    % 1. Half-step evolution with the Mass term (in real space)
    psi_old = psi;
    phi_old = phi;
    for comp = 1:4
        psi(comp,:) = psi_old(comp,:)*M_cos - beta_diag(comp)*phi_old(comp,:)*M_sin;
        phi(comp,:) = phi_old(comp,:)*M_cos + beta_diag(comp)*psi_old(comp,:)*M_sin;
    end

    % 2. Full-step evolution with the Kinetic term (in momentum space)
    % *** PROBABILITY CONSERVATION FIX IS HERE ***
    psi_k = fft(psi, [], 2);
    phi_k = fft(phi, [], 2);

    % Evolve psi and phi independently under the kinetic operator, as they
    % are decoupled in the kinetic part of the Hamiltonian.
    for j = 1:Nx
        psi_k(:, j) = K_op(:, :, j) * psi_k(:, j);
        phi_k(:, j) = K_op(:, :, j) * phi_k(:, j);
    end

    % Go back to real space and enforce reality
    psi = real(ifft(psi_k, [], 2));
    phi = real(ifft(phi_k, [], 2));

    % 3. Second half-step evolution with the Mass term
    psi_old = psi;
    phi_old = phi;
    for comp = 1:4
        psi(comp,:) = psi_old(comp,:)*M_cos - beta_diag(comp)*phi_old(comp,:)*M_sin;
        phi(comp,:) = phi_old(comp,:)*M_cos + beta_diag(comp)*psi_old(comp,:)*M_sin;
    end

    % -- Visualization and Data Storage --
    if mod(n, plot_interval) == 0
        current_time = n * dt;
        [rho, j] = calculate_probability_current(psi, phi, alpha_x, c);

        % Update plot
        set(h_plot, 'YData', rho);
        title(ax, sprintf('Probability Density at t = %.2f', current_time));
        drawnow;
        
        % Store data
        if sample_count <= num_samples
            rho_history(:, sample_count) = rho';
            j_history(:, sample_count) = j';
            time_samples(sample_count) = current_time;
            sample_count = sample_count + 1;
        end
    end
end

fprintf('Simulation finished.\n');

%% --- 6. ANALYSIS AND FINAL VISUALIZATION ---
fprintf('\nPerforming final analysis and visualization...\n');

% Check probability conservation
total_probability_final = trapz(x, rho);
fprintf('Initial Total Probability: 1.000000\n');
fprintf('Final Total Probability:   %.6f (should be ~1)\n', total_probability_final);

% -- Final Plots Figure --
figure('Position', [100, 100, 1400, 800]);
sgtitle('Real-Valued Dirac Equation Simulation Results', 'FontSize', 16, 'FontWeight', 'bold');

% Plot 1: Probability density evolution (Imagesc)
subplot(2, 3, 1);
imagesc(time_samples, x, rho_history);
xlabel('Time'); ylabel('Position (x)'); title('Probability Density Evolution');
colorbar; colormap(jet); set(gca, 'YDir', 'normal');

% Plot 2: Probability current evolution (Imagesc)
subplot(2, 3, 2);
imagesc(time_samples, x, j_history);
xlabel('Time'); ylabel('Position (x)'); title('Probability Current Evolution');
colorbar; colormap(jet); set(gca, 'YDir', 'normal');

% Plot 3: Initial and Final Density
subplot(2, 3, 3);
plot(x, rho_history(:, 1), 'b-', 'LineWidth', 2, 'DisplayName', 'Initial \rho');
hold on;
plot(x, rho_history(:, end), 'r-', 'LineWidth', 2, 'DisplayName', 'Final \rho');
xlabel('Position (x)'); ylabel('Probability Density'); title('Initial vs. Final Density');
legend; grid on;

% Plot 4: Final Psi and Phi fields (Component 1)
subplot(2, 3, 4);
plot(x, psi(1, :), 'b-', 'LineWidth', 2, 'DisplayName', '\psi_1 (Real Field)');
hold on;
plot(x, phi(1, :), 'r--', 'LineWidth', 2, 'DisplayName', '\phi_1 (Hilbert Field)');
xlabel('Position (x)'); ylabel('Field Amplitude'); title('Final Real-Valued Fields');
legend; grid on;

% Plot 5: Continuity Equation Verification
subplot(2, 3, 6);
dt_sample = time_samples(end) - time_samples(end-1);
drho_dt = (rho_history(:, end) - rho_history(:, end-1)) / dt_sample;
dj_dx = zeros(Nx, 1);
j_final = j_history(:, end);
dj_dx(2:end-1) = (j_final(3:end) - j_final(1:end-2)) / (2*dx);
plot(x, drho_dt, 'b-', 'LineWidth', 2, 'DisplayName', '\partial\rho/\partialt');
hold on;
plot(x, -dj_dx, 'r--', 'LineWidth', 2, 'DisplayName', '-\nabla \cdot j');
xlabel('Position (x)'); ylabel('Value'); title('Continuity Equation Check');
legend; grid on; xlim([-50 80]);

% Plot 6: SO(2) Symmetry Demonstration
subplot(2, 3, 5);
alpha_rot = pi/4; % Rotation angle
psi_rot = cos(alpha_rot)*psi - sin(alpha_rot)*phi;
phi_rot = sin(alpha_rot)*psi + cos(alpha_rot)*phi;
[rho_rot, ~] = calculate_probability_current(psi_rot, phi_rot, alpha_x, c);
plot(x, rho, 'k-', 'LineWidth', 2, 'DisplayName', 'Original \rho');
hold on;
plot(x, rho_rot, 'g--', 'LineWidth', 3, 'DisplayName', 'Rotated \rho');
xlabel('Position (x)'); ylabel('Probability Density'); title('SO(2) Symmetry Invariance');
legend; grid on;
fprintf('SO(2) Symmetry Check (Total Probability of Rotated State): %.6f\n', trapz(x, rho_rot));


%% ========== FUNCTION DEFINITIONS ==========

function [rho, j] = calculate_probability_current(psi, phi, alpha_x, c)
    rho = sum(psi.^2 + phi.^2, 1);
    psi_alpha_psi = zeros(1, size(psi, 2));
    phi_alpha_phi = zeros(1, size(phi, 2));
    for i = 1:size(psi, 2)
        psi_alpha_psi(i) = psi(:,i)' * alpha_x * psi(:,i);
        phi_alpha_phi(i) = phi(:,i)' * alpha_x * phi(:,i);
    end
    j = c * (psi_alpha_psi + phi_alpha_phi);
end
