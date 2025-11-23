import torch
import torch.nn as nn
import numpy as np
import time
from collections import namedtuple
import os

# 確保可重現性
torch.manual_seed(1234)
np.random.seed(1234)

# ======================================================================
# 1. 配置中心 (Configuration Center)
#    - 所有超參數都在這裡設置，方便修改和管理。
# ======================================================================
class Config:
    # 物理參數
    Re = 100.0          # 雷諾數
    T_final = 10.0      # 模擬終止時間

    # 設備配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 網路結構
    # Modified MLP 通常需要稍微多一點的參數來發揮作用，這裡保持你原本的深度，但結構會改變
    layers = [3] + [128] * 6 + [3]  # [輸入(t,x,y), 隱藏層..., 輸出(u,v,p)]
    activation = nn.Tanh()

    # 重要性採樣配置
    N_collocation_uniform = 20000   # 內部均勻點
    N_collocation_boundary = 15000  # 空間邊界附近點
    N_collocation_initial = 15000   # 時間初始時刻附近點
    boundary_focus_thickness = 0.1  # 邊界附近採樣的厚度 (10%)
    initial_focus_fraction = 0.2    # 初始時刻採樣的時間範圍比例 (前 20% 的時間)
    
    N_boundary = 1000       # 每個邊界的點數
    N_initial = 60 * 60     # 初始條件點 (t=0)

    # 訓練參數
    learning_rate_adam = 1e-3   # Adam 的初始學習率
    num_epochs_adam = 50000     # Adam 訓練的 Epoch 數量
    
    # 動態損失權重配置
    use_dynamic_weights = True          # 是否啟用動態權重
    dynamic_weight_update_freq = 2000   # 每隔多少個 epoch 更新一次權重
    dynamic_weight_alpha = 0.1          # 動態權重更新的平滑因子 (EMA)
    # 【優化點 1】新增權重上限，防止權重爆炸
    dynamic_weight_max_cap = 200.0      # 給動態權重設置一個合理的上限

    # 初始損失權重 (如果啟用動態權重，這些值會被自動調整)
    lambda_pde = 1.0            # PDE 損失權重 (基準，保持為1.0)
    lambda_bc = 1.0             # 邊界條件權重 (初始值)
    lambda_ic = 1.0             # 初始條件權重 (初始值)
    lambda_p_anchor = 0.01       # 壓力錨點權重 (固定)

    # 早停機制
    early_stopping_patience = 5000 # 如果 loss 在 5000 個 epoch 內沒有改善，則停止

# 創建配置實例
cfg = Config()

# ======================================================================
# 2. PINN 神經網路模型 (*** 已優化：Modified MLP + Input Normalization ***)
# ======================================================================
class ModifiedLinear(nn.Module):
    """
    Wang et al. (2021) 提出的改進型全連接層
    Z = activation(W*X + b) * U + V
    其中 U, V 是輸入的特徵變換，用於解決梯度病態問題
    """
    def __init__(self, in_features, out_features, activation):
        super(ModifiedLinear, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.activation = activation
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_normal_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x, u, v):
        # x: 上一層的輸出
        # u, v: 原始輸入的變換 (門控信號)
        z = self.activation(self.linear(x))
        # 核心改進：將輸入信息再次注入，類似 ResNet/LSTM
        return z * u + (1 - z) * v

class PINN(nn.Module):
    def __init__(self, layers, activation, T_max):
        super(PINN, self).__init__()
        self.T_max = T_max  # 用於歸一化時間
        self.activation = activation
        
        # 編碼器 U 和 V，用於將輸入 (t,x,y) 變換到隱藏層維度
        self.encoder_u = nn.Linear(3, layers[1])
        self.encoder_v = nn.Linear(3, layers[1])
        
        # 第一層標準層
        self.layer1 = nn.Linear(3, layers[1])
        
        # 中間層 (Modified Linear Layers)
        self.hidden_layers = nn.ModuleList()
        for i in range(1, len(layers) - 2):
            self.hidden_layers.append(
                ModifiedLinear(layers[i], layers[i+1], self.activation)
            )
            
        # 輸出層
        self.output_layer = nn.Linear(layers[-2], layers[-1])
        
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_normal_(self.encoder_u.weight); nn.init.zeros_(self.encoder_u.bias)
        nn.init.xavier_normal_(self.encoder_v.weight); nn.init.zeros_(self.encoder_v.bias)
        nn.init.xavier_normal_(self.layer1.weight); nn.init.zeros_(self.layer1.bias)
        nn.init.xavier_normal_(self.output_layer.weight); nn.init.zeros_(self.output_layer.bias)

    def forward(self, txy):
        # --- 優化點 2: 輸入歸一化 (Input Normalization) ---
        # txy[:, 0] 是時間 t。我們將 t 從 [0, T_max] 映射到 [0, 1]
        # x, y 已經在 [0, 1] 之間，無需處理
        t = txy[:, 0:1] / self.T_max 
        x = txy[:, 1:2]
        y = txy[:, 2:3]
        
        # 拼接歸一化後的輸入
        inputs = torch.cat([t, x, y], dim=1)
        
        # 計算編碼向量 U, V (門控信號)
        u = self.activation(self.encoder_u(inputs))
        v = self.activation(self.encoder_v(inputs))
        
        # 第一層標準傳播
        feat = self.activation(self.layer1(inputs))
        
        # 中間層使用 Modified 結構
        for layer in self.hidden_layers:
            feat = layer(feat, u, v)
            
        # 輸出層
        output = self.output_layer(feat)
        u_out = output[:, 0:1]
        v_out = output[:, 1:2]
        p_out = output[:, 2:3]
        return u_out, v_out, p_out

# ======================================================================
# 3. 損失計算函數 (保持不變)
# ======================================================================
def compute_pde_residuals(model, t, x, y):
    t_c = t.clone().detach().requires_grad_(True)
    x_c = x.clone().detach().requires_grad_(True)
    y_c = y.clone().detach().requires_grad_(True)

    # 注意：model 內部會自動處理 t 的歸一化，這裡傳入物理時間即可
    u, v, p = model(torch.cat([t_c, x_c, y_c], dim=1))

    grad_outputs = torch.ones_like(u)

    u_t = torch.autograd.grad(u, t_c, grad_outputs=grad_outputs, create_graph=True)[0]
    u_x = torch.autograd.grad(u, x_c, grad_outputs=grad_outputs, create_graph=True)[0]
    u_y = torch.autograd.grad(u, y_c, grad_outputs=grad_outputs, create_graph=True)[0]
    v_t = torch.autograd.grad(v, t_c, grad_outputs=grad_outputs, create_graph=True)[0]
    v_x = torch.autograd.grad(v, x_c, grad_outputs=grad_outputs, create_graph=True)[0]
    v_y = torch.autograd.grad(v, y_c, grad_outputs=grad_outputs, create_graph=True)[0]
    p_x = torch.autograd.grad(p, x_c, grad_outputs=grad_outputs, create_graph=True)[0]
    p_y = torch.autograd.grad(p, y_c, grad_outputs=grad_outputs, create_graph=True)[0]

    u_xx = torch.autograd.grad(u_x, x_c, grad_outputs=grad_outputs, create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y_c, grad_outputs=grad_outputs, create_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, x_c, grad_outputs=grad_outputs, create_graph=True)[0]
    v_yy = torch.autograd.grad(v_y, y_c, grad_outputs=grad_outputs, create_graph=True)[0]

    f_u = u_t + (u * u_x + v * u_y) + p_x - (1.0 / cfg.Re) * (u_xx + u_yy)
    f_v = v_t + (u * v_x + v * v_y) + p_y - (1.0 / cfg.Re) * (v_xx + v_yy)
    f_c = u_x + v_y

    return f_u, f_v, f_c

def compute_unweighted_losses(model, data):
    """只計算未加權的損失項，返回一個字典"""
    # PDE 損失
    f_u, f_v, f_c = compute_pde_residuals(model, data.coll_t, data.coll_x, data.coll_y)
    loss_pde_u = torch.mean(f_u**2)
    loss_pde_v = torch.mean(f_v**2)
    loss_pde_c = torch.mean(f_c**2)
    loss_pde = loss_pde_u + loss_pde_v + loss_pde_c

    # 邊界條件損失
    u_bc, v_bc, _ = model(torch.cat([data.bc_t, data.bc_x, data.bc_y], dim=1))
    loss_bc = torch.mean((u_bc - data.bc_u)**2) + torch.mean((v_bc - data.bc_v)**2)

    # 初始條件損失
    u_ic, v_ic, _ = model(torch.cat([data.ic_t, data.ic_x, data.ic_y], dim=1))
    loss_ic = torch.mean(u_ic**2) + torch.mean(v_ic**2)

    # 壓力錨點損失
    _, _, p_anchor = model(data.p_anchor_txy)
    loss_p_anchor = torch.mean(p_anchor**2)
    
    losses = {
        'pde': loss_pde, 'pde_u': loss_pde_u, 'pde_v': loss_pde_v, 'pde_c': loss_pde_c,
        'bc': loss_bc, 'ic': loss_ic, 'p_anchor': loss_p_anchor
    }
    return losses

# ======================================================================
# 4. 數據生成 (*** 已修改：添加角落加密採樣 ***)
# ======================================================================
def generate_training_data():
    print("Generating training data with Importance Sampling & Corner Refinement...")
    
    # 1. 內部均勻點
    coll_t_u = torch.rand(cfg.N_collocation_uniform, 1) * cfg.T_final
    coll_x_u = torch.rand(cfg.N_collocation_uniform, 1)
    coll_y_u = torch.rand(cfg.N_collocation_uniform, 1)
    
    # 2. 空間邊界附近點
    N_b_focus = cfg.N_collocation_boundary // 4
    t_b0 = torch.rand(N_b_focus, 1) * cfg.T_final; x_b0 = torch.rand(N_b_focus, 1); y_b0 = torch.rand(N_b_focus, 1) * cfg.boundary_focus_thickness
    t_b1 = torch.rand(N_b_focus, 1) * cfg.T_final; x_b1 = torch.rand(N_b_focus, 1); y_b1 = 1.0 - torch.rand(N_b_focus, 1) * cfg.boundary_focus_thickness
    t_b2 = torch.rand(N_b_focus, 1) * cfg.T_final; x_b2 = torch.rand(N_b_focus, 1) * cfg.boundary_focus_thickness; y_b2 = torch.rand(N_b_focus, 1)
    t_b3 = torch.rand(N_b_focus, 1) * cfg.T_final; x_b3 = 1.0 - torch.rand(N_b_focus, 1) * cfg.boundary_focus_thickness; y_b3 = torch.rand(N_b_focus, 1)
    
    coll_t_b = torch.cat([t_b0, t_b1, t_b2, t_b3], dim=0)
    coll_x_b = torch.cat([x_b0, x_b1, x_b2, x_b3], dim=0)
    coll_y_b = torch.cat([y_b0, y_b1, y_b2, y_b3], dim=0)

    # 3. 初始時刻附近點
    coll_t_i = torch.rand(cfg.N_collocation_initial, 1) * (cfg.T_final * cfg.initial_focus_fraction)
    coll_x_i = torch.rand(cfg.N_collocation_initial, 1)
    coll_y_i = torch.rand(cfg.N_collocation_initial, 1)

    # ==================================================================
    # 【優化修改】添加底部角落加密採樣 (Corner Refinement)
    # 專門針對 (0,0) 和 (1,0) 附近的次級渦區域進行高密度採樣
    # ==================================================================
    N_corner = 2000  # 專門給角落分配的點數
    corner_size = 0.15 # 角落區域的大小 (0.15 x 0.15)
    
    # 左下角 (0,0)
    t_c1 = torch.rand(N_corner, 1) * cfg.T_final
    x_c1 = torch.rand(N_corner, 1) * corner_size
    y_c1 = torch.rand(N_corner, 1) * corner_size
    
    # 右下角 (1,0)
    t_c2 = torch.rand(N_corner, 1) * cfg.T_final
    x_c2 = 1.0 - torch.rand(N_corner, 1) * corner_size
    y_c2 = torch.rand(N_corner, 1) * corner_size
    
    # 合併角落點
    coll_t_corner = torch.cat([t_c1, t_c2], dim=0)
    coll_x_corner = torch.cat([x_c1, x_c2], dim=0)
    coll_y_corner = torch.cat([y_c1, y_c2], dim=0)
    
    print(f"  [Optimization] Added {coll_t_corner.shape[0]} points specifically for bottom corners (Moffatt eddies).")
    # ==================================================================
    
    # 合併所有 Collocation points (包含新增的角落點)
    coll_t = torch.cat([coll_t_u, coll_t_b, coll_t_i, coll_t_corner], dim=0)
    coll_x = torch.cat([coll_x_u, coll_x_b, coll_x_i, coll_x_corner], dim=0)
    coll_y = torch.cat([coll_y_u, coll_y_b, coll_y_i, coll_y_corner], dim=0)
    
    # --- 優化點 3: 剔除角點奇異性 (Corner Singularity Removal) ---
    # 頂蓋驅動流在 (0,1) 和 (1,1) 處速度不連續，剔除這些點附近的 PDE 採樣點
    corner_radius = 0.05
    dist_top_left = torch.sqrt((coll_x - 0)**2 + (coll_y - 1)**2)
    dist_top_right = torch.sqrt((coll_x - 1)**2 + (coll_y - 1)**2)
    
    # 創建掩碼：只保留距離角點大於半徑的點
    mask = (dist_top_left > corner_radius) & (dist_top_right > corner_radius)
    mask = mask.flatten()
    
    # 應用過濾
    original_count = coll_t.shape[0]
    coll_t = coll_t[mask]
    coll_x = coll_x[mask]
    coll_y = coll_y[mask]
    print(f"  [Optimization] Filtered {original_count - coll_t.shape[0]} points near singular corners.")
    # ---------------------------------------------------------

    # 邊界點 (Boundary points)
    t_lid = torch.rand(cfg.N_boundary, 1) * cfg.T_final; x_lid = torch.rand(cfg.N_boundary, 1); y_lid = torch.ones_like(x_lid); u_lid = torch.ones_like(x_lid); v_lid = torch.zeros_like(x_lid)
    t_bot = torch.rand(cfg.N_boundary, 1) * cfg.T_final; x_bot = torch.rand(cfg.N_boundary, 1); y_bot = torch.zeros_like(x_bot)
    t_left = torch.rand(cfg.N_boundary, 1) * cfg.T_final; y_left = torch.rand(cfg.N_boundary, 1); x_left = torch.zeros_like(y_left)
    t_right = torch.rand(cfg.N_boundary, 1) * cfg.T_final; y_right = torch.rand(cfg.N_boundary, 1); x_right = torch.ones_like(y_right)

    bc_t = torch.cat([t_lid, t_bot, t_left, t_right], dim=0)
    bc_x = torch.cat([x_lid, x_bot, x_left, x_right], dim=0)
    bc_y = torch.cat([y_lid, y_bot, y_left, y_right], dim=0)
    bc_u = torch.cat([u_lid, torch.zeros_like(x_bot), torch.zeros_like(y_left), torch.zeros_like(y_right)], dim=0)
    bc_v = torch.zeros_like(bc_u)

    # 初始條件點 (Initial condition points, t=0)
    sqrt_N_initial = int(np.sqrt(cfg.N_initial))
    x_ic_grid = torch.linspace(0, 1, sqrt_N_initial); y_ic_grid = torch.linspace(0, 1, sqrt_N_initial)
    x_ic_mesh, y_ic_mesh = torch.meshgrid(x_ic_grid, y_ic_grid, indexing='ij')
    ic_x = x_ic_mesh.flatten().unsqueeze(1); ic_y = y_ic_mesh.flatten().unsqueeze(1); ic_t = torch.zeros_like(ic_x)

    # 壓力錨點
    p_anchor_txy = torch.tensor([[0.0, 0.5, 0.5]], dtype=torch.float32)

    # 打包並移動到設備
    Data = namedtuple('Data', ['coll_t', 'coll_x', 'coll_y', 'bc_t', 'bc_x', 'bc_y', 'bc_u', 'bc_v', 'ic_t', 'ic_x', 'ic_y', 'p_anchor_txy'])
    data = Data(
        coll_t.to(cfg.device), coll_x.to(cfg.device), coll_y.to(cfg.device),
        bc_t.to(cfg.device), bc_x.to(cfg.device), bc_y.to(cfg.device), bc_u.to(cfg.device), bc_v.to(cfg.device),
        ic_t.to(cfg.device), ic_x.to(cfg.device), ic_y.to(cfg.device),
        p_anchor_txy.to(cfg.device)
    )
    
    print(f"  Total collocation points: {data.coll_t.shape[0]} (Uniform: {cfg.N_collocation_uniform}, Boundary-focused: {coll_t_b.shape[0]}, Initial-focused: {cfg.N_collocation_initial})")
    print(f"  Boundary points: {data.bc_t.shape[0]}")
    print(f"  Initial points: {data.ic_t.shape[0]}")
    print("="*70)
    return data

# ======================================================================
# 5. 訓練輔助函數 (*** 已適配新架構 ***)
# ======================================================================
def update_dynamic_weights(model, unweighted_losses, current_weights):
    """
    【優化點 4】將動態權重更新邏輯封裝成獨立函數，並採用更穩定的策略。
    """
    # 由於更換了 Modified MLP，這裡需要指向最後一層隱藏層的線性部分來計算梯度
    # ModifiedPINN 使用 hidden_layers (ModuleList)，最後一層是 hidden_layers[-1]
    target_params = model.hidden_layers[-1].linear.parameters()
    
    # 計算各損失分量相對於目標參數的梯度範數
    grad_pde = torch.autograd.grad(unweighted_losses['pde'], target_params, retain_graph=True, allow_unused=True)
    grad_norm_pde = torch.norm(torch.cat([g.flatten() for g in grad_pde if g is not None])).detach()

    # 重新獲取參數，避免圖被意外釋放
    target_params = model.hidden_layers[-1].linear.parameters()
    grad_bc = torch.autograd.grad(unweighted_losses['bc'], target_params, retain_graph=True, allow_unused=True)
    grad_norm_bc = torch.norm(torch.cat([g.flatten() for g in grad_bc if g is not None])).detach()
    
    # 重新獲取參數
    target_params = model.hidden_layers[-1].linear.parameters()
    grad_ic = torch.autograd.grad(unweighted_losses['ic'], target_params, retain_graph=True, allow_unused=True)
    grad_norm_ic = torch.norm(torch.cat([g.flatten() for g in grad_ic if g is not None])).detach()

    # 【優化點 3】使用 PDE 梯度作為基準，而不是不穩定的 max_grad_norm
    eps = 1e-8
    target_lambda_bc = grad_norm_pde / (grad_norm_bc + eps)
    target_lambda_ic = grad_norm_pde / (grad_norm_ic + eps)
    
    # 使用指數移動平均 (EMA) 平滑地更新權重
    alpha = cfg.dynamic_weight_alpha
    new_lambda_bc = (1 - alpha) * current_weights['bc'] + alpha * target_lambda_bc
    new_lambda_ic = (1 - alpha) * current_weights['ic'] + alpha * target_lambda_ic
    
    # 【優化點 1】對權重施加上限，防止權重爆炸
    current_weights['bc'] = torch.clamp(new_lambda_bc, max=cfg.dynamic_weight_max_cap)
    current_weights['ic'] = torch.clamp(new_lambda_ic, max=cfg.dynamic_weight_max_cap)
    
    print(f"--- Dynamic weights updated ---")
    print(f"  Grad Norms (PDE/BC/IC): {grad_norm_pde:.2e}, {grad_norm_bc:.2e}, {grad_norm_ic:.2e}")
    print(f"  New Weights (BC/IC): {current_weights['bc'].item():.2f}, {current_weights['ic'].item():.2f} (Capped at {cfg.dynamic_weight_max_cap})")
    print("-------------------------------")

    return current_weights

# ======================================================================
# 6. 訓練主循環 (保持不變)
# ======================================================================
def train(model, data):
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate_adam)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_adam, T_max=cfg.num_epochs_adam, eta_min=1e-6)

    weights = {
        'pde': torch.tensor([cfg.lambda_pde], device=cfg.device),
        'bc': torch.tensor([cfg.lambda_bc], device=cfg.device),
        'ic': torch.tensor([cfg.lambda_ic], device=cfg.device),
        'p_anchor': torch.tensor([cfg.lambda_p_anchor], device=cfg.device)
    }
    
    # 【優化點 2】早停機制基於未加權損失
    best_unweighted_loss = float('inf')
    patience_counter = 0
    history = {'adam': [], 'lbfgs': []}
    
    print("="*70); print("Phase 1: Training with Adam optimizer"); print("="*70)
    start_time = time.time()
    
    for epoch in range(1, cfg.num_epochs_adam + 1):
        model.train()
        optimizer_adam.zero_grad()
        
        # 步驟 1: 計算所有未加權的損失
        unweighted_losses = compute_unweighted_losses(model, data)
        
        # 步驟 2: (可選) 更新動態權重
        if cfg.use_dynamic_weights and epoch % cfg.dynamic_weight_update_freq == 0 and epoch > 1:
            # 需要 unweighted_losses 中的張量保持計算圖，以便計算梯度
            weights = update_dynamic_weights(model, unweighted_losses, weights)

        # 步驟 3: 使用當前權重組合總損失
        total_loss = (weights['pde'] * unweighted_losses['pde'] +
                      weights['bc'] * unweighted_losses['bc'] +
                      weights['ic'] * unweighted_losses['ic'] +
                      weights['p_anchor'] * unweighted_losses['p_anchor'])
        
        # 步驟 4: 標準的反向傳播和優化
        total_loss.backward()
        optimizer_adam.step()
        scheduler.step()

        # --- 早停和日誌記錄邏輯 (已優化) ---
        # 【優化點 2】使用未加權總損失來判斷模型是否改善
        unweighted_total_loss = (unweighted_losses['pde'] + unweighted_losses['bc'] + unweighted_losses['ic']).item()
        
        history['adam'].append({
            'epoch': epoch,
            'weighted_loss': total_loss.item(),
            'unweighted_loss': unweighted_total_loss
        })

        if unweighted_total_loss < best_unweighted_loss:
            best_unweighted_loss = unweighted_total_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1

        if epoch % 1000 == 0 or epoch == 1:
            elapsed = time.time() - start_time
            print(f"Epoch [{epoch}/{cfg.num_epochs_adam}] ({elapsed:.1f}s) | LR: {scheduler.get_last_lr()[0]:.2e}")
            # 【優化點 4】增強日誌，同時顯示加權和未加權損失
            print(f"  Loss (W): {total_loss.item():.6e} | Loss (UW): {unweighted_total_loss:.6e} | Best (UW): {best_unweighted_loss:.6e} | Patience: {patience_counter}/{cfg.early_stopping_patience}")
            weighted_pde = weights['pde'].item() * unweighted_losses['pde'].item()
            weighted_bc = weights['bc'].item() * unweighted_losses['bc'].item()
            weighted_ic = weights['ic'].item() * unweighted_losses['ic'].item()
            print(f"  Weighted Losses -> PDE: {weighted_pde:.4e}, BC: {weighted_bc:.4e}, IC: {weighted_ic:.4e}")
            print(f"  Unweighted Losses -> PDE(u,v,c): {unweighted_losses['pde_u'].item():.4e}, {unweighted_losses['pde_v'].item():.4e}, {unweighted_losses['pde_c'].item():.4e}")
            print(f"  Current Weights -> BC: {weights['bc'].item():.2f}, IC: {weights['ic'].item():.2f}")
            print("-" * 70)

        if patience_counter >= cfg.early_stopping_patience:
            print(f"Early stopping at epoch {epoch} due to no improvement in unweighted loss."); break
            
    print(f"Adam phase finished. Best unweighted loss: {best_unweighted_loss:.6e}")

    # --- L-BFGS 優化階段 (保持不變，但使用最終權重) ---
    print("\n" + "="*70); print("Phase 2: Fine-tuning with L-BFGS optimizer"); print("="*70)
    model.load_state_dict(torch.load('best_model.pth'))
    
    optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=5000, line_search_fn="strong_wolfe")

    # 在 L-BFGS 中，我們使用 Adam 階段結束時的最終權重
    final_weights_for_lbfgs = {k: v.item() for k, v in weights.items()}

    def closure():
        optimizer_lbfgs.zero_grad()
        unweighted = compute_unweighted_losses(model, data)
        total_loss_lbfgs = sum(final_weights_for_lbfgs[k] * unweighted[k] for k in final_weights_for_lbfgs)
        total_loss_lbfgs.backward()
        
        if not hasattr(closure, "iter_count"): closure.iter_count = 0
        if closure.iter_count % 100 == 0:
             unweighted_total = (unweighted['pde'] + unweighted['bc'] + unweighted['ic']).item()
             print(f"  L-BFGS iter [{closure.iter_count}]: Loss (W) = {total_loss_lbfgs.item():.6e} | Loss (UW) = {unweighted_total:.6e}")
        history['lbfgs'].append(total_loss_lbfgs.item())
        closure.iter_count += 1
        return total_loss_lbfgs

    optimizer_lbfgs.step(closure)
    
    final_unweighted_losses = compute_unweighted_losses(model, data)
    final_unweighted_total = (final_unweighted_losses['pde'] + final_unweighted_losses['bc'] + final_unweighted_losses['ic']).item()
    print(f"\nL-BFGS phase finished. Final unweighted loss: {final_unweighted_total:.6e}")
    
    return history

# ======================================================================
# 7. 主函數 (*** 已適配新架構 ***)
# ======================================================================
def main():
    if not os.path.exists('best_model.pth'):
        print("="*70); print(f"Using device: {cfg.device}"); print(f"PyTorch version: {torch.__version__}")
        if torch.cuda.is_available(): print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print("="*70)
        
        print("Configuration:")
        print(f"  Re = {cfg.Re}, T_final = {cfg.T_final}")
        print(f"  Network: {len(cfg.layers)-2} layers x {cfg.layers[1]} neurons (Modified MLP)")
        print(f"  Sampling: Uniform({cfg.N_collocation_uniform}) + Boundary({cfg.N_collocation_boundary}) + Initial({cfg.N_collocation_initial})")
        print(f"  Dynamic Weights: {cfg.use_dynamic_weights} (Update Freq: {cfg.dynamic_weight_update_freq}, Alpha: {cfg.dynamic_weight_alpha}, Max Cap: {cfg.dynamic_weight_max_cap})")
        print("="*70)

        # 這裡傳入 cfg.T_final 用於模型內部的時間歸一化
        model = PINN(cfg.layers, cfg.activation, cfg.T_final).to(cfg.device)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total trainable parameters: {total_params:,}"); print("="*70)

        data = generate_training_data()
        history = train(model, data)

        print("\nTraining complete."); print("="*70)
        
        print("Saving data for visualization...")
        adam_loss_data = np.array([[d['epoch'], d['weighted_loss'], d['unweighted_loss']] for d in history['adam']])
        np.save('loss_history_adam.npy', adam_loss_data)
        if history['lbfgs']: np.save('loss_history_lbfgs.npy', np.array(history['lbfgs']))
        np.savez(
            'training_points.npz',
            coll_x=data.coll_x.cpu().numpy(), coll_y=data.coll_y.cpu().numpy(),
            bc_x=data.bc_x.cpu().numpy(), bc_y=data.bc_y.cpu().numpy(),
            ic_x=data.ic_x.cpu().numpy(), ic_y=data.ic_y.cpu().numpy()
        )
        torch.save(model.state_dict(), 'final_model.pth')
        print("Data saved successfully: 'loss_history_*.npy', 'training_points.npz', 'best_model.pth', 'final_model.pth'")
        print("You can now run a separate script for visualization.")
        print("="*70)
    else:
        print("Found existing 'best_model.pth'. Skipping training.")
        print("To re-train, please delete 'best_model.pth', 'final_model.pth' and run again.")


if __name__ == "__main__":
    main()