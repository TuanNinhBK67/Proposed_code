# HANDOFF — FAS-SIM cell-free MIMO + PPO/MAPPO (`src/source_code`)

> File bàn giao cho Claude Code trên máy mới. Đọc file này TRƯỚC, sau đó đọc
> `docs/Claude_Code_Master_Prompt_FAS_SIM_MAPPO.md` (spec chính, ưu tiên hơn paper khi mâu thuẫn)
> và `docs/paper_draft.pdf`. Cập nhật lần cuối: 2026-12-23.

---

## 1. Dự án là gì

Viết lại từ đầu bộ mô phỏng **SIM-assisted cell-free massive MIMO, mỗi UE có 2D FAS**, sau đó xây
**centralized PPO** và **MAPPO** trên CÙNG một env (gymnasium). Người dùng là nhà nghiên cứu, cần
hiểu và duyệt từng hàm.

## 2. Quy tắc làm việc (BẮT BUỘC, memory máy cũ không đi theo)

1. **Mỗi lượt chỉ viết MỘT hàm production**, rồi DỪNG chờ người dùng duyệt.
2. **Giải thích bằng tiếng Việt**; code, docstring, comment bằng tiếng Anh.
3. **Không viết file test pytest mới.** Claude tự kiểm tra bằng script tạm (ngoài repo, ví dụ scratchpad),
   rồi cho người dùng xem log PASS/FAIL. Kèm một đoạn print ngắn để dán vào `demo_physics.py`.
   Người dùng chỉ muốn print giá trị ra xem.
4. Người dùng **tự copy hàm vào project**. Claude không sửa file trong project nếu chưa được phép.
5. **Không dùng `torch.einsum` / `np.einsum`**: viết bằng `@`, transpose, sum.
6. Mặc định chỉ đọc và sửa code. Chạy script kiểm tra ngắn thì được. Cài package hoặc train dài phải hỏi trước.
7. Ràng buộc trong master prompt (giữ nguyên văn):
   - "Do not invent numerical system parameters or training hyperparameters. Ask me for unresolved scientific decisions."
   - "Do not install dependencies, run long training, overwrite files, or make large architectural changes without my permission."
   - "Never claim a test ran if it did not." / "Never weaken a test merely to pass it."
   - "Do not modify approved functions without permission."
   - "No parallel environments, vectorized environment wrappers, or physical matrix padding."

## 3. Môi trường

- Python **3.10.0**, venv ở `Note_85/.venv` (máy mới cần tạo lại).
- Phiên bản đã chạy được:

  | Package | Phiên bản | Ghi chú |
  |---|---|---|
  | numpy | 2.2.6 | |
  | scipy | 1.15.3 | |
  | torch | 2.14.1 | bản CPU |
  | gymnasium | **1.3.0** | 1.4.0 lỗi import trên 3.10.0 |
  | pyyaml | 6.0.5 | |
  | matplotlib | 3.10.9 | |
  | pytest | **8.4.2** | phải giữ `pytest<9`: bản 9.x crash trên 3.10.0 |

- `pytest.ini` đặt `testpaths = tests` và `pythonpath = .`. Chạy từ `src/source_code`.
- Hiện có `fas_sim/_init_.py`. Tên này **sai** (cần `__init__.py`). Code vẫn chạy nhờ namespace package,
  nhưng nên nhắc người dùng đổi tên.

## 4. Cấu trúc

```
src/source_code/
  docs/               master prompt + paper_draft.pdf
  fas_sim/physics.py  TOÀN BỘ phần vật lý trong một file (34 hàm, ĐÃ XONG)
  fas_sim/reward.py   (chưa có) qos_deficit, shared_reward
  fas_sim/environment.py, rl/, ppo/, mappo/   (chưa có, phải thiết kế và duyệt trước)
  tests/physics/test_spherical_j0.py   (19 test, pass)
  PROGRESS.md         bảng tiến độ cũ, mới có 1 dòng, chưa cập nhật
```

Quy ước chung:
- Physics dùng NumPy float64/complex128. Torch chỉ xuất hiện ở biên env/policy.
- Chỉ số bắt đầu từ 0. Port flatten theo row-major, x chạy nhanh nhất: `p = n_y*Nx + n_x`.
- Mọi hàm ngẫu nhiên nhận `rng: np.random.Generator`.

## 5. Tiến độ: `physics.py` XONG (34 hàm)

**Đã kiểm tra trên chính file của người dùng (2026-12-23):**
- 29 script kiểm tra: khoảng 683 check, 0 FAIL.
- Bộ pytest tham chiếu cho hàm 1–5: 111 passed.
- `tests/physics` trong repo: 19 passed.

Hàm cuối, `ue_power_violation`, **chưa được người dùng duyệt rõ ràng**.

| Nhóm | Hàm (signature) |
|---|---|
| Geometry | `spherical_j0(x)`, `generate_fas_grid(Nx,Ny,Wx,Wy,wavelength)`, `generate_sim_grid(n_sx,n_sy,d_a)`, `generate_feed_positions(U,wavelength)`, `sample_positions(rng,n,area,margin,avoid=None,min_dist=None,max_tries=100)`, `pairwise_distances(A,B)`, `deployment_distances(ap_xy,ue_xy,h_ap,h_ue,min_d2d=None)` |
| Channel | `path_loss_umi_nlos(d3d,fc_ghz)`, `sample_shadowing(rng,shape,sigma_db)`, `large_scale_gain(pl_db,x_db)`, `spatial_correlation(pos,wavelength)`, `psd_matrix_sqrt(A,rtol=1e-10)`, `sample_complex_gaussian(rng,shape)`, `correlated_channel(beta,J_half,G,R_half)` |
| SIM | `rayleigh_sommerfeld_coupling(src_xy,dst_xy,d,area,wavelength)`, `build_coupling_matrices(n_s,U,wavelength,d_a,d_feed,d_layer)` trả về `(Q1,Q_inter)`, `phase_matrix(phi)`, `cascade_sim(phases(M,N),Q_inter)`, `sim_transfer(phases,Q1,Q_inter)` trả về `T` (N,U) |
| Association | `solve_antenna_ue_lp(beta,U)` trả về `F` (L,U,K) int64, `assign_fas_controllers(d2d)` trả về (K,) |
| FAS | `validate_activation_mask(mask,Np)`, `active_port_indices`, `activation_matrix`, `switching_count(mask_now,mask_prev,Np)` trả về int, `effective_channel(Hbar,T,mask)` |
| Transmission | `power_amplitude_matrix(p,P_max)`, `aggregate_stream_channels(H_eff_list,P_list,F)`, `mmse_combiner(D,k,sigma2)`, `compute_sinr(w,D,k,sigma2)`, `spectral_efficiency(sinr,tau_p,tau_c)`, `sum_spectral_efficiency(R)` |
| UE power | `ue_power_consumption(n_k,R_k,C_k,P_sta,P_RF,xi,B,e_sw)`, `ue_power_violation(P_UE,P_max_UE)` |

## 6. Quyết định khoa học đã chốt (không hỏi lại)

**Hình học**
- AP cao 10 m, UE cao 1.65 m.
- Khoảng cách 2D tối thiểu 10 m tới MỌI AP, đảm bảo bằng rejection sampling (không clamp).
  Báo lỗi sau 100 lần thử.
- FAS có trục chỉ 1 phần tử (singleton): đặt port ở giữa trục đó.

**Kênh**
- j0(x) = sinc(x/π). J (FAS) và R_l (SIM) đều tính bằng j0(2πd/λ) theo hình học thật.
  **R_l KHÔNG phải I.** Người dùng sẽ tự sửa câu trong Sec. IV, không cần nhắc lại.
- Path loss UMi NLoS: PL = 32.4 + 20log10(fc[GHz]) + 31.9log10(d3D).
- Shadowing N(0, 8.2²) dB, i.i.d. theo từng cặp AP–UE, cố định trong một deployment.
- β = 10^(−(PL+X)/10). G ~ CN(0,1) = (a+jb)/√2. H̄ = √β · J^½ · G · R^½, kích thước (Np,N).
- PSD sqrt dùng eigh. Clip trị riêng âm khi λmin ≥ −1e-10·λmax, ngược lại raise.

**SIM**
- Hệ số Rayleigh–Sommerfeld theo Eq. (4), S = d_a², d_a = λ/2.
- Khoảng cách giữa các layer 2.5λ.
- Feed xếp thành hàng dọc trục x, cách nhau λ/2, cách layer 1 một khoảng λ/2.
- Pha nhận mọi số thực hữu hạn; việc wrap pha để cho env/policy.

**Association**
- LP Eq. (23) giải bằng `linprog(method="highs-ds")`, tolerance 1e-10.
- **Phải chia β cho max(β) trước khi giải.** Với β thô cỡ 1e-13, HiGHS cho F không tối ưu.
- Khi có nhiều nghiệm tối ưu bằng nhau, giữ đỉnh HiGHS trả về.
- F chỉ tính lại khi β đổi.
- Controller FAS của mỗi UE là AP gần nhất theo 2D; nếu hòa, chọn AP có chỉ số nhỏ hơn.
- Một số AP không điều khiển UE nào: với L=12, K=20 có 5 AP như vậy. Cần nhớ khi thiết kế MAPPO.

**FAS**
- 1 ≤ n_k(t) ≤ Np. **Không giới hạn RF chain, không có n_max.** Số port bật là một phần của action.
- Điều kiện "≥ 1 port" do THIẾT KẾ ACTION đảm bảo: chọn n_k ∈ {1..Np} (categorical), rồi chọn
  n_k port (sampling không hoàn lại) để log-prob chính xác. `validate_activation_mask` chỉ là lưới an toàn.
- C_k = Σ|b(t) − b(t−1)|.
- Lúc reset, rút ngẫu nhiên một mask hợp lệ b(0); C_k(1) tính so với b(0).

**Truyền dẫn**
- P_l = diag(√p), Σp ≤ Pmax (tol 1e-12). Được phép không dùng hết công suất.
- D_k = Σ_l H_eff,l P_l F_l, cộng coherent.
- MMSE: w = solve(DDᴴ + σ²I, d_kk).
- R = (1 − τp/τc)·log2(1+γ), với τp = 0 cho perfect CSI.
- Mô hình pilot phụ thuộc n_k: CHƯA quyết.

**Công suất UE**
- P_UE = P_sta + n·P_RF + ξ·B·R + e_sw·C.
- **e_sw là hệ số CÔNG SUẤT [W/lần chuyển mạch]**, không có T_slot. Đã bỏ hàm `switching_power`.

**Policy decode của người dùng (đã review, không cần sửa physics)**
- Công suất: p = Pmax·σ(z0)·[σ(z1), 1−σ(z1)]. Với U > 2 dùng Pmax·σ(z0)·softmax(z_1..U).
- Pha: mod 2π.
- **Env phải ép latent z sang float64 trước khi decode.** Ở float32, σ(z0) = 1.0 nên Σp vượt Pmax
  khoảng 3e-8 và physics từ chối.
- Lưu latent z và tính log-prob trên z, không tính trên θ đã wrap.

**Reward (bước tiếp theo)**
- r = ΣR_k − λ_QoS·Σ[Rmin − R_k]^+ − λ_UE·Σ[P_UE,k − Pmax,UE]^+.
- Mục tiêu là sum-SE với soft penalty.

## 7. Việc tiếp theo (theo thứ tự)

1. Nhắc người dùng duyệt `ue_power_violation` và đổi `_init_.py` thành `__init__.py`.
2. Tạo `fas_sim/reward.py`: `qos_deficit(R, R_min)`, sau đó `shared_reward(...)`.
3. Viết test vật lý end-to-end tất định. Điều kiện: ≥2 AP, ≥2 UE, số port thay đổi qua 2 step,
   và thêm port không được làm giảm SINR MMSE.
4. Viết environment, policy, rollout, PPO, MAPPO. **Mỗi phần phải đưa thiết kế cho người dùng duyệt trước khi code.**

## 8. Câu hỏi còn mở (hỏi đúng lúc, KHÔNG tự bịa)

- Kích thước FAS Nx, Ny, Wx, Wy. Table II không có.
- n_s và M.
- P_sta, P_RF, ξ, e_sw, P_UE,max, Rmin, λ_QoS, λ_UE.
- Kênh tiến hóa thế nào trong một episode (fading mới mỗi step hay giữ nguyên).
- Thiết kế MAPPO: agent = AP; xử lý thế nào với AP không điều khiển UE nào.
- Mô hình pilot phụ thuộc n_k(t).

## 9. Lỗi trong paper người dùng sẽ tự sửa (chỉ ghi nhận)

- Eq. (20): định nghĩa e_sw là công suất.
- Paper dùng n_k cố định trong khi code dùng n_k(t) động.
- Paper dùng AGA trong khi code dùng LP.
- Sec. IV dùng path loss log-distance.
- Tên gọi không thống nhất: λ_sw và λ_UE.
- Eq. (30) đang trích dẫn "(??)".

## 10. Ghi chú kỹ thuật hữu ích

- Với SIM 3×3, mỗi khe giữa hai layer chỉ truyền khoảng 8% công suất (mặt vô hạn tiến tới khoảng π/4).
  Pha ngẫu nhiên qua M layer làm suy hao lớn.
- Eq. (23) dồn anten cho UE mạnh, ví dụ có UE nhận 10/48 anten.
- Demo cả chuỗi (pha ngẫu nhiên, chia đều công suất, 6 UE): R_sum khoảng 3.64 bit/s/Hz.
- Các script kiểm tra (`check_*.py`) và `demo_physics.py` bản đầy đủ đang nằm trong scratchpad của máy cũ,
  **KHÔNG có trong repo**. Nếu cần, Claude tự viết lại script kiểm tra trong scratchpad của máy mới.
