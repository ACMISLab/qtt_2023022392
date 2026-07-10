/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3963
 * Dataset record id: teacher::codenet_978929cbf5f6a81e_variant_b::grounded_direct_v1
 * sample_id: codenet_978929cbf5f6a81e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
void prime_neighborhood_average(const int *grid, int rows, int cols, int max_value, unsigned char *is_prime, int *out) {
    if (!grid || !is_prime || !out || rows <= 0 || cols <= 0 || max_value < 1) {
        return;
    }

    for (int v = 0; v <= max_value; ++v) {
        is_prime[v] = 1;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= max_value / p; ++p) {
        if (!is_prime[p]) {
            continue;
        }
        for (int m = p * p; m <= max_value; m += p) {
            is_prime[m] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int cnt = 0;

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int base = rr * cols;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int val = grid[base + cc];
                    if (val >= 0 && val <= max_value && is_prime[val]) {
                        sum += val;
                        ++cnt;
                    }
                }
            }

            out[r * cols + c] = (cnt > 0) ? (sum + cnt / 2) / cnt : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighborhood_average(const int *grid, int rows, int cols, int max_value, unsigned char *is_prime, int *out)
{
    if (!grid || !is_prime || !out || rows <= 0 || cols <= 0 || max_value < 1) {
        return;
    }

    for (int v = 0; v <= max_value; ++v) {
        is_prime[v] = 1;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }
    for (int p = 2; p <= max_value / p; ++p) {
        if (!is_prime[p]) {
            continue;
        }
        for (int m = p * p; m <= max_value; m += p) {
            is_prime[m] = 0;
        }
    }

    int total = rows * cols;
    int val_map[total];
    int cnt_map[total];
    for (int i = 0; i < total; ++i) {
        int v = grid[i];
        if (v >= 0 && v <= max_value && is_prime[v]) {
            val_map[i] = v;
            cnt_map[i] = 1;
        } else {
            val_map[i] = 0;
            cnt_map[i] = 0;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int cnt = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int base = rr * cols;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += val_map[base + cc];
                        cnt += cnt_map[base + cc];
                    }
                }
                out[r * cols + c] = (cnt > 0) ? (sum + cnt / 2) / cnt : 0;
            }
        }
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *v0 = val_map + (r - 1) * cols;
        const int *v1 = val_map + r * cols;
        const int *v2 = val_map + (r + 1) * cols;
        const int *k0 = cnt_map + (r - 1) * cols;
        const int *k1 = cnt_map + r * cols;
        const int *k2 = cnt_map + (r + 1) * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t vs = __riscv_vmv_v_x_i32m1(0, vl);
            vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1((const int32_t *)(v0 + c - 1), vl), vl);
            vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1((const int32_t *)(v0 + c), vl), vl);
            vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1((const int32_t *)(v0 + c + 1), vl), vl);
            vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1((const int32_t *)(v1 + c - 1), vl), vl);
            vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1((const int32_t *)(v1 + c), vl), vl);
            vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1((const int32_t *)(v1 + c + 1), vl), vl);
            vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1((const int32_t *)(v2 + c - 1), vl), vl);
            vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1((const int32_t *)(v2 + c), vl), vl);
            vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1((const int32_t *)(v2 + c + 1), vl), vl);

            vint32m1_t vc = __riscv_vmv_v_x_i32m1(0, vl);
            vc = __riscv_vadd_vv_i32m1(vc, __riscv_vle32_v_i32m1((const int32_t *)(k0 + c - 1), vl), vl);
            vc = __riscv_vadd_vv_i32m1(vc, __riscv_vle32_v_i32m1((const int32_t *)(k0 + c), vl), vl);
            vc = __riscv_vadd_vv_i32m1(vc, __riscv_vle32_v_i32m1((const int32_t *)(k0 + c + 1), vl), vl);
            vc = __riscv_vadd_vv_i32m1(vc, __riscv_vle32_v_i32m1((const int32_t *)(k1 + c - 1), vl), vl);
            vc = __riscv_vadd_vv_i32m1(vc, __riscv_vle32_v_i32m1((const int32_t *)(k1 + c), vl), vl);
            vc = __riscv_vadd_vv_i32m1(vc, __riscv_vle32_v_i32m1((const int32_t *)(k1 + c + 1), vl), vl);
            vc = __riscv_vadd_vv_i32m1(vc, __riscv_vle32_v_i32m1((const int32_t *)(k2 + c - 1), vl), vl);
            vc = __riscv_vadd_vv_i32m1(vc, __riscv_vle32_v_i32m1((const int32_t *)(k2 + c), vl), vl);
            vc = __riscv_vadd_vv_i32m1(vc, __riscv_vle32_v_i32m1((const int32_t *)(k2 + c + 1), vl), vl);

            vbool32_t mask_zero = __riscv_vmseq_vx_i32m1_b32(vc, 0, vl);
            vint32m1_t vc_half = __riscv_vsra_vx_i32m1(vc, 1, vl);
            vint32m1_t numerator = __riscv_vadd_vv_i32m1(vs, vc_half, vl);

            vint32m1_t vc_safe = vc;
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vc_fix = __riscv_vsub_vv_i32m1(ones, vc_safe, vl);
            vc_safe = __riscv_vadd_vv_i32m1_m(mask_zero, vc_safe, vc_fix, vl);

            vint32m1_t q = __riscv_vdiv_vv_i32m1(numerator, vc_safe, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t q_neg = __riscv_vsub_vv_i32m1(vzero, q, vl);
            q = __riscv_vadd_vv_i32m1_m(mask_zero, q, q_neg, vl);

            __riscv_vse32_v_i32m1((int32_t *)(out + r * cols + c), q, vl);

            c += (int)vl;
        }

        {
            int sum = 0;
            int cnt = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                int base = rr * cols;
                for (int cc = 0; cc <= 1; ++cc) {
                    sum += val_map[base + cc];
                    cnt += cnt_map[base + cc];
                }
            }
            out[r * cols] = (cnt > 0) ? (sum + cnt / 2) / cnt : 0;
        }

        {
            int sum = 0;
            int cnt = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                int base = rr * cols;
                for (int cc = cols - 2; cc <= cols - 1; ++cc) {
                    sum += val_map[base + cc];
                    cnt += cnt_map[base + cc];
                }
            }
            out[r * cols + (cols - 1)] = (cnt > 0) ? (sum + cnt / 2) / cnt : 0;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int sum_top = 0;
        int cnt_top = 0;
        for (int rr = 0; rr <= 1; ++rr) {
            int base = rr * cols;
            int c0 = c - 1;
            int c1 = c + 1;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;
            for (int cc = c0; cc <= c1; ++cc) {
                sum_top += val_map[base + cc];
                cnt_top += cnt_map[base + cc];
            }
        }
        out[c] = (cnt_top > 0) ? (sum_top + cnt_top / 2) / cnt_top : 0;
    }

    if (rows > 1) {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int sum_bot = 0;
            int cnt_bot = 0;
            for (int rr = rows - 2; rr <= rows - 1; ++rr) {
                int base = rr * cols;
                int c0 = c - 1;
                int c1 = c + 1;
                if (c0 < 0) c0 = 0;
                if (c1 >= cols) c1 = cols - 1;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum_bot += val_map[base + cc];
                    cnt_bot += cnt_map[base + cc];
                }
            }
            out[r * cols + c] = (cnt_bot > 0) ? (sum_bot + cnt_bot / 2) / cnt_bot : 0;
        }
    }
}
