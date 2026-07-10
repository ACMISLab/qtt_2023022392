/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0379
 * Dataset record id: teacher::codenet_068b8f10776845a7_variant_b::grounded_direct_v1
 * sample_id: codenet_068b8f10776845a7_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void count_k_step_walks(int n, long long steps, int mod, const int adj[n][n], const int start[n], int out[n]) {
    int i, j, k;
    if (n <= 0 || mod <= 0) {
        return;
    }

    int power_mat[n][n];
    int squared[n][n];
    int state[n];
    int next_state[n];

    for (i = 0; i < n; ++i) {
        int v = start[i] % mod;
        if (v < 0) {
            v += mod;
        }
        state[i] = v;

        for (j = 0; j < n; ++j) {
            int w = adj[i][j] % mod;
            if (w < 0) {
                w += mod;
            }
            power_mat[i][j] = w;
        }
    }

    while (steps > 0) {
        if (steps & 1LL) {
            for (i = 0; i < n; ++i) {
                long long sum = 0;
                for (j = 0; j < n; ++j) {
                    sum += (long long)power_mat[i][j] * state[j];
                    sum %= mod;
                }
                next_state[i] = (int)sum;
            }
            for (i = 0; i < n; ++i) {
                state[i] = next_state[i];
            }
        }

        for (i = 0; i < n; ++i) {
            for (j = 0; j < n; ++j) {
                long long sum = 0;
                for (k = 0; k < n; ++k) {
                    sum += (long long)power_mat[i][k] * power_mat[k][j];
                    sum %= mod;
                }
                squared[i][j] = (int)sum;
            }
        }

        for (i = 0; i < n; ++i) {
            for (j = 0; j < n; ++j) {
                power_mat[i][j] = squared[i][j];
            }
        }

        steps >>= 1;
    }

    for (i = 0; i < n; ++i) {
        out[i] = state[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void count_k_step_walks(int n, long long steps, int mod, const int adj[n][n], const int start[n], int out[n])
{
    int i, j, k;
    if (n <= 0 || mod <= 0) {
        return;
    }

    int power_mat[n][n];
    int squared[n][n];
    int state[n];
    int next_state[n];
    int64_t red_buf[1];
    const ptrdiff_t col_byte_stride = (ptrdiff_t)n * (ptrdiff_t)sizeof(int);

    for (i = 0; i < n; ++i) {
        int v = start[i] % mod;
        if (v < 0) {
            v += mod;
        }
        state[i] = v;

        for (j = 0; j < n; ++j) {
            int w = adj[i][j] % mod;
            if (w < 0) {
                w += mod;
            }
            power_mat[i][j] = w;
        }
    }

    while (steps > 0) {
        if (steps & 1LL) {
            for (i = 0; i < n; ++i) {
                long long sum = 0;
                j = 0;
                while (j < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                    vint32m1_t va = __riscv_vle32_v_i32m1(&power_mat[i][j], vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1(&state[j], vl);
                    vint64m2_t vprod = __riscv_vwmul_vv_i64m2(va, vb, vl);

                    vl = __riscv_vsetvl_e64m2(vl);
                    vint64m2_t vterm = __riscv_vrem_vx_i64m2(vprod, (long long)mod, vl);
                    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, 1);
                    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vterm, vacc, vl);
                    __riscv_vse64_v_i64m1(red_buf, vred, 1);

                    sum += (long long)red_buf[0];
                    sum %= (long long)mod;
                    j += (int)vl;
                }
                next_state[i] = (int)sum;
            }

            i = 0;
            while (i < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vint32m1_t v = __riscv_vle32_v_i32m1(&next_state[i], vl);
                __riscv_vse32_v_i32m1(&state[i], v, vl);
                i += (int)vl;
            }
        }

        for (i = 0; i < n; ++i) {
            for (j = 0; j < n; ++j) {
                long long sum = 0;
                k = 0;
                while (k < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
                    vint32m1_t va = __riscv_vle32_v_i32m1(&power_mat[i][k], vl);
                    vint32m1_t vb = __riscv_vlse32_v_i32m1(&power_mat[k][j], col_byte_stride, vl);
                    vint64m2_t vprod = __riscv_vwmul_vv_i64m2(va, vb, vl);

                    vl = __riscv_vsetvl_e64m2(vl);
                    vint64m2_t vterm = __riscv_vrem_vx_i64m2(vprod, (long long)mod, vl);
                    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, 1);
                    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vterm, vacc, vl);
                    __riscv_vse64_v_i64m1(red_buf, vred, 1);

                    sum += (long long)red_buf[0];
                    sum %= (long long)mod;
                    k += (int)vl;
                }
                squared[i][j] = (int)sum;
            }
        }

        for (i = 0; i < n; ++i) {
            j = 0;
            while (j < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                vint32m1_t v = __riscv_vle32_v_i32m1(&squared[i][j], vl);
                __riscv_vse32_v_i32m1(&power_mat[i][j], v, vl);
                j += (int)vl;
            }
        }

        steps >>= 1;
    }

    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(&state[i], vl);
        __riscv_vse32_v_i32m1(&out[i], v, vl);
        i += (int)vl;
    }
}
