/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0960
 * Dataset record id: teacher::codenet_1efbfb3c421d0e49_simple_seed::grounded_direct_v1
 * sample_id: codenet_1efbfb3c421d0e49_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void relax_tetra_step(int *restrict dp, int *restrict dp_odd, int max_n, int tetra, int update_odd) {
    if (update_odd) {
        for (int i = 0; i + tetra <= max_n; ++i) {
            int idx = i + tetra;
            int v = dp[i] + 1;
            dp[idx] = (dp[idx] < v) ? dp[idx] : v;
            int v_odd = dp_odd[i] + 1;
            dp_odd[idx] = (dp_odd[idx] < v_odd) ? dp_odd[idx] : v_odd;
        }
    } else {
        for (int i = 0; i + tetra <= max_n; ++i) {
            int idx = i + tetra;
            int v = dp[i] + 1;
            dp[idx] = (dp[idx] < v) ? dp[idx] : v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_tetra_step(int *restrict dp, int *restrict dp_odd, int max_n, int tetra, int update_odd)
{
    if (tetra <= 0 || tetra > max_n) {
        return;
    }
    int n = max_n - tetra + 1;
    if (n <= 0) {
        return;
    }

    if (tetra == 1) {
        if (update_odd) {
            for (int i = 0; i < n; ++i) {
                int idx = i + 1;
                int v = dp[i] + 1;
                if (dp[idx] > v) {
                    dp[idx] = v;
                }
                int v_odd = dp_odd[i] + 1;
                if (dp_odd[idx] > v_odd) {
                    dp_odd[idx] = v_odd;
                }
            }
        } else {
            for (int i = 0; i < n; ++i) {
                int idx = i + 1;
                int v = dp[i] + 1;
                if (dp[idx] > v) {
                    dp[idx] = v;
                }
            }
        }
        return;
    }

    if (update_odd) {
        for (int i = 0; i < n; ) {
            size_t avl = (size_t)(n - i);
            if (avl > (size_t)tetra) {
                avl = (size_t)tetra;
            }
            size_t vl = __riscv_vsetvl_e32m1(avl);

            vint32m1_t v_src = __riscv_vle32_v_i32m1((const int32_t *)(dp + i), vl);
            v_src = __riscv_vadd_vx_i32m1(v_src, 1, vl);
            int32_t *dst = (int32_t *)(dp + i + tetra);
            vint32m1_t v_dst = __riscv_vle32_v_i32m1(dst, vl);
            vint32m1_t v_out = __riscv_vmin_vv_i32m1(v_dst, v_src, vl);
            __riscv_vse32_v_i32m1(dst, v_out, vl);

            vint32m1_t v_src_odd = __riscv_vle32_v_i32m1((const int32_t *)(dp_odd + i), vl);
            v_src_odd = __riscv_vadd_vx_i32m1(v_src_odd, 1, vl);
            int32_t *dst_odd = (int32_t *)(dp_odd + i + tetra);
            vint32m1_t v_dst_odd = __riscv_vle32_v_i32m1(dst_odd, vl);
            vint32m1_t v_out_odd = __riscv_vmin_vv_i32m1(v_dst_odd, v_src_odd, vl);
            __riscv_vse32_v_i32m1(dst_odd, v_out_odd, vl);

            i += (int)vl;
        }
    } else {
        for (int i = 0; i < n; ) {
            size_t avl = (size_t)(n - i);
            if (avl > (size_t)tetra) {
                avl = (size_t)tetra;
            }
            size_t vl = __riscv_vsetvl_e32m1(avl);

            vint32m1_t v_src = __riscv_vle32_v_i32m1((const int32_t *)(dp + i), vl);
            v_src = __riscv_vadd_vx_i32m1(v_src, 1, vl);
            int32_t *dst = (int32_t *)(dp + i + tetra);
            vint32m1_t v_dst = __riscv_vle32_v_i32m1(dst, vl);
            vint32m1_t v_out = __riscv_vmin_vv_i32m1(v_dst, v_src, vl);
            __riscv_vse32_v_i32m1(dst, v_out, vl);

            i += (int)vl;
        }
    }
}
