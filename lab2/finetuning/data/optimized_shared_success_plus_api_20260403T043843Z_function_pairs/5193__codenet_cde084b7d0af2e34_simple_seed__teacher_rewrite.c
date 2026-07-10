/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5193
 * Dataset record id: teacher::codenet_cde084b7d0af2e34_simple_seed::grounded_direct_v1
 * sample_id: codenet_cde084b7d0af2e34_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int find_next_pair_simple(const int *ys, const int *xs, int n, int H, int W, int *res) {
    int base = H * H + W * W;
    int best = 2147483647;
    int best_y = 0;
    int best_x = 0;
    for (int i = 0; i < n; ++i) {
        int y = ys[i];
        int x = xs[i];
        int dh = x * x + y * y;
        int take = (dh > base) && (dh < best);
        best = take ? dh : best;
        best_y = take ? y : best_y;
        best_x = take ? x : best_x;
    }
    if (best == 2147483647) {
        return 0;
    }
    res[0] = best_y;
    res[1] = best_x;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_next_pair_simple(const int *ys, const int *xs, int n, int H, int W, int *res)
{
    int base = H * H + W * W;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(INT32_MAX, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(ys + i), vl);
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(xs + i), vl);

        vint32m1_t vyy = __riscv_vmul_vv_i32m1(vy, vy, vl);
        vint32m1_t vxx = __riscv_vmul_vv_i32m1(vx, vx, vl);
        vint32m1_t vdh = __riscv_vadd_vv_i32m1(vxx, vyy, vl);

        vbool32_t mvalid = __riscv_vmsgt_vx_i32m1_b32(vdh, base, vl);
        vint32m1_t vmax = __riscv_vmv_v_x_i32m1(INT32_MAX, vl);
        vint32m1_t vdh_sel = __riscv_vmerge_vvm_i32m1(vmax, vdh, mvalid, vl);

        vbest = __riscv_vmin_vv_i32m1(vbest, vdh_sel, vl);
        i += (int)vl;
    }

    size_t vl1 = __riscv_vsetvl_e32m1(1);
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(INT32_MAX, vl1);
    size_t vlfull = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vmin = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlfull);
    int best = __riscv_vmv_x_s_i32m1_i32(vmin);

    if (best == INT32_MAX) {
        return 0;
    }

    int best_y = 0;
    int best_x = 0;
    for (int i = 0; i < n; ++i) {
        int y = ys[i];
        int x = xs[i];
        int dh = x * x + y * y;
        if (dh > base && dh == best) {
            best_y = y;
            best_x = x;
            break;
        }
    }

    res[0] = best_y;
    res[1] = best_x;
    return 1;
}
