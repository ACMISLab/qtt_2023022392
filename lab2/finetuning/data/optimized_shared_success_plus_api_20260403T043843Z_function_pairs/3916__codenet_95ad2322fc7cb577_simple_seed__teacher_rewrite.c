/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3916
 * Dataset record id: teacher::codenet_95ad2322fc7cb577_simple_seed::grounded_direct_v1
 * sample_id: codenet_95ad2322fc7cb577_simple_seed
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
int simple_seed_max_pair_sum(const int *restrict vec_a, int len_a,
                             const int *restrict vec_b, int len_b,
                             int y, int ans) {
    const int scale = 100 + y;
    for (int j = 0; j < len_a; ++j) {
        const int left = vec_a[j] * scale / 100;
        for (int k = 0; k < len_b; ++k) {
            const int candidate = left + vec_b[k] * scale / 100;
            ans = (candidate > ans) ? candidate : ans;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_max_pair_sum(const int *restrict vec_a, int len_a, const int *restrict vec_b, int len_b, int y, int ans)
{
    const int scale = 100 + y;

    if (len_a <= 0 || len_b <= 0) {
        return ans;
    }

    const int32_t vscale = (int32_t)scale;
    const size_t len_b_u = (size_t)len_b;
    const size_t vlmax = __riscv_vsetvl_e32m1(len_b_u);

    for (int j = 0; j < len_a; ++j) {
        const int left = vec_a[j] * scale / 100;

        size_t k = 0;
        vint32m1_t vbest = __riscv_vmv_v_x_i32m1((int32_t)ans, vlmax);
        while (k < len_b_u) {
            size_t vl = __riscv_vsetvl_e32m1(len_b_u - k);
            vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(vec_b + k), vl);
            vint32m1_t vprod = __riscv_vmul_vx_i32m1(vb, vscale, vl);
            vint32m1_t vscaled = __riscv_vdiv_vx_i32m1(vprod, 100, vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vscaled, (int32_t)left, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, vcand, vl);
            k += vl;
        }

        vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, __riscv_vmv_v_x_i32m1((int32_t)ans, vlmax), vlmax);
        int32_t best = __riscv_vmv_x_s_i32m1_i32(vred);
        ans = (best > ans) ? (int)best : ans;
    }

    return ans;
}
