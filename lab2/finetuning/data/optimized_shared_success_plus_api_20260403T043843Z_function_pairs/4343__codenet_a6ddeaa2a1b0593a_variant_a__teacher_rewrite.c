/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4343
 * Dataset record id: teacher::codenet_a6ddeaa2a1b0593a_variant_a::grounded_direct_v1
 * sample_id: codenet_a6ddeaa2a1b0593a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int accumulate_strided_match_score(const int *a, const int *b, int n, int stride, int near_window)
{
    int score = 0;
    if (n <= 0) return 0;
    if (stride < 1) stride = 1;
    if (near_window < 0) near_window = -near_window;

    for (int i = 0; i < n; i += stride) {
        int ai = *(a + i);
        int nearest = n + 1;

        for (int j = 0; j < n; ++j) {
            if (ai == *(b + j) && i != j) {
                int d = i - j;
                if (d < 0) d = -d;
                if (d < nearest) nearest = d;
            }
        }

        if (nearest <= near_window) {
            score += near_window - nearest + 2;
        } else if (nearest <= n) {
            score += 1;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_match_score(const int *a, const int *b, int n, int stride, int near_window)
{
    int score = 0;
    if (n <= 0) return 0;
    if (stride < 1) stride = 1;
    if (near_window < 0) near_window = -near_window;

    const uint32_t large = (uint32_t)(n + 1);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vlarge = __riscv_vmv_v_x_u32m1(large, vlmax);

    for (int i = 0; i < n; i += stride) {
        int ai = a[i];
        vuint32m1_t vmin = vlarge;

        for (int j = 0; j < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

            vint32m1_t vb = __riscv_vle32_v_i32m1(b + j, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vb, ai, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);

            vbool32_t mgt = __riscv_vmsgtu_vx_u32m1_b32(idx, (uint32_t)i, vl);
            vuint32m1_t dgt = __riscv_vsub_vx_u32m1(idx, (uint32_t)i, vl);
            vuint32m1_t dle = __riscv_vrsub_vx_u32m1(idx, (uint32_t)i, vl);
            vuint32m1_t dist = __riscv_vmerge_vvm_u32m1(dle, dgt, mgt, vl);

            dist = __riscv_vmerge_vvm_u32m1(vlarge, dist, meq, vl);

            vbool32_t msame = __riscv_vmseq_vx_u32m1_b32(idx, (uint32_t)i, vl);
            dist = __riscv_vmerge_vvm_u32m1(dist, vlarge, msame, vl);

            vmin = __riscv_vminu_vv_u32m1(vmin, dist, vl);
            j += (int)vl;
        }

        vuint32m1_t vmin_red = __riscv_vredminu_vs_u32m1_u32m1(vmin, vlarge, vlmax);
        int nearest = (int)__riscv_vmv_x_s_u32m1_u32(vmin_red);

        if (nearest <= near_window) {
            score += near_window - nearest + 2;
        } else if (nearest <= n) {
            score += 1;
        }
    }

    return score;
}
