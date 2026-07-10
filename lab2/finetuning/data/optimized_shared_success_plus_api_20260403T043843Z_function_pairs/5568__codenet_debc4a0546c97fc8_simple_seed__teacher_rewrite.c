/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5568
 * Dataset record id: teacher::codenet_debc4a0546c97fc8_simple_seed::grounded_direct_v1
 * sample_id: codenet_debc4a0546c97fc8_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int find_min_balanced_pair_sum(const int *s, int n, int m, int suma, int sumb) {
    int limit = n < m ? n : m;
    int target2 = sumb - suma;
    int best = 2147483647;
    for (int i = 0; i < limit; ++i) {
        int left = s[i];
        int right = s[n + i];
        int diff2 = (right - left) * 2;
        int pair_sum = left + right;
        if (diff2 == target2 && pair_sum < best) {
            best = pair_sum;
        }
    }
    return best == 2147483647 ? -1 : best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_min_balanced_pair_sum(const int *s, int n, int m, int suma, int sumb)
{
    int limit = n < m ? n : m;
    int target2 = sumb - suma;
    if (limit <= 0) return -1;

    const int32_t *leftp = (const int32_t *)s;
    const int32_t *rightp = (const int32_t *)s + (ptrdiff_t)n;

    const int32_t i32_max = 2147483647;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)limit);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(i32_max, vlmax);

    int i = 0;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));

        vint32m1_t vleft = __riscv_vle32_v_i32m1(leftp + i, vl);
        vint32m1_t vright = __riscv_vle32_v_i32m1(rightp + i, vl);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vright, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vright, vleft, vl);
        vint32m1_t vdiff2 = __riscv_vmul_vx_i32m1(vdiff, 2, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vdiff2, (int32_t)target2, vl);

        vint32m1_t vmax = __riscv_vmv_v_x_i32m1(i32_max, vl);
        vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vmax, vsum, m, vl);
        vbest = __riscv_vmin_vv_i32m1(vbest, vcand, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    int32_t best_buf[vlmax];
    __riscv_vse32_v_i32m1(best_buf, vbest, vlmax);
    int best = i32_max;
    for (size_t k = 0; k < vlmax; ++k) {
        int v = (int)best_buf[k];
        best = v < best ? v : best;
    }
    return best == i32_max ? -1 : best;
}
