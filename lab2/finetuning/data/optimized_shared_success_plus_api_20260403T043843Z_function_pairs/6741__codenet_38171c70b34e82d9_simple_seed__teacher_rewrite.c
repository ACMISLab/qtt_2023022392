/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6741
 * Dataset record id: teacher::codenet_38171c70b34e82d9_simple_seed::grounded_direct_v1
 * sample_id: codenet_38171c70b34e82d9_simple_seed
 * split: val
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
void update(unsigned int rt_num, unsigned int s, int *restrict ans) {
    for (unsigned int i = rt_num; i < s; ++i) {
        int candidate = ans[i - rt_num] + 1;
        ans[i] = (ans[i] < candidate) ? ans[i] : candidate;
    }
    if (rt_num % 2u == 0u) {
        return;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update(unsigned int rt_num, unsigned int s, int *restrict ans)
{
    #include <stddef.h>
    #include <stdint.h>
    #include <riscv_vector.h>

    if (rt_num == 0u || rt_num >= s) {
        return;
    }

    for (unsigned int i = rt_num; i < s; ) {
        size_t max_vl = (size_t)(s - i);
        if (max_vl > (size_t)rt_num) max_vl = (size_t)rt_num;
        size_t vl = __riscv_vsetvl_e32m1(max_vl);

        vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(ans + (i - rt_num)), vl);
        vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(ans + i), vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
        vint32m1_t vout = __riscv_vmin_vv_i32m1(vcur, vcand, vl);
        __riscv_vse32_v_i32m1((int32_t *)(ans + i), vout, vl);

        i += (unsigned int)vl;
    }
}
