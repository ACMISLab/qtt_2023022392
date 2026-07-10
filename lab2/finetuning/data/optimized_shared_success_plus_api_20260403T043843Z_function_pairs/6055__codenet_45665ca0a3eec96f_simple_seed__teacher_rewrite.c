/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6055
 * Dataset record id: teacher::codenet_45665ca0a3eec96f_simple_seed::whitelist_strict_v1
 * sample_id: codenet_45665ca0a3eec96f_simple_seed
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
void update_ans_odd(int *restrict ans_odd, unsigned int rt_num, unsigned int s) {
    if ((rt_num & 1u) == 0u) {
        return;
    }

    for (unsigned int i = rt_num; i < s; ++i) {
        int candidate = ans_odd[i - rt_num] + 1;
        ans_odd[i] = (ans_odd[i] < candidate) ? ans_odd[i] : candidate;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_ans_odd(int *restrict ans_odd, unsigned int rt_num, unsigned int s)
{
    if ((rt_num & 1u) == 0u) {
        return;
    }

    for (unsigned int i = rt_num; i < s; ) {
        size_t remaining = (size_t)(s - i);
        size_t avl = remaining;
        if (avl > (size_t)rt_num) {
            avl = (size_t)rt_num;
        }

        size_t vl = __riscv_vsetvl_e32m1(avl);

        const int32_t *src = (const int32_t *)(ans_odd + (i - rt_num));
        int32_t *dst = (int32_t *)(ans_odd + i);

        vint32m1_t vprev = __riscv_vle32_v_i32m1(src, vl);
        vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)dst, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
        vint32m1_t vout = __riscv_vmin_vv_i32m1(vcur, vcand, vl);
        __riscv_vse32_v_i32m1(dst, vout, vl);

        i += (unsigned int)vl;
    }
}
