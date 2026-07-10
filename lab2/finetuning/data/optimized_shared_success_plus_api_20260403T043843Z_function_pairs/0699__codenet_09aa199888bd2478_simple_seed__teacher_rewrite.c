/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0699
 * Dataset record id: teacher::codenet_09aa199888bd2478_simple_seed::grounded_direct_v1
 * sample_id: codenet_09aa199888bd2478_simple_seed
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
int simple_seed(int m, int *restrict nums, int insmaxrank, int max) {
    for (int i = 0; i < m; ++i) {
        int insmax = 0;
        int index = 0;
        for (int j = 0; j < m; ++j) {
            if (insmax < nums[j]) {
                insmax = nums[j];
                index = j;
            }
        }
        nums[index] = 0;
        max += insmax * insmaxrank;
    }
    return max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int m, int *restrict nums, int insmaxrank, int max)
{
    if (m <= 0) return max;

    int32_t *ptr = (int32_t *)(void *)nums;
    size_t n = (size_t)m;

    size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);

    vint64m2_t vacc64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    size_t i = 0;
    while (i + vlmax <= n) {
        vint32m1_t v = __riscv_vle32_v_i32m1(ptr + i, vlmax);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vpos = __riscv_vmax_vx_i32m1(v, 0, vlmax);
        vacc64 = __riscv_vadd_vv_i64m2(vacc64, __riscv_vwadd_vx_i64m2(vpos, 0, vlmax), vlmax);

        __riscv_vse32_v_i32m1_m(mpos, ptr + i, vzero32, vlmax);
        i += vlmax;
    }

    size_t rem = n - i;
    if (rem) {
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vidx, rem, vlmax);
        vint32m1_t v = __riscv_vle32_v_i32m1_m(m, ptr + i, vlmax);
        v = __riscv_vmerge_vxm_i32m1(v, 0, __riscv_vmnot_m_b32(m, vlmax), vlmax);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vpos = __riscv_vmax_vx_i32m1(v, 0, vlmax);
        vacc64 = __riscv_vadd_vv_i64m2(vacc64, __riscv_vwadd_vx_i64m2(vpos, 0, vlmax), vlmax);

        __riscv_vse32_v_i32m1_m(mpos, ptr + i, vzero32, vlmax);
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc64, vzero64, vlmax);
    int64_t sum_pos = __riscv_vmv_x_s_i64m1_i64(vsum);

    nums[0] = 0;

    int64_t out = (int64_t)max + sum_pos * (int64_t)insmaxrank;
    return (int)out;
}
