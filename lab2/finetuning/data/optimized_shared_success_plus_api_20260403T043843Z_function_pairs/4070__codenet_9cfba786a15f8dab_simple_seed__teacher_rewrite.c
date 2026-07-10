/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4070
 * Dataset record id: teacher::codenet_9cfba786a15f8dab_simple_seed::grounded_direct_v1
 * sample_id: codenet_9cfba786a15f8dab_simple_seed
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
void update_memo_flags(const int *nums, int len, int *memo) {
    for (int i = 0; i < len; ++i) {
        int n = nums[i];
        int old = memo[n];
        int value = ((n & 1) == 0) ? 2 : 1;
        memo[n] = (old == 0) ? value : old;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_memo_flags(const int *nums, int len, int *memo)
{
    if (len <= 0) return;

    const uint32_t *nums_u = (const uint32_t *)nums;
    uint32_t *memo_u = (uint32_t *)memo;

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));

        vuint32m1_t vn = __riscv_vle32_v_u32m1(nums_u + i, vl);
        vuint32m1_t vindex = __riscv_vsll_vx_u32m1(vn, 2, vl);

        vuint32m1_t vold = __riscv_vluxei32_v_u32m1((const uint32_t *)memo_u, vindex, vl);
        vbool32_t m_zero = __riscv_vmseq_vx_u32m1_b32(vold, 0, vl);

        vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vn, 1, vl);
        vuint32m1_t vtwo = __riscv_vmv_v_x_u32m1(2, vl);
        vuint32m1_t vval = __riscv_vsub_vv_u32m1(vtwo, vlsb, vl);

        __riscv_vsuxei32_v_u32m1_m(m_zero, memo_u, vindex, vval, vl);

        i += (int)vl;
    }
}
