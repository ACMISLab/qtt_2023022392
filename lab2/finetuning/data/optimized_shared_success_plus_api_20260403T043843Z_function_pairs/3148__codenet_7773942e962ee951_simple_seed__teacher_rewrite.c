/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3148
 * Dataset record id: teacher::codenet_7773942e962ee951_simple_seed::grounded_direct_v1
 * sample_id: codenet_7773942e962ee951_simple_seed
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
_Bool check(const int *restrict grid) {
    int has_one = 0;
    for (int i = 0; i < 21; ++i) {
        for (int j = 0; j < 21; ++j) {
            has_one |= (grid[j * 21 + i] == 1);
        }
    }
    return has_one == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool check(const int *restrict grid)
{
    const int n = 21 * 21;
    int i = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vbool32_t any = __riscv_vmclr_m_b32(vlmax);

    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(grid + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
        any = __riscv_vmor_mm_b32(any, m, vl);
        i += (int)vl;
    }

    size_t cnt = __riscv_vcpop_m_b32(any, vlmax);
    return cnt == 0;
}
