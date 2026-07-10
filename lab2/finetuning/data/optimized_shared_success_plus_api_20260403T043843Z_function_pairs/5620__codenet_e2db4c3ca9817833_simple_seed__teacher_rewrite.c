/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5620
 * Dataset record id: teacher::codenet_e2db4c3ca9817833_simple_seed::grounded_direct_v1
 * sample_id: codenet_e2db4c3ca9817833_simple_seed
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
int isunderconstruction(int x, int y, const int *undrcnst, int count) {
    int key = x * 100 + y;
    for (int i = count - 1; i >= 0; --i) {
        if (*(undrcnst + i) == key) {
            return 1;
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isunderconstruction(int x, int y, const int *undrcnst, int count)
{
    int key = x * 100 + y;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vbool32_t any_hit = __riscv_vmclr_m_b32(vlmax);

    int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(undrcnst + i), vl);
        vbool32_t m_hit = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)key, vl);
        any_hit = __riscv_vmor_mm_b32(any_hit, m_hit, vl);
        i += (int)vl;
    }

    return __riscv_vcpop_m_b32(any_hit, vlmax) != 0;
}
