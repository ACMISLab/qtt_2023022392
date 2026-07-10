/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2549
 * Dataset record id: teacher::codenet_5bf0cbf100a399b8_simple_seed::grounded_direct_v1
 * sample_id: codenet_5bf0cbf100a399b8_simple_seed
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
int find_target_step(const char *map1, const int *step, int size, char target) {
    for (int i = 0; i < size; ++i) {
        if (step[i] >= 0 && map1[i] == target) {
            return step[i];
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_target_step(const char *map1, const int *step, int size, char target)
{
    int i = 0;
    while (i < size) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(size - i));

        vint32m4_t vs = __riscv_vle32_v_i32m4((const int32_t *)step + i, vl);
        vbool8_t m_step = __riscv_vmsge_vx_i32m4_b8(vs, 0, vl);

        vuint8m1_t vm = __riscv_vle8_v_u8m1((const uint8_t *)map1 + i, vl);
        vbool8_t m_char = __riscv_vmseq_vx_u8m1_b8(vm, (uint8_t)target, vl);

        vbool8_t m = __riscv_vmand_mm_b8(m_step, m_char, vl);
        long first = __riscv_vfirst_m_b8(m, vl);
        if (first >= 0) {
            return step[i + (int)first];
        }

        i += (int)vl;
    }
    return 0;
}
