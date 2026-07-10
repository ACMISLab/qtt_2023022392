/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4137
 * Dataset record id: teacher::codenet_9ec4fb35d9f205ab_simple_seed::grounded_direct_v1
 * sample_id: codenet_9ec4fb35d9f205ab_simple_seed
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
int skip_zero_prefix(const char *restrict input) {
    int i = 0;
    while (input[i] == '0') {
        ++i;
    }
    return i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int skip_zero_prefix(const char *restrict input)
{
    const uint8_t *p = (const uint8_t *)(const void *)input;
    size_t i = 0;

    for (;;) {
        uintptr_t addr = (uintptr_t)(const void *)(p + i);
        size_t bytes_avl = (size_t)4096 - (size_t)(addr & (uintptr_t)4095);

        while (bytes_avl) {
            size_t vl = __riscv_vsetvl_e8m1(bytes_avl);
            vuint8m1_t v = __riscv_vle8_v_u8m1(p + i, vl);
            vbool8_t m = __riscv_vmsne_vx_u8m1_b8(v, (uint8_t)'0', vl);
            long first = __riscv_vfirst_m_b8(m, vl);
            if (first >= 0) {
                return (int)(i + (size_t)first);
            }
            i += vl;
            bytes_avl -= vl;
        }
    }
}
