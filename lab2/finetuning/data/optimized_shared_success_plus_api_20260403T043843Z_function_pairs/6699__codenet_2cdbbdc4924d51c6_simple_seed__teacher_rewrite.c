/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6699
 * Dataset record id: teacher::codenet_2cdbbdc4924d51c6_simple_seed::grounded_direct_v1
 * sample_id: codenet_2cdbbdc4924d51c6_simple_seed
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
int find_offset(char w) {
    const char *digits = "0123456789:";
    for (int i = 2; i <= 10; ++i) {
        if (w == digits[i]) {
            return i;
        }
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_offset(char w)
{
    const uint8_t *digits = (const uint8_t *)"0123456789:";

    size_t vl = __riscv_vsetvl_e8m1(9);
    vuint8m1_t vd = __riscv_vle8_v_u8m1(digits + 2, vl);
    vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vd, (uint8_t)w, vl);

    long idx = __riscv_vfirst_m_b8(m, vl);
    if (idx >= 0) {
        return (int)idx + 2;
    }
    return 1;
}
