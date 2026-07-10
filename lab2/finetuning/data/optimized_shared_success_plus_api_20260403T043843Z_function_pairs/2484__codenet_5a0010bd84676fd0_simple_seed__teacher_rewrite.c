/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2484
 * Dataset record id: teacher::codenet_5a0010bd84676fd0_simple_seed::grounded_direct_v1
 * sample_id: codenet_5a0010bd84676fd0_simple_seed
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
int toInt(char a) {
    const char *b = "23456789";
    for (int i = 0; i < 8; ++i) {
        if (a == b[i]) {
            return 2 + i;
        }
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toInt(char a)
{
    size_t vl = __riscv_vsetvl_e8m1(8);
    vuint8m1_t vdigits =
        __riscv_vle8_v_u8m1((const uint8_t *)"23456789", vl);
    vbool8_t m =
        __riscv_vmseq_vx_u8m1_b8(vdigits, (uint8_t)(unsigned char)a, vl);

    long idx = __riscv_vfirst_m_b8(m, vl);
    return (idx >= 0) ? (int)(2 + idx) : -1;
}
