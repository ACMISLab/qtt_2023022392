/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1483
 * Dataset record id: teacher::codenet_355a0e11428e8b90_simple_seed::grounded_direct_v1
 * sample_id: codenet_355a0e11428e8b90_simple_seed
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
int isint(char a) {
    const char *digits = "23456789";
    for (int i = 0; i < 8; ++i) {
        if (a == digits[i]) {
            return 1;
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isint(char a)
{
    static const uint8_t digits[8] = {'2', '3', '4', '5', '6', '7', '8', '9'};
    uint8_t ua = (uint8_t)a;

    size_t vl = __riscv_vsetvl_e8m1(8);
    vuint8m1_t vd = __riscv_vle8_v_u8m1(digits, vl);
    vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vd, ua, vl);
    return __riscv_vcpop_m_b8(m, vl) != 0;
}
