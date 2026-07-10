/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2950
 * Dataset record id: teacher::codenet_6cdef2d25d610a69_simple_seed::grounded_direct_v1
 * sample_id: codenet_6cdef2d25d610a69_simple_seed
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
int rev(int k, char *ret) {
    int i;
    int pos = 0;
    for (i = 1000; i >= 1; i /= 10) {
        int m = (k / i) % 10;
        if (m != 0) {
            ret[pos] = (char)('0' + m);
            pos++;
        }
    }
    ret[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rev(int k, char *ret)
{
    int m0 = (k / 1000) % 10;
    int m1 = (k / 100) % 10;
    int m2 = (k / 10) % 10;
    int m3 = k % 10;

    uint8_t digits[4];
    digits[0] = (uint8_t)m0;
    digits[1] = (uint8_t)m1;
    digits[2] = (uint8_t)m2;
    digits[3] = (uint8_t)m3;

    size_t vl4 = __riscv_vsetvl_e8m1(4);
    vuint8m1_t vd = __riscv_vle8_v_u8m1(digits, vl4);
    vbool8_t m_nz = __riscv_vmsne_vx_u8m1_b8(vd, 0, vl4);
    vuint8m1_t vascii = __riscv_vadd_vx_u8m1(vd, (uint8_t)'0', vl4);
    vuint8m1_t vcomp = __riscv_vcompress_vm_u8m1(vascii, m_nz, vl4);
    int pos = (int)__riscv_vcpop_m_b8(m_nz, vl4);

    if (pos > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)pos);
        __riscv_vse8_v_u8m1((uint8_t *)ret, vcomp, vl);
    }

    ret[pos] = '\0';
    return pos;
}
