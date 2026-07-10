/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7067
 * Dataset record id: teacher::codenet_c02f5bab3375687d_simple_seed::grounded_direct_v1
 * sample_id: codenet_c02f5bab3375687d_simple_seed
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
int check(const char *restrict str, const char *restrict str2, int n) {
    int flag = 1;
    for (int i = 0; i < n; ++i) {
        flag &= (str[i] == str2[i]);
    }
    return flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check(const char *restrict str, const char *restrict str2, int n)
{
    if (n <= 0) {
        return 1;
    }

    const unsigned char *a = (const unsigned char *)str;
    const unsigned char *b = (const unsigned char *)str2;
    size_t len = (size_t)n;

    size_t vlmax = __riscv_vsetvlmax_e8m1();
    vuint8m1_t diff_acc = __riscv_vmv_v_x_u8m1(0, vlmax);

    size_t i = 0;
    for (; i + vlmax <= len; i += vlmax) {
        vuint8m1_t va = __riscv_vle8_v_u8m1(a + i, vlmax);
        vuint8m1_t vb = __riscv_vle8_v_u8m1(b + i, vlmax);
        vuint8m1_t vdiff = __riscv_vxor_vv_u8m1(va, vb, vlmax);
        diff_acc = __riscv_vor_vv_u8m1(diff_acc, vdiff, vlmax);
    }

    for (; i < len; ++i) {
        if (a[i] != b[i]) {
            return 0;
        }
    }

    vbool8_t nz = __riscv_vmsne_vx_u8m1_b8(diff_acc, 0, vlmax);
    return __riscv_vcpop_m_b8(nz, vlmax) == 0;
}
