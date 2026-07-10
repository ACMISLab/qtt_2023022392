/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6886
 * Dataset record id: teacher::codenet_7597ba9d34e9f2a0_simple_seed::grounded_direct_v1
 * sample_id: codenet_7597ba9d34e9f2a0_simple_seed
 * split: val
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
int decode(const char a[256]) {
    int i;
    int num = 0;
    int mul = 1;
    const char *symbols = "mcxi";
    for (i = 0; a[i] != '\0'; ++i) {
        char ch = a[i];
        if (ch >= '0' && ch <= '9') {
            mul = ch - '0';
        } else {
            int k;
            for (k = 0; k < 4 && symbols[k] != ch; ++k) {
            }
            if (k < 4) {
                int t;
                int unit = 1;
                for (t = k; t < 3; ++t) {
                    unit *= 10;
                }
                num += mul * unit;
                mul = 1;
            }
        }
    }
    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode(const char a[256])
{
    int32_t contrib[256];
    int n = 0;
    int mul = 1;

    for (int i = 0; i < 256 && a[i] != '\0'; ++i) {
        char ch = a[i];
        int32_t c = 0;

        if (ch >= '0' && ch <= '9') {
            mul = (int)(ch - '0');
        } else {
            int unit = 0;
            if (ch == 'm') unit = 1000;
            else if (ch == 'c') unit = 100;
            else if (ch == 'x') unit = 10;
            else if (ch == 'i') unit = 1;

            if (unit != 0) {
                c = (int32_t)(mul * unit);
                mul = 1;
            }
        }

        contrib[i] = c;
        n = i + 1;
    }

    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    for (int i = 0; i < n; i += (int)vlmax) {
        int remaining = n - i;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
        vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(contrib + i), vlmax);
        vbool32_t m_inactive = __riscv_vmnot_m_b32(m_active, vlmax);
        v = __riscv_vmerge_vxm_i32m1(v, 0, m_inactive, vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
    }

    size_t vl1 = __riscv_vsetvl_e32m1(1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl1);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vacc, vlmax);

    int32_t num = 0;
    __riscv_vse32_v_i32m1(&num, red, vl1);

    return (int)num;
}
