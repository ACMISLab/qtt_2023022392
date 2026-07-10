/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6662
 * Dataset record id: teacher::codenet_0d0425e3df58844a_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d0425e3df58844a_simple_seed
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
int sum_encoded_terms(const char *m, int n, const int *t) {
    int res = 0;
    int c = 1;
    for (int i = 0; i < n; ++i) {
        unsigned char ch = (unsigned char)m[i];
        if (ch >= '0' && ch <= '9') {
            c = (int)(ch - '0');
        } else {
            res += c * t[ch];
            c = 1;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_encoded_terms(const char *m, int n, const int *t)
{
    int res = 0;
    int c = 1;

    const int32_t *t32 = (const int32_t *)t;
    size_t nn = (n <= 0) ? 0u : (size_t)n;
    size_t i = 0;

    size_t vl = __riscv_vsetvl_e32m4((size_t)-1);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vl);

    while (i < nn) {
        unsigned char ch = (unsigned char)m[i];

        if (ch >= (unsigned char)'0' && ch <= (unsigned char)'9') {
            c = (int)(ch - (unsigned char)'0');
            ++i;
            continue;
        }

        if (c != 1) {
            res += c * (int)t32[ch];
            c = 1;
            ++i;
            continue;
        }

        size_t remaining = nn - i;
        if (remaining < vl) {
            for (; i < nn; ++i) {
                unsigned char ch2 = (unsigned char)m[i];
                if (ch2 >= (unsigned char)'0' && ch2 <= (unsigned char)'9') {
                    c = (int)(ch2 - (unsigned char)'0');
                } else {
                    res += c * (int)t32[ch2];
                    c = 1;
                }
            }
            break;
        }

        vuint8m1_t vch = __riscv_vle8_v_u8m1((const uint8_t *)m + i, vl);
        vuint8m1_t vdiff = __riscv_vsub_vx_u8m1(vch, (uint8_t)'0', vl);
        vbool8_t mdigit = __riscv_vmsltu_vx_u8m1_b8(vdiff, (uint8_t)10, vl);
        long first = __riscv_vfirst_m_b8(mdigit, vl);
        if (first >= 0) {
            size_t stop = i + (size_t)first;
            for (; i < stop; ++i) {
                unsigned char ch3 = (unsigned char)m[i];
                res += (int)t32[ch3];
            }
            continue;
        }

        vuint16m2_t vch16 = __riscv_vzext_vf2_u16m2(vch, vl);
        vuint32m4_t vch32 = __riscv_vzext_vf2_u32m4(vch16, vl);
        vuint32m4_t voff = __riscv_vsll_vx_u32m4(vch32, 2, vl);
        vint32m4_t vval = __riscv_vluxei32_v_i32m4(t32, voff, vl);
        vacc = __riscv_vadd_vv_i32m4(vacc, vval, vl);
        i += vl;
    }

    size_t vl1 = __riscv_vsetvl_e32m1(1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vl);
    res += __riscv_vmv_x_s_i32m1_i32(vsum);
    return res;
}
