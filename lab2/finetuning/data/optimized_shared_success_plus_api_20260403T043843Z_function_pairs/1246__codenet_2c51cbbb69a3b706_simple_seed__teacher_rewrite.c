/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1246
 * Dataset record id: teacher::codenet_2c51cbbb69a3b706_simple_seed::grounded_direct_v1
 * sample_id: codenet_2c51cbbb69a3b706_simple_seed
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
void simple_seed_subtract(char *restrict str, const char *restrict str2, char *restrict ansstr, int n) {
    for (int i = n - 1; i >= 0; --i) {
        int borrow = (str[i] < str2[i]);
        if (borrow && i > 0) {
            --str[i - 1];
        }
        ansstr[i] = (char)(str[i] - str2[i] + borrow * 10 + '0');
    }
    ansstr[n] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_subtract(char *restrict str, const char *restrict str2, char *restrict ansstr, int n)
{
    if (n <= 0) {
        if (n == 0) ansstr[0] = '\0';
        return;
    }

    size_t vlmax = __riscv_vsetvlmax_e8m1();
    int i = n;
    while (i > 0) {
        size_t vl = (size_t)i;
        if (vl > vlmax) {
            vl = vlmax;
        } else {
            vl = __riscv_vsetvl_e8m1(vl);
        }
        int start = i - (int)vl;

        const uint8_t *p1 = (const uint8_t *)(str + start);
        const uint8_t *p2 = (const uint8_t *)(str2 + start);
        vuint8m1_t va = __riscv_vle8_v_u8m1(p1, vl);
        vuint8m1_t vb = __riscv_vle8_v_u8m1(p2, vl);

        vbool8_t mborrow = __riscv_vmsltu_vv_u8m1_b8(va, vb, vl);
        size_t borrow_cnt = (size_t)__riscv_vcpop_m_b8(mborrow, vl);

        if (borrow_cnt == 0) {
            vuint8m1_t vd = __riscv_vsub_vv_u8m1(va, vb, vl);
            vuint8m1_t vr = __riscv_vadd_vx_u8m1(vd, (uint8_t)'0', vl);
            __riscv_vse8_v_u8m1((uint8_t *)(ansstr + start), vr, vl);
        } else {
            for (int k = i - 1; k >= start; --k) {
                unsigned char a = (unsigned char)str[k];
                unsigned char b = (unsigned char)str2[k];
                int borrow = (a < b);
                if (borrow && k > 0) {
                    --str[k - 1];
                }
                ansstr[k] = (char)(str[k] - str2[k] + borrow * 10 + '0');
            }
        }

        i = start;
    }

    ansstr[n] = '\0';
}
