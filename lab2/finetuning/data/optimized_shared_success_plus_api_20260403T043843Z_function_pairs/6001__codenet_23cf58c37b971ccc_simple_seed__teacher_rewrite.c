/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6001
 * Dataset record id: teacher::codenet_23cf58c37b971ccc_simple_seed::whitelist_strict_v1
 * sample_id: codenet_23cf58c37b971ccc_simple_seed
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
int simple_seed(const char *str, int n) {
    int sum = 0;
    for (int i = 0; i < n; ++i) {
        int v;
        if (str[i] == 'c') {
            v = 100;
        } else if (str[i] == 'x') {
            v = 10;
        } else if (str[i] == 'i') {
            v = 1;
        } else {
            continue;
        }

        if (i == n - 1 || str[i + 1] == 'c' || str[i + 1] == 'x' || str[i + 1] == 'i') {
            sum += v;
        } else {
            sum += v * (str[i + 1] - '0');
            ++i;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const char *str, int n)
{
    int32_t sum = 0;
    if (n <= 0) {
        return 0;
    }

    int len = n - 1; /* positions with a valid lookahead */
    if (len > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)len);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        int i = 0;
        for (; i + (int)vl <= len; i += (int)vl) {
            vint8mf4_t vcur8 = __riscv_vle8_v_i8mf4((const int8_t *)(str + i), vl);
            vint8mf4_t vnxt8 = __riscv_vle8_v_i8mf4((const int8_t *)(str + i + 1), vl);

            vint32m1_t vcur = __riscv_vsext_vf4_i32m1(vcur8, vl);
            vint32m1_t vnxt = __riscv_vsext_vf4_i32m1(vnxt8, vl);

            vbool32_t m_c = __riscv_vmseq_vx_i32m1_b32(vcur, (int32_t)'c', vl);
            vbool32_t m_x = __riscv_vmseq_vx_i32m1_b32(vcur, (int32_t)'x', vl);
            vbool32_t m_i = __riscv_vmseq_vx_i32m1_b32(vcur, (int32_t)'i', vl);

            vint32m1_t vv = __riscv_vmv_v_x_i32m1(0, vl);
            vv = __riscv_vmerge_vxm_i32m1(vv, 100, m_c, vl);
            vv = __riscv_vmerge_vxm_i32m1(vv, 10, m_x, vl);
            vv = __riscv_vmerge_vxm_i32m1(vv, 1, m_i, vl);

            vbool32_t mn_c = __riscv_vmseq_vx_i32m1_b32(vnxt, (int32_t)'c', vl);
            vbool32_t mn_x = __riscv_vmseq_vx_i32m1_b32(vnxt, (int32_t)'x', vl);
            vbool32_t mn_i = __riscv_vmseq_vx_i32m1_b32(vnxt, (int32_t)'i', vl);
            vbool32_t m_next_sym = __riscv_vmor_mm_b32(__riscv_vmor_mm_b32(mn_c, mn_x, vl), mn_i, vl);

            vint32m1_t vmul = __riscv_vsub_vx_i32m1(vnxt, (int32_t)'0', vl);
            vmul = __riscv_vmerge_vxm_i32m1(vmul, 1, m_next_sym, vl);

            vint32m1_t vprod = __riscv_vmul_vv_i32m1(vv, vmul, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        int32_t sum_buf[1];
        __riscv_vse32_v_i32m1(sum_buf, vred, __riscv_vsetvl_e32m1(1));
        sum = sum_buf[0];

        for (; i < len; ++i) {
            char c = str[i];
            int v;
            if (c == 'c') {
                v = 100;
            } else if (c == 'x') {
                v = 10;
            } else if (c == 'i') {
                v = 1;
            } else {
                continue;
            }
            char c1 = str[i + 1];
            if (c1 == 'c' || c1 == 'x' || c1 == 'i') {
                sum += v;
            } else {
                sum += v * (int)(c1 - '0');
            }
        }
    }

    {
        char c = str[n - 1];
        if (c == 'c') {
            sum += 100;
        } else if (c == 'x') {
            sum += 10;
        } else if (c == 'i') {
            sum += 1;
        }
    }

    return (int)sum;
}
