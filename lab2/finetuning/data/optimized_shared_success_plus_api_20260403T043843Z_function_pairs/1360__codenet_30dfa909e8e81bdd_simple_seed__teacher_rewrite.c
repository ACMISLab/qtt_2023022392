/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1360
 * Dataset record id: teacher::codenet_30dfa909e8e81bdd_simple_seed::grounded_direct_v1
 * sample_id: codenet_30dfa909e8e81bdd_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int simple_seed_update(const int *m, int len, const char *b, const char *c, int *n) {
    int x = 0;
    for (int i = 0; i < len; ++i) {
        int w = (i == 0) ? 1000 : (i == 1) ? 100 : (i == 2) ? 10 : 1;
        x += m[i] * w;
        if (b[i] >= '0' && b[i] <= '9' && b[i + 1] == c[i]) {
            n[i] = b[i] - '0';
        } else if (b[i] == c[i] && n[i] == 0) {
            n[i] = 1;
        }
    }
    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_update(const int *m, int len, const char *b, const char *c, int *n)
{
    if (len <= 0) return 0;

    int x = 0;
    int i = 0;

    for (; i < len && i < 3; ++i) {
        int w = (i == 0) ? 1000 : (i == 1) ? 100 : 10;
        x += m[i] * w;

        char bi = b[i];
        if (bi >= '0' && bi <= '9' && b[i + 1] == c[i]) {
            n[i] = (int)(bi - '0');
        } else if (bi == c[i] && n[i] == 0) {
            n[i] = 1;
        }
    }

    if (i < len) {
        size_t vlmax = __riscv_vsetvl_e32m4((size_t)(len - i));
        vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

        while (i < len) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(len - i));

            vint32m4_t vmv = __riscv_vle32_v_i32m4((const int32_t *)(m + i), vl);
            vacc = __riscv_vadd_vv_i32m4(vacc, vmv, vl);

            vint8m1_t vb0 = __riscv_vle8_v_i8m1((const int8_t *)(b + i), vl);
            vint8m1_t vb1 = __riscv_vle8_v_i8m1((const int8_t *)(b + i + 1), vl);
            vint8m1_t vc0 = __riscv_vle8_v_i8m1((const int8_t *)(c + i), vl);

            vbool8_t m_ge0 = __riscv_vmsge_vx_i8m1_b8(vb0, (int8_t)'0', vl);
            vbool8_t m_le9 = __riscv_vmsle_vx_i8m1_b8(vb0, (int8_t)'9', vl);
            vbool8_t m_digit = __riscv_vmand_mm_b8(m_ge0, m_le9, vl);

            vbool8_t m_eq_next = __riscv_vmseq_vv_i8m1_b8(vb1, vc0, vl);
            vbool8_t m_cond1 = __riscv_vmand_mm_b8(m_digit, m_eq_next, vl);

            vbool8_t m_eq_bc = __riscv_vmseq_vv_i8m1_b8(vb0, vc0, vl);

            vint32m4_t vn = __riscv_vle32_v_i32m4((const int32_t *)(n + i), vl);
            vbool8_t m_n0 = __riscv_vmseq_vx_i32m4_b8(vn, 0, vl);

            vbool8_t m_cond2 = __riscv_vmand_mm_b8(m_eq_bc, m_n0, vl);
            vbool8_t m_not_cond1 = __riscv_vmnot_m_b8(m_cond1, vl);
            m_cond2 = __riscv_vmand_mm_b8(m_cond2, m_not_cond1, vl);

            vint32m4_t vone = __riscv_vmv_v_x_i32m4(1, vl);
            __riscv_vse32_v_i32m4_m(m_cond2, (int32_t *)(n + i), vone, vl);

            vint32m4_t vdig = __riscv_vsub_vx_i32m4(__riscv_vsext_vf4_i32m4(vb0, vl), (int32_t)'0', vl);
            __riscv_vse32_v_i32m4_m(m_cond1, (int32_t *)(n + i), vdig, vl);

            i += (int)vl;
        }

        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vacc, z, vlmax);
        int32_t sum_tail = 0;
        __riscv_vse32_v_i32m1(&sum_tail, red, 1);
        x += (int)sum_tail;
    }

    return x;
}
