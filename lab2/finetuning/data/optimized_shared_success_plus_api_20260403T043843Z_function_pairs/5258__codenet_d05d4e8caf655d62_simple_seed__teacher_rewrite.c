/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5258
 * Dataset record id: teacher::codenet_d05d4e8caf655d62_simple_seed::grounded_direct_v1
 * sample_id: codenet_d05d4e8caf655d62_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int build_senc(int R, int C, const int sen[R + 1][C + 1], const int flg[R + 1], int senc[R + 1][C + 1]) {
    int ret = 0;
    for (int i = 1; i <= R; i++) {
        for (int j = 1; j <= C; j++) {
            int v = sen[i][j];
            if (flg[i] == 1) {
                if (v == 1) {
                    v = 0;
                } else if (v == 0) {
                    v = 1;
                }
            }
            senc[i][j] = v;
            ret += v;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_senc(int R, int C, const int sen[R + 1][C + 1], const int flg[R + 1], int senc[R + 1][C + 1])
{
    int ret = 0;
    size_t vl_acc = __riscv_vsetvl_e32m1((size_t)-1);

    for (int i = 1; i <= R; i++) {
        const int flag = flg[i];
        const int32_t *src = (const int32_t *)(sen[i] + 1);
        int32_t *dst = (int32_t *)(senc[i] + 1);

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);
        size_t remaining = (C > 0) ? (size_t)C : 0u;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(src, vl);
            if (flag == 1) {
                vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
                vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
                vbool32_t m01 = __riscv_vmor_mm_b32(m0, m1, vl);
                vint32m1_t vtog = __riscv_vrsub_vx_i32m1(v, 1, vl);
                v = __riscv_vmerge_vvm_i32m1(v, vtog, m01, vl);
            }

            __riscv_vse32_v_i32m1(dst, v, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

            src += vl;
            dst += vl;
            remaining -= vl;
        }

        __riscv_vsetvl_e32m1(vl_acc);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl_acc);
        int32_t row_sum = 0;
        __riscv_vse32_v_i32m1(&row_sum, red, 1);
        ret += (int)row_sum;
    }

    return ret;
}
