/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0672
 * Dataset record id: teacher::codenet_06fe5515a508fa0f_simple_seed::grounded_direct_v1
 * sample_id: codenet_06fe5515a508fa0f_simple_seed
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
int simple_seed(int *restrict d, int l) {
    for (int i = 0; i < l - 1; ++i) {
        for (int j = i + 1; j < l; ++j) {
            int ai = d[i];
            int aj = d[j];
            if (aj < ai) {
                d[i] = aj;
                d[j] = ai;
            }
        }
    }

    int min = 0, max = 0;
    for (int i = 0, b = 1; i < l; ++i, b *= 10) {
        min += b * d[l - i - 1];
        max += b * d[i];
    }
    return max - min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict d, int l)
{
    for (int i = 0; i < l - 1; ++i) {
        size_t len = (size_t)(l - i);
        size_t vlmax = __riscv_vsetvl_e32m1(len);

        vint32m1_t vmin_acc = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vlmax);
        for (int j = i + (int)vlmax; j < l; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(l - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(d + j), vl);
            vmin_acc = __riscv_vmin_vv_i32m1(vmin_acc, v, vl);
            j += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, vinit, vlmax);
        int minv = __riscv_vmv_x_s_i32m1_i32(vred);

        int minidx = i;
        for (int j = i; j < l; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(l - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(d + j), vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, minv, vl);
            long lane = __riscv_vfirst_m_b32(m, vl);
            if (lane >= 0) {
                minidx = j + (int)lane;
                break;
            }
            j += (int)vl;
        }

        if (minidx != i) {
            int tmp = d[i];
            d[i] = minv;
            d[minidx] = tmp;
        }
    }

    int min = 0, max = 0;
    for (int i = 0, b = 1; i < l; ++i, b *= 10) {
        min += b * d[l - i - 1];
        max += b * d[i];
    }
    return max - min;
}
