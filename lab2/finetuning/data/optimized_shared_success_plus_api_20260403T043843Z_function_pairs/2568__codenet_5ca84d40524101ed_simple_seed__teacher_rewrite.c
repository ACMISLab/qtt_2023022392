/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2568
 * Dataset record id: teacher::codenet_5ca84d40524101ed_simple_seed::grounded_direct_v1
 * sample_id: codenet_5ca84d40524101ed_simple_seed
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
void sortASC(const int *restrict a, int *restrict b, int n) {
    int i, j, min_i, tmp;
    for (i = 0; i < n; ++i) {
        b[i] = a[i];
    }
    for (i = 0; i < n - 1; ++i) {
        min_i = i;
        for (j = i + 1; j < n; ++j) {
            min_i = (b[j] < b[min_i]) ? j : min_i;
        }
        tmp = b[i];
        b[i] = b[min_i];
        b[min_i] = tmp;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sortASC(const int *restrict a, int *restrict b, int n)
{
    int i;

    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)a + i, vl);
        __riscv_vse32_v_i32m1((int32_t *)b + i, va, vl);
        i += (int)vl;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    for (i = 0; i < n - 1; ++i) {
        vint32m1_t vmin = __riscv_vmv_v_x_i32m1(2147483647, vlmax);

        int j = i;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)b + j, vl);
            vmin = __riscv_vmin_vv_i32m1_tu(vmin, vmin, vb, vl);
            j += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(2147483647, vlmax);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
        int32_t minv = __riscv_vmv_x_s_i32m1_i32(vred);

        int min_i = i;
        j = i;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)b + j, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vb, minv, vl);
            long idx = __riscv_vfirst_m_b32(m, vl);
            if (idx >= 0) {
                min_i = j + (int)idx;
                break;
            }
            j += (int)vl;
        }

        int tmp = b[i];
        b[i] = b[min_i];
        b[min_i] = tmp;
    }
}
