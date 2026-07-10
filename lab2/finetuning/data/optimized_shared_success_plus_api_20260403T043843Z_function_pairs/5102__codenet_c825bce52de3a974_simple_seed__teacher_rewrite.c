/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5102
 * Dataset record id: teacher::codenet_c825bce52de3a974_simple_seed::grounded_direct_v1
 * sample_id: codenet_c825bce52de3a974_simple_seed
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
int sorted_digits_diff(int *restrict v1, int *restrict v2, int L) {
    for (int i = 0; i + 1 < L; ++i) {
        int max_i = i;
        int min_i = i;
        for (int j = i + 1; j < L; ++j) {
            max_i = (v1[j] > v1[max_i]) ? j : max_i;
            min_i = (v2[j] < v2[min_i]) ? j : min_i;
        }
        int t1 = v1[i];
        v1[i] = v1[max_i];
        v1[max_i] = t1;

        int t2 = v2[i];
        v2[i] = v2[min_i];
        v2[min_i] = t2;
    }

    int x1 = 0;
    int x2 = 0;
    for (int i = 0; i < L; ++i) {
        x1 = x1 * 10 + v1[i];
        x2 = x2 * 10 + v2[i];
    }
    return x1 - x2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sorted_digits_diff(int *restrict v1, int *restrict v2, int L)
{
    for (int i = 0; i + 1 < L; ++i) {
        int max_i = i, min_i = i;
        int best_max = v1[i];
        int best_min = v2[i];

        int j = i + 1;
        while (j < L) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(L - j));
            vint32m1_t vv1 = __riscv_vle32_v_i32m1((const int32_t *)(v1 + j), vl);
            vint32m1_t vv2 = __riscv_vle32_v_i32m1((const int32_t *)(v2 + j), vl);

            vint32m1_t init_max = __riscv_vmv_v_x_i32m1((int32_t)best_max, vl);
            vint32m1_t red_max = __riscv_vredmax_vs_i32m1_i32m1(vv1, init_max, vl);
            int chunk_max = __riscv_vmv_x_s_i32m1_i32(red_max);
            if (chunk_max > best_max) {
                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vv1, (int32_t)chunk_max, vl);
                long pos = __riscv_vfirst_m_b32(meq, vl);
                best_max = chunk_max;
                max_i = j + (int)pos;
            }

            vint32m1_t init_min = __riscv_vmv_v_x_i32m1((int32_t)best_min, vl);
            vint32m1_t red_min = __riscv_vredmin_vs_i32m1_i32m1(vv2, init_min, vl);
            int chunk_min = __riscv_vmv_x_s_i32m1_i32(red_min);
            if (chunk_min < best_min) {
                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vv2, (int32_t)chunk_min, vl);
                long pos = __riscv_vfirst_m_b32(meq, vl);
                best_min = chunk_min;
                min_i = j + (int)pos;
            }

            j += (int)vl;
        }

        int t1 = v1[i];
        v1[i] = v1[max_i];
        v1[max_i] = t1;

        int t2 = v2[i];
        v2[i] = v2[min_i];
        v2[min_i] = t2;
    }

    int x1 = 0;
    int x2 = 0;
    for (int i = 0; i < L; ++i) {
        x1 = x1 * 10 + v1[i];
        x2 = x2 * 10 + v2[i];
    }

    return x1 - x2;
}
