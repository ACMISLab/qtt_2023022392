/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3965
 * Dataset record id: teacher::codenet_97f323016264b6a9_simple_seed::grounded_direct_v1
 * sample_id: codenet_97f323016264b6a9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void insertion_sort_float_trace(int N, float *restrict A, void (*show_sequence)(int, const float *))
{
    int i = 0;
    while (i < N) {
        float tmp = A[i];
        int j = i - 1;
        while (j >= 0 && A[j] > tmp) {
            A[j + 1] = A[j];
            --j;
        }
        A[j + 1] = tmp;
        if (show_sequence) {
            show_sequence(N, A);
        }
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void insertion_sort_float_trace(int N, float *restrict A, void (*show_sequence)(int, const float *))
{
    int i = 0;
    while (i < N) {
        float tmp = A[i];
        int j = i - 1;
        while (j >= 0 && A[j] > tmp) {
            --j;
        }
        int pos = j + 1;

        if (pos < i) {
            int k = i - 1;
            while (k >= pos) {
                size_t avl = (size_t)(k - pos + 1);
                size_t vl = __riscv_vsetvl_e32m4(avl);
                int start = k - (int)vl + 1;
                vfloat32m4_t v = __riscv_vle32_v_f32m4(A + start, vl);
                __riscv_vse32_v_f32m4(A + start + 1, v, vl);
                k -= (int)vl;
            }
            A[pos] = tmp;
        } else {
            A[i] = tmp;
        }

        if (show_sequence) {
            show_sequence(N, A);
        }
        ++i;
    }
}
