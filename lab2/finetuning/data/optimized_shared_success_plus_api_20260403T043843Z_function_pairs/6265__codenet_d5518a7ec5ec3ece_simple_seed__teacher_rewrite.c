/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6265
 * Dataset record id: teacher::codenet_d5518a7ec5ec3ece_simple_seed::whitelist_strict_v1
 * sample_id: codenet_d5518a7ec5ec3ece_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(float *restrict A, int n, int g, int *restrict cnt)
{
    double pow(double, double);
    double ceil(double);

    if (!A || !cnt || n <= 0 || g <= 0) return;

    const double limit = ceil(pow((double)n, 1.5)) - 1.0;

    for (int i = g; i < n; i++) {
        float v = A[i];
        int j = i - g;
        while (j >= 0 && A[j] > v) {
            A[j + g] = A[j];
            j -= g;
            if ((double)(*cnt) < limit) (*cnt)++;
            A[j + g] = v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(float *restrict A, int n, int g, int *restrict cnt)
{
    double pow(double, double);
    double ceil(double);

    if (!A || !cnt || n <= 0 || g <= 0) return;

    const double limit = ceil(pow((double)n, 1.5)) - 1.0;

    if (g == 1) {
        int c = *cnt;
        for (int i = 1; i < n; i++) {
            float v = A[i];

            int j = i - 1;
            while (j >= 0 && A[j] > v) j--;
            int p = j + 1;

            int shifts = i - p;
            while (shifts > 0 && (double)c < limit) {
                c++;
                shifts--;
            }

            if (p != i) {
                int start = p;
                int end = i;
                while (end > start) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(end - start));
                    int base = end - (int)vl;
                    vfloat32m1_t tmp = __riscv_vle32_v_f32m1(A + base, vl);
                    __riscv_vse32_v_f32m1(A + base + 1, tmp, vl);
                    end = base;
                }
                A[p] = v;
            }
        }
        *cnt = c;
        return;
    }

    for (int i = g; i < n; i++) {
        float v = A[i];
        int j = i - g;
        while (j >= 0 && A[j] > v) {
            A[j + g] = A[j];
            j -= g;
            if ((double)(*cnt) < limit) (*cnt)++;
            A[j + g] = v;
        }
    }
}
