/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5021
 * Dataset record id: teacher::codenet_c4a1a76dbe1ba3e2_simple_seed::grounded_direct_v1
 * sample_id: codenet_c4a1a76dbe1ba3e2_simple_seed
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
double simple_seed(float *restrict a, int n, int A, long long *restrict pos_out)
{
    for (int i = 2; i <= n; ++i) {
        float key = a[i];
        int j = i - 1;
        while (j >= 1 && a[j] > key) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = key;
    }

    long long sum = 0;
    double pingjun = 0.0;
    for (int i = 1; i <= A; ++i) sum += (long long)a[i];
    pingjun = (double)sum / (double)A;

    long long pos = 0;
    if (pos_out) *pos_out = pos;

    return pingjun;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(float *restrict a, int n, int A, long long *restrict pos_out)
{
    for (int i = 2; i <= n; ++i) {
        float key = a[i];
        int j = i - 1;
        while (j >= 1 && a[j] > key) {
            --j;
        }
        int k = j + 1;

        int count = i - k;
        int from_end = i - 1;
        while (count > 0) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)count);
            int start = from_end - (int)vl + 1;
            vfloat32m4_t v = __riscv_vle32_v_f32m4(a + start, vl);
            __riscv_vse32_v_f32m4(a + start + 1, v, vl);
            from_end -= (int)vl;
            count -= (int)vl;
        }

        a[k] = key;
    }

    long long sum = 0;
    for (int i = 1; i <= A; ++i) sum += (long long)a[i];
    double pingjun = (double)sum / (double)A;

    long long pos = 0;
    if (pos_out) *pos_out = pos;
    return pingjun;
}
