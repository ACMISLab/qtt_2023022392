/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7323
 * Dataset record id: teacher::codenet_f6d2f17d077137ef_simple_seed::grounded_direct_v1
 * sample_id: codenet_f6d2f17d077137ef_simple_seed
 * split: test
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
void codenet_simple_seed_fp_v1(int n, float *restrict arr) {
    extern double sqrt(double);

    double sqrtNum = sqrt((double)n);
    for (int i = 2; (double)i < sqrtNum; ++i) {
        int is_one = (arr[i] == 1.0f);
        for (int k = i + i; k <= n; k += i) {
            float prev = arr[k];
            arr[k] = is_one ? (float)i : prev;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(int n, float *restrict arr)
{
double sqrt(double);

    double sqrtNum = sqrt((double)n);

    for (int i = 2; (double)i < sqrtNum; ++i) {
        if (arr[i] != 1.0f) continue;

        const int start = i + i;
        if (start > n) continue;

        const size_t cnt = (size_t)((n - start) / i + 1);
        const ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(float);
        float *base = arr + start;

        size_t done = 0;
        while (done < cnt) {
            const size_t vl = __riscv_vsetvl_e32m8(cnt - done);
            const vfloat32m8_t vfi = __riscv_vfmv_v_f_f32m8((float)i, vl);
            __riscv_vsse32_v_f32m8(base + (ptrdiff_t)done * i, stride, vfi, vl);
            done += vl;
        }
    }
}
