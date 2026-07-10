/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1090
 * Dataset record id: teacher::codenet_269462ac242627f8_simple_seed::grounded_direct_v1
 * sample_id: codenet_269462ac242627f8_simple_seed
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
int trimmed_mean_excluding_min_max(int *restrict a, int n) {
    if (n <= 2) {
        return 0;
    }

    for (int i = 1; i < n; ++i) {
        int key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = key;
    }

    int sum = 0;
    for (int i = 1; i < n - 1; ++i) {
        sum += a[i];
    }

    return sum / (n - 2);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int trimmed_mean_excluding_min_max(int *restrict a, int n)
{
    if (n <= 2) {
        return 0;
    }

    for (int i = 1; i < n; ++i) {
        int key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = key;
    }

    int sum = 0;
    size_t len = (size_t)(n - 2);
    size_t vl = __riscv_vsetvl_e32m1(len);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = vzero;

    size_t idx = 0;
    while (idx + vl <= len) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + 1 + idx), vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        idx += vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    sum = (int)__riscv_vmv_x_s_i32m1_i32(red);
    for (; idx < len; ++idx) {
        sum += a[1 + (int)idx];
    }

    return sum / (n - 2);
}
