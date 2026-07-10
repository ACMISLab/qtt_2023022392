/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0532
 * Dataset record id: teacher::codenet_11035a946f45d835_variant_a::grounded_direct_v1
 * sample_id: codenet_11035a946f45d835_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
void bubble_sort_descending(int *date, int n) {
    int k = n - 1;
    while (k >= 0) {
        int i = 1;
        int j = -1;
        while (i <= k) {
            if (date[i - 1] < date[i]) {
                int tmp = date[i];
                date[i] = date[i - 1];
                date[i - 1] = tmp;
                j = i - 1;
            }
            i++;
        }
        k = j;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bubble_sort_descending(int *date, int n)
{
    if (n <= 1) {
        return;
    }

    long byte_stride = (long)sizeof(int) * 2;

    for (int phase = 0; phase < n; ++phase) {
        int start = phase & 1;
        int pairs = (n - start) / 2;
        int done = 0;

        while (done < pairs) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - done));
            int *left = date + start + 2 * done;
            int *right = left + 1;

            vint32m1_t vleft = __riscv_vlse32_v_i32m1(left, byte_stride, vl);
            vint32m1_t vright = __riscv_vlse32_v_i32m1(right, byte_stride, vl);

            vint32m1_t vmax = __riscv_vmax_vv_i32m1(vleft, vright, vl);
            vint32m1_t vmin = __riscv_vmin_vv_i32m1(vleft, vright, vl);

            __riscv_vsse32_v_i32m1(left, byte_stride, vmax, vl);
            __riscv_vsse32_v_i32m1(right, byte_stride, vmin, vl);

            done += (int)vl;
        }
    }
}
